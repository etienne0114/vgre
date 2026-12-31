// The place of a library call (cuBLAS, cuDNN, cuFFT, cuRAND, cuSOLVER, cuSPARSE, NCCL) on its stream.
//
// The libraries compute on the calling thread. Before one touches device memory, the work queued
// earlier on its stream has to be done; and while the stream captures a graph, the call becomes a
// node of the graph instead of running. The first statement of every such function is
//
//   VGRE_LIBRARY_CALL(stream, refused, function, arguments...)
//
// with the function's own name and arguments: a node calls the function again with copies of them.
// What the program may change or destroy after the call is copied when the node is made:
//   - a value; a descriptor (the types that say so with VGRE_COPIED_ARGUMENT);
//   - number(p), scalar(p, bytes), array(p, n): a number, one behind a `const void *`, or n values
//     that the call takes by address, from the program's memory. If they are in device memory the
//     node reads them when it runs.
//   - status(p)         an `int` in the program's memory that reports on the arguments: 0
//   - input(p), input(p, bytes)  a number that is only read behind a pointer that is not const
//   - objects(p, n)     n descriptors, behind an array of pointers of the program's
//   - hostData(p)       data of the program's that the call copies asynchronously: used as it is
//   - scratch(p, n)     n bytes of host memory for the call to work in
// Every other pointer has to be device memory. A result in the program's memory cannot be recorded:
// the program would read it before the graph runs. CUDA has the call wait for the stream then, which
// ends the capture with an error; so here.
#ifndef VGRE_API_LIBRARY_CALL_H
#define VGRE_API_LIBRARY_CALL_H

#include <cstddef>
#include <cstring>
#include <functional>
#include <memory>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

struct CUstream_st;

namespace vgre {
namespace api {

enum class LibraryTurn { Run, Record, Refused };
// Waits for the stream's earlier work, unless the stream captures a graph.
LibraryTurn libraryTurn(const void *stream);
// For a call that cannot become a node: false if the stream captures (which it then does in vain).
bool libraryTurnOnly(const void *stream);
bool recordLibraryCall(const void *stream, const char *name, std::function<bool()> call);
bool refuseLibraryCall(const void *stream, const char *name);
// Device memory, managed memory or page-locked host memory.
bool deviceMemory(const void *p);

// ── What a node keeps of an argument ────────────────────────────────────────
template <class T> struct CopiedArgument : std::false_type {};   // pointed-to objects that are copied
template <class T> struct SharedArgument : std::false_type {};   // objects of the library's, used as they are

template <class T> struct KeptValue {
  T value;
  bool ok() const { return true; }
  T get() { return value; }
};
template <class T> struct KeptObject {
  std::shared_ptr<typename std::remove_const<T>::type> object;
  bool ok() const { return true; }
  T *get() { return object.get(); }
};
struct KeptBytes {
  const void *device = nullptr;
  std::shared_ptr<std::vector<unsigned char>> host;
  bool valid = true;
  bool ok() const { return valid; }
  const void *get() { return host ? host->data() : device; }
};
template <class T> struct KeptNumbers : KeptBytes {
  const T *get() { return static_cast<const T *>(KeptBytes::get()); }
};
template <class T> struct KeptInput : KeptBytes {
  T *get() { return static_cast<T *>(const_cast<void *>(KeptBytes::get())); }
};
template <class T> struct KeptObjects {
  std::vector<T> objects;
  std::vector<T *> pointers;
  bool given = false;
  bool ok() const { return true; }
  T *const *get() {
    for (size_t i = 0; i < pointers.size(); ++i)
      if (pointers[i]) pointers[i] = &objects[i];
    return given ? pointers.data() : nullptr;
  }
};
struct KeptStatus {
  int own = 0, *device = nullptr;
  bool ok() const { return true; }
  int *get() { return device ? device : &own; }
};
struct KeptScratch {
  std::shared_ptr<std::vector<unsigned char>> host;
  bool ok() const { return true; }
  void *get() { return host ? host->data() : nullptr; }
};

inline KeptBytes keepBytes(const void *p, size_t bytes) {
  KeptBytes k;
  if (!p || deviceMemory(p)) {
    k.device = p;
    return k;
  }
  k.host = std::make_shared<std::vector<unsigned char>>(bytes);
  if (bytes) std::memcpy(k.host->data(), p, bytes);
  return k;
}

// The wrappers: made for every call, looked at only when it is recorded.
struct ScalarArgument { const void *p; size_t bytes; };
template <class T> struct ArrayArgument { const T *p; size_t count; };
template <class T> struct InputArgument { T *p; size_t bytes; };
template <class T> struct ObjectsArgument { T *const *p; size_t count; };
template <class T> struct HostArgument { T *p; };
struct StatusArgument { int *p; };
struct ScratchArgument { size_t bytes; bool given; };
inline ScalarArgument scalar(const void *p, size_t bytes) { return {p, bytes}; }
template <class T, class N> ArrayArgument<T> array(const T *p, N count) { return {p, count > 0 ? static_cast<size_t>(count) : 0}; }
template <class T> ArrayArgument<T> number(const T *p) { return {p, 1}; }
template <class T> InputArgument<T> input(T *p) { return {p, sizeof(T)}; }
inline InputArgument<void> input(void *p, size_t bytes) { return {p, bytes}; }
template <class T, class N> ObjectsArgument<T> objects(T *const *p, N count) { return {p, count > 0 ? static_cast<size_t>(count) : 0}; }
template <class T> HostArgument<T> hostData(T *p) { return {p}; }
inline StatusArgument status(int *p) { return {p}; }
inline ScratchArgument scratch(void *p, size_t bytes) { return {bytes, p != nullptr}; }

inline KeptBytes keep(const ScalarArgument &a) { return keepBytes(a.p, a.bytes); }
template <class T> KeptNumbers<T> keep(const ArrayArgument<T> &a) { return {keepBytes(a.p, a.count * sizeof(T))}; }
template <class T> KeptInput<T> keep(const InputArgument<T> &a) { return {keepBytes(a.p, a.bytes)}; }
template <class T> KeptObjects<T> keep(const ObjectsArgument<T> &a) {
  KeptObjects<T> k;
  k.given = a.p != nullptr;
  if (!a.p) return k;
  k.pointers.assign(a.p, a.p + a.count);
  k.objects.resize(a.count);
  for (size_t i = 0; i < a.count; ++i)
    if (a.p[i]) k.objects[i] = *a.p[i];
  return k;
}
template <class T> KeptValue<T *> keep(const HostArgument<T> &a) { return {a.p}; }
inline KeptStatus keep(const StatusArgument &a) {
  KeptStatus k;
  if (a.p && deviceMemory(a.p)) k.device = a.p;
  else if (a.p) *a.p = 0;
  return k;
}
inline KeptScratch keep(const ScratchArgument &a) {
  KeptScratch k;
  if (a.given) k.host = std::make_shared<std::vector<unsigned char>>(a.bytes + 1);
  return k;
}
template <class T> auto keepPointer(T *p) {
  using V = typename std::remove_const<T>::type;
  if constexpr (CopiedArgument<V>::value) {
    return KeptObject<T>{p ? std::make_shared<V>(*p) : nullptr};
  } else if constexpr (SharedArgument<V>::value || std::is_function<T>::value) {
    return KeptValue<T *>{p};
  } else {
    // An object of the library's has to say above whether it is copied.
    if constexpr (std::is_class<V>::value) static_assert(sizeof(V) <= 16, "neither data nor a declared descriptor");
    struct Kept {
      T *p;
      bool valid;
      bool ok() const { return valid; }
      T *get() { return p; }
    };
    return Kept{p, !p || deviceMemory(p)};
  }
}
template <class T> auto keep(const T &a) {
  if constexpr (std::is_pointer<T>::value) return keepPointer(a);
  else return KeptValue<T>{a};
}

template <class R, class... P, class... A>
bool recordCall(const void *stream, const char *name, R (*function)(P...), const A &...arguments) {
  static_assert(sizeof...(P) == sizeof...(A), "every parameter, in order");
  auto kept = std::make_shared<std::tuple<decltype(keep(arguments))...>>(keep(arguments)...);
  if (!std::apply([](const auto &...k) { return (k.ok() && ...); }, *kept)) return refuseLibraryCall(stream, name);
  return recordLibraryCall(stream, name, [function, kept] {
    return std::apply([&](auto &...k) { return function(static_cast<typename std::remove_cv<P>::type>(k.get())...) == static_cast<R>(0); }, *kept);
  });
}

} // namespace api
} // namespace vgre

#define VGRE_COPIED_ARGUMENT(type) \
  template <> struct vgre::api::CopiedArgument<type> : std::true_type {}
#define VGRE_SHARED_ARGUMENT(type) \
  template <> struct vgre::api::SharedArgument<type> : std::true_type {}

VGRE_SHARED_ARGUMENT(CUstream_st);

#define VGRE_LIBRARY_CALL(stream, refused, function, ...)                                                  \
  if (const auto turn_ = ::vgre::api::libraryTurn(stream); turn_ != ::vgre::api::LibraryTurn::Run)         \
    return turn_ == ::vgre::api::LibraryTurn::Record &&                                                    \
                   ::vgre::api::recordCall(stream, #function, function, __VA_ARGS__)                       \
               ? std::decay_t<decltype(refused)>(0)                                                        \
               : refused
// The same for a call that needs its stream's turn but cannot be recorded.
#define VGRE_LIBRARY_TURN(stream, refused) \
  if (!::vgre::api::libraryTurnOnly(stream)) return refused

// The same for a call that makes its own node: `turn` says whether it runs or records.
#define VGRE_LIBRARY_PLACE(turn, stream, refused)            \
  const auto turn = ::vgre::api::libraryTurn(stream);        \
  if (turn == ::vgre::api::LibraryTurn::Refused) return refused

#endif // VGRE_API_LIBRARY_CALL_H
