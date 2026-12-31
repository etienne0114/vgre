// Virtual memory management and multicast objects of the driver API, with NVIDIA's structs: what is
// mapped is device memory to copies, fills, kernels and pointer queries, the physical memory is the
// same wherever it is mapped (in another process too), and PTX's multimem instructions reach every
// device of a team. Runs with VGRE_VIRTUAL_DEVICE_COUNT=2.
#undef NDEBUG
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>
#if defined(_WIN32)
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

extern "C" {
typedef int CUresult;
typedef unsigned long long CUdeviceptr;
typedef unsigned long long Handle;   // CUmemGenericAllocationHandle
struct CUmemLocation { int type, id; };
struct CUmemAllocationProp {
  int type, requestedHandleTypes;
  CUmemLocation location;
  void *win32HandleMetaData;
  struct { unsigned char compressionType, gpuDirectRDMACapable; unsigned short usage; unsigned char reserved[4]; } allocFlags;
};
struct CUmemAccessDesc { CUmemLocation location; int flags; };
struct CUmulticastObjectProp { unsigned int numDevices; size_t size; unsigned long long handleTypes, flags; };

CUresult cuInit(unsigned);
CUresult cuDeviceGetCount(int *);
CUresult cuDeviceGetAttribute(int *, int, int);
CUresult cuDevicePrimaryCtxRetain(void **, int);
CUresult cuCtxSetCurrent(void *);
CUresult cuMemAlloc_v2(CUdeviceptr *, size_t);
CUresult cuMemFree_v2(CUdeviceptr);
CUresult cuMemGetInfo_v2(size_t *, size_t *);
CUresult cuMemcpyHtoD_v2(CUdeviceptr, const void *, size_t);
CUresult cuMemcpyDtoH_v2(void *, CUdeviceptr, size_t);
CUresult cuMemcpyDtoD_v2(CUdeviceptr, CUdeviceptr, size_t);
CUresult cuMemcpyHtoDAsync_v2(CUdeviceptr, const void *, size_t, void *);
CUresult cuMemsetD32_v2(CUdeviceptr, unsigned, size_t);
CUresult cuMemsetD2D8_v2(CUdeviceptr, size_t, unsigned char, size_t, size_t);
CUresult cuMemGetAddressRange_v2(CUdeviceptr *, size_t *, CUdeviceptr);
CUresult cuPointerGetAttribute(void *, int, CUdeviceptr);
CUresult cuStreamSynchronize(void *);
CUresult cuModuleLoadData(void **, const void *);
CUresult cuModuleGetFunction(void **, void *, const char *);
CUresult cuLaunchKernel(void *, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void *, void **, void **);
CUresult cuMemAddressReserve(CUdeviceptr *, size_t, size_t, CUdeviceptr, unsigned long long);
CUresult cuMemAddressFree(CUdeviceptr, size_t);
CUresult cuMemCreate(Handle *, size_t, const CUmemAllocationProp *, unsigned long long);
CUresult cuMemRelease(Handle);
CUresult cuMemRetainAllocationHandle(Handle *, void *);
CUresult cuMemGetAllocationGranularity(size_t *, const CUmemAllocationProp *, int);
CUresult cuMemGetAllocationPropertiesFromHandle(CUmemAllocationProp *, Handle);
CUresult cuMemMap(CUdeviceptr, size_t, size_t, Handle, unsigned long long);
CUresult cuMemUnmap(CUdeviceptr, size_t);
CUresult cuMemSetAccess(CUdeviceptr, size_t, const CUmemAccessDesc *, size_t);
CUresult cuMemGetAccess(unsigned long long *, const CUmemLocation *, CUdeviceptr);
CUresult cuMemExportToShareableHandle(void *, Handle, int, unsigned long long);
CUresult cuMemImportFromShareableHandle(Handle *, void *, int);
CUresult cuMulticastGetGranularity(size_t *, const CUmulticastObjectProp *, int);
CUresult cuMulticastCreate(Handle *, const CUmulticastObjectProp *);
CUresult cuMulticastAddDevice(Handle, int);
CUresult cuMulticastBindMem(Handle, size_t, Handle, size_t, size_t, unsigned long long);
CUresult cuMulticastBindAddr(Handle, size_t, CUdeviceptr, size_t, unsigned long long);
CUresult cuMulticastUnbind(Handle, int, size_t, size_t);
}

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "[FAIL] line %d: %s\n", __LINE__, #x); std::exit(1); } } while (0)
#define OK(x) do { if (const int e = (x)) { std::fprintf(stderr, "[FAIL] line %d: %s = %d\n", __LINE__, #x, e); std::exit(1); } } while (0)

namespace {
constexpr size_t M = size_t{2} << 20;
constexpr int kInvalidValue = 1, kInvalidDevice = 101, kNotSupported = 801;
constexpr int kDevice = 1, kHost = 2, kHostNuma = 3;
constexpr int kRead = 1, kReadWrite = 3;
#if defined(_WIN32)
constexpr int kExportable = 2, kForeign = 1;
using OsHandle = HANDLE;
void *asPointer(OsHandle h) { return h; }
void closeHandle(OsHandle h) { CloseHandle(h); }
#else
constexpr int kExportable = 1, kForeign = 2;
using OsHandle = int;
void *asPointer(OsHandle h) { return reinterpret_cast<void *>(static_cast<intptr_t>(h)); }
void closeHandle(OsHandle h) { close(h); }
#endif

CUmemAllocationProp on(int device, int handleTypes = 0) { return {1, handleTypes, {kDevice, device}, nullptr, {0, 0, 0, {0}}}; }
Handle create(size_t size, int device = 0, int handleTypes = 0) {
  const auto prop = on(device, handleTypes);
  Handle h = 0;
  OK(cuMemCreate(&h, size, &prop, 0));
  return h;
}
CUdeviceptr reserve(size_t size) {
  CUdeviceptr va = 0;
  OK(cuMemAddressReserve(&va, size, 0, 0, 0));
  return va;
}
void allow(CUdeviceptr va, size_t size, int flags = kReadWrite, int device = 0) {
  const CUmemAccessDesc d{{kDevice, device}, flags};
  OK(cuMemSetAccess(va, size, &d, 1));
}
unsigned word(CUdeviceptr p) {
  unsigned v = 0;
  OK(cuMemcpyDtoH_v2(&v, p, 4));
  return v;
}

void addressRanges() {
  CUdeviceptr va = 0, other = 0;
  CHECK(cuMemAddressReserve(nullptr, M, 0, 0, 0) == kInvalidValue);
  CHECK(cuMemAddressReserve(&va, 0, 0, 0, 0) == kInvalidValue);
  CHECK(cuMemAddressReserve(&va, M + 1, 0, 0, 0) == kInvalidValue);
  CHECK(cuMemAddressReserve(&va, M, 3, 0, 0) == kInvalidValue);
  CHECK(cuMemAddressReserve(&va, M, 0, 0, 1) == kInvalidValue);
  OK(cuMemAddressReserve(&va, 4 * M, 16 * M, 0, 0));
  CHECK(va % (16 * M) == 0);
  OK(cuMemAddressReserve(&other, M, 0, va, 0));   // taken: somewhere else
  CHECK(other >= va + 4 * M || other + M <= va);
  OK(cuMemAddressFree(other, M));
  CHECK(cuMemAddressFree(va, M) == kInvalidValue);
  const Handle h = create(M);
  OK(cuMemMap(va, M, 0, h, 0));
  CHECK(cuMemAddressFree(va, 4 * M) == kInvalidValue);   // something is mapped there
  OK(cuMemUnmap(va, M));
  OK(cuMemRelease(h));
  OK(cuMemAddressFree(va, 4 * M));
  CHECK(cuMemAddressFree(va, 4 * M) == kInvalidValue);
  OK(cuMemAddressReserve(&other, 4 * M, 0, va, 0));      // free: right there
  CHECK(other == va);
  OK(cuMemAddressFree(other, 4 * M));
}

void physicalMemory() {
  Handle h = 0;
  size_t granularity = 0;
  auto prop = on(0);
  OK(cuMemGetAllocationGranularity(&granularity, &prop, 0));
  CHECK(granularity == M);
  CHECK(cuMemCreate(&h, M, nullptr, 0) == kInvalidValue);
  CHECK(cuMemCreate(&h, M / 2, &prop, 0) == kInvalidValue);
  CHECK(cuMemCreate(&h, M, &prop, 1) == kInvalidValue);
  prop.type = 0;
  CHECK(cuMemCreate(&h, M, &prop, 0) == kInvalidValue);
  prop = on(7);
  CHECK(cuMemCreate(&h, M, &prop, 0) == kInvalidDevice);
  prop = on(0);
  prop.location.type = kHost;
  CHECK(cuMemCreate(&h, M, &prop, 0) == kInvalidValue);
  prop = on(0, kForeign);
  CHECK(cuMemCreate(&h, M, &prop, 0) == kNotSupported);

  // it is the device's memory until the handle and the last mapping are gone
  size_t before = 0, now = 0, total = 0;
  OK(cuMemGetInfo_v2(&before, &total));
  prop = on(0, kExportable);
  prop.allocFlags.compressionType = 1;
  OK(cuMemCreate(&h, 2 * M, &prop, 0));
  OK(cuMemGetInfo_v2(&now, &total));
  CHECK(now == before - 2 * M);
  CUmemAllocationProp got{};
  OK(cuMemGetAllocationPropertiesFromHandle(&got, h));
  CHECK(got.type == 1 && got.requestedHandleTypes == kExportable && got.location.type == kDevice && got.location.id == 0);
  CHECK(got.allocFlags.compressionType == 0);
  const CUdeviceptr va = reserve(2 * M);
  OK(cuMemMap(va, 2 * M, 0, h, 0));
  OK(cuMemRelease(h));
  CHECK(cuMemRelease(h) == kInvalidValue);
  OK(cuMemGetInfo_v2(&now, &total));
  CHECK(now == before - 2 * M);
  allow(va, 2 * M);
  OK(cuMemsetD32_v2(va, 5, 2 * M / 4));   // the memory outlives its handle
  Handle again = 0;
  OK(cuMemRetainAllocationHandle(&again, reinterpret_cast<void *>(va + M + 4)));
  CHECK(again == h);
  OK(cuMemUnmap(va, 2 * M));
  CHECK(cuMemRetainAllocationHandle(&again, reinterpret_cast<void *>(va)) == kInvalidValue);
  OK(cuMemMap(va, 2 * M, 0, h, 0));
  allow(va, 2 * M);
  CHECK(word(va + M) == 5);
  OK(cuMemRetainAllocationHandle(&again, reinterpret_cast<void *>(va)));   // a second reference
  OK(cuMemUnmap(va, 2 * M));
  OK(cuMemRelease(h));
  OK(cuMemGetAllocationPropertiesFromHandle(&got, h));
  OK(cuMemRelease(h));
  CHECK(cuMemGetAllocationPropertiesFromHandle(&got, h) == kInvalidValue);
  OK(cuMemGetInfo_v2(&now, &total));
  CHECK(now == before);
  prop = on(0);
  CHECK(cuMemCreate(&h, (total / M + 1) * M, &prop, 0) == 2);
  OK(cuMemAddressFree(va, 2 * M));
}

void mappings() {
  const Handle h = create(4 * M);
  const CUdeviceptr a = reserve(8 * M), b = reserve(4 * M);
  CHECK(cuMemMap(a, 2 * M, 3 * M, h, 0) == kInvalidValue);          // past the memory
  CHECK(cuMemMap(a, M / 2, 0, h, 0) == kInvalidValue);
  CHECK(cuMemMap(a + 4096, M, 0, h, 0) == kInvalidValue);
  CHECK(cuMemMap(a + 7 * M, 2 * M, 0, h, 0) == kInvalidValue);      // past the reservation
  CHECK(cuMemMap(a, M, 0, h + 1000, 0) == kInvalidValue);
  OK(cuMemMap(a + 2 * M, 4 * M, 0, h, 0));
  CHECK(cuMemMap(a + 5 * M, 2 * M, 0, h, 0) == kInvalidValue);      // in use
  CHECK(cuMemMap(a + M, 2 * M, 0, h, 0) == kInvalidValue);
  OK(cuMemMap(b, 2 * M, 2 * M, h, 0));                              // its second half once more
  allow(a + 2 * M, 4 * M);
  allow(b, 2 * M);
  OK(cuMemsetD32_v2(a + 2 * M, 0x01010101, M));
  CHECK(word(b) == 0x01010101);
  const unsigned v = 77;
  OK(cuMemcpyHtoD_v2(b + 40, &v, 4));
  CHECK(word(a + 4 * M + 40) == 77);
  CHECK(cuMemUnmap(a + 2 * M, 2 * M) == kInvalidValue);             // half of a mapping
  CHECK(cuMemUnmap(a + 3 * M, 3 * M) == kInvalidValue);
  OK(cuMemUnmap(a + 2 * M, 4 * M));
  CHECK(cuMemUnmap(a + 2 * M, 4 * M) == kInvalidValue);
  CHECK(word(b + 40) == 77);
  OK(cuMemUnmap(b, 2 * M));

  OK(cuMemMap(a, 4 * M, 0, h, 0));                                  // elsewhere, with its contents
  CHECK(cuMemcpyHtoD_v2(a, &v, 4) != 0);                            // access is given again each time
  allow(a, 4 * M);
  CHECK(word(a + 2 * M + 40) == 77 && word(a) == 0x01010101);
  OK(cuMemUnmap(a, 4 * M));
  // the whole range can be mapped at once after pieces of it were
  OK(cuMemMap(a, M, 0, h, 0));
  OK(cuMemMap(a + 3 * M, M, M, h, 0));
  OK(cuMemUnmap(a, M));
  OK(cuMemUnmap(a + 3 * M, M));
  const Handle whole = create(8 * M);
  OK(cuMemMap(a, 8 * M, 0, whole, 0));
  OK(cuMemUnmap(a, 8 * M));
  OK(cuMemRelease(whole));
  OK(cuMemRelease(h));
  OK(cuMemAddressFree(a, 8 * M));
  OK(cuMemAddressFree(b, 4 * M));
}

void accessFlags() {
  const Handle h = create(M), h2 = create(M);
  const CUdeviceptr va = reserve(3 * M);
  OK(cuMemMap(va, M, 0, h, 0));
  OK(cuMemMap(va + M, M, 0, h2, 0));
  unsigned long long flags = 9;
  const CUmemLocation first{kDevice, 0}, second{kDevice, 1}, host{kHost, 0};
  OK(cuMemGetAccess(&flags, &first, va));
  CHECK(flags == 0);
  unsigned v[16] = {3};
  CHECK(cuMemcpyHtoD_v2(va, v, 64) != 0);
  CHECK(cuMemcpyDtoH_v2(v, va, 64) != 0);
  CHECK(cuMemsetD32_v2(va, 1, 4) != 0);
  CUmemAccessDesc d[2] = {{first, kRead}, {second, 0}};
  CHECK(cuMemSetAccess(va, M / 2, d, 1) == kInvalidValue);
  CHECK(cuMemSetAccess(va, 3 * M, d, 1) == kInvalidValue);          // the last third is not mapped
  CHECK(cuMemSetAccess(va, M, nullptr, 1) == kInvalidValue);
  d[1].flags = 2;
  CHECK(cuMemSetAccess(va, M, d, 2) == kInvalidValue);
  d[1] = {{kDevice, 9}, 3};
  CHECK(cuMemSetAccess(va, M, d, 2) == kInvalidDevice);
  d[1] = {host, 3};                                                 // a device's memory is not the host's
  CHECK(cuMemSetAccess(va, M, d, 2) == kInvalidValue);
  OK(cuMemGetAccess(&flags, &first, va));
  CHECK(flags == 0);                                                // a refused call changed nothing
  OK(cuMemSetAccess(va, 2 * M, d, 1));
  OK(cuMemGetAccess(&flags, &first, va + M + 5));
  CHECK(flags == kRead);
  OK(cuMemGetAccess(&flags, &second, va));
  CHECK(flags == 0);
  OK(cuMemcpyDtoH_v2(v, va + M - 32, 64));                          // reading is allowed, over both of them
  CHECK(v[0] == 0);
  CHECK(cuMemcpyHtoD_v2(va, v, 64) != 0);
  CHECK(cuMemsetD32_v2(va, 1, 4) != 0);
  allow(va, M, kReadWrite, 1);
  OK(cuMemGetAccess(&flags, &second, va));
  CHECK(flags == kReadWrite);
  OK(cuMemGetAccess(&flags, &first, va));
  CHECK(flags == kRead);
  CHECK(cuMemGetAccess(&flags, &first, va + 2 * M) == kInvalidValue);
  OK(cuMemUnmap(va, 2 * M));                                        // two whole mappings
  OK(cuMemRelease(h));
  OK(cuMemRelease(h2));
  OK(cuMemAddressFree(va, 3 * M));

  CUmemAllocationProp prop = on(0);                                 // the host's own memory
  prop.location = {kHostNuma, 0};
  Handle numa = 0;
  OK(cuMemCreate(&numa, M, &prop, 0));
  const CUdeviceptr hva = reserve(M);
  OK(cuMemMap(hva, M, 0, numa, 0));
  CUmemAccessDesc both[2] = {{first, kReadWrite}, {{kHostNuma, 0}, kReadWrite}};
  OK(cuMemSetAccess(hva, M, both, 2));
  *reinterpret_cast<unsigned *>(hva) = 12;
  CHECK(word(hva) == 12);
  unsigned type = 0;
  OK(cuPointerGetAttribute(&type, 2, hva));
  CHECK(type == 1);
  OK(cuMemUnmap(hva, M));
  OK(cuMemRelease(numa));
  OK(cuMemAddressFree(hva, M));
}

const char *const kPtx = R"(
.version 8.1
.target sm_90
.address_size 64
.visible .entry count(.param .u64 p, .param .u64 q) {
  .reg .u32 %r<4>; .reg .u64 %a<6>;
  ld.param.u64 %a1, [p];
  ld.param.u64 %a2, [q];
  mov.u32 %r1, %tid.x;
  mov.u32 %r2, %ctaid.x;
  mad.lo.u32 %r1, %r2, 256, %r1;
  mul.wide.u32 %a3, %r1, 4;
  add.u64 %a1, %a1, %a3;
  add.u64 %a2, %a2, %a3;
  ld.global.u32 %r3, [%a2];
  add.u32 %r3, %r3, %r1;
  st.global.u32 [%a1], %r3;
  ret;
}
.visible .entry load(.param .u64 p) {
  .reg .u32 %r<4>; .reg .u64 %a<6>;
  ld.param.u64 %a1, [p];
  ld.global.u32 %r3, [%a1];
  ret;
}
.visible .entry cast(.param .u64 p, .param .u64 out) {
  .reg .u32 %r<8>; .reg .u64 %a<4>; .reg .f32 %f<8>; .reg .f64 %d<3>; .reg .b32 %h<4>; .reg .u64 %l<3>;
  ld.param.u64 %a1, [p];
  ld.param.u64 %a2, [out];
  mov.u32 %r1, 41;
  multimem.st.relaxed.sys.global.u32 [%a1], %r1;
  multimem.red.relaxed.sys.global.add.u32 [%a1], 1;
  multimem.ld_reduce.relaxed.sys.global.max.s32 %r2, [%a1+4];
  multimem.ld_reduce.relaxed.sys.global.add.f32 %f1, [%a1+8];
  multimem.ld_reduce.relaxed.sys.global.add.f64 %d1, [%a1+16];
  multimem.ld_reduce.relaxed.sys.global.or.b32 %r3, [%a1+4];
  multimem.ld_reduce.relaxed.sys.global.add.v4.f32 {%f2, %f3, %f4, %f5}, [%a1+32];
  mov.b32 %h1, 0x40003c00;
  multimem.red.relaxed.sys.global.add.f16x2 [%a1+48], %h1;
  multimem.ld_reduce.relaxed.sys.global.max.bf16x2 %h2, [%a1+52];
  multimem.ld_reduce.relaxed.sys.global.add.u64 %l1, [%a1+24];
  st.global.u32 [%a2], %r2;
  st.global.u32 [%a2+4], %r3;
  st.global.f32 [%a2+8], %f1;
  st.global.b32 [%a2+12], %h2;
  st.global.f64 [%a2+16], %d1;
  st.global.u64 [%a2+24], %l1;
  st.global.v4.f32 [%a2+32], {%f2, %f3, %f4, %f5};
  ret;
}
)";

int launch(const char *name, std::vector<CUdeviceptr> args, unsigned blocks, unsigned threads) {
  static void *module = nullptr;
  if (!module) OK(cuModuleLoadData(&module, kPtx));
  void *f = nullptr;
  OK(cuModuleGetFunction(&f, module, name));
  std::vector<void *> p;
  for (auto &a : args) p.push_back(&a);
  if (const int e = cuLaunchKernel(f, blocks, 1, 1, threads, 1, 1, 0, nullptr, p.data(), nullptr)) return e;
  return cuStreamSynchronize(nullptr);
}

// A mapping after another is one range to whoever uses the addresses.
void neighbours() {
  const Handle h = create(M), h2 = create(M, 1);                    // striped over two devices
  const CUdeviceptr va = reserve(3 * M), mid = va + M - 512;
  OK(cuMemMap(va, M, 0, h, 0));
  OK(cuMemMap(va + M, M, 0, h2, 0));
  allow(va, 2 * M);
  std::vector<unsigned> in(256), out(256);
  for (unsigned i = 0; i < 256; ++i) in[i] = 3 * i;
  OK(cuMemcpyHtoD_v2(mid, in.data(), 1024));
  OK(cuMemcpyDtoH_v2(out.data(), mid, 1024));
  CHECK(in == out);
  CUdeviceptr plain = 0;
  OK(cuMemAlloc_v2(&plain, 1024));
  OK(cuMemcpyDtoD_v2(plain, mid, 1024));
  CHECK(word(plain + 1020) == 765);
  OK(cuMemsetD32_v2(mid, 9, 256));
  CHECK(word(mid) == 9 && word(mid + 1020) == 9);
  OK(cuMemsetD2D8_v2(mid, 512, 1, 4, 2));
  CHECK(word(mid + 512) == 0x01010101);
  OK(cuMemcpyHtoDAsync_v2(mid, in.data(), 1024, nullptr));
  OK(cuStreamSynchronize(nullptr));
  CHECK(word(mid + 1020) == 765);
  CHECK(cuMemcpyHtoD_v2(va + 2 * M - 512, in.data(), 1024) != 0);   // the end
  CHECK(cuMemsetD32_v2(va + 2 * M - 512, 9, 256) != 0);
  CHECK(cuMemcpyDtoD_v2(plain, va + 2 * M - 512, 1024) != 0);
  CHECK(cuMemcpyDtoD_v2(plain + 512, mid, 1024) != 0);
  OK(launch("count", {mid, mid}, 1, 256));
  CHECK(word(mid) == 0 && word(mid + 400) == 400 && word(mid + 1020) == 1020);

  CUdeviceptr base = 0;
  size_t size = 0;
  OK(cuMemGetAddressRange_v2(&base, &size, va + M + 5));
  CHECK(base == va + M && size == M);
  unsigned type = 0, access = 0;
  int ordinal = -1, ipc = -1;
  unsigned long long block = 0, block2 = 0, types = 9;
  OK(cuPointerGetAttribute(&type, 2, va + M));
  OK(cuPointerGetAttribute(&ordinal, 9, va + M));
  OK(cuPointerGetAttribute(&ipc, 10, va));
  OK(cuPointerGetAttribute(&types, 14, va));
  OK(cuPointerGetAttribute(&access, 16, va));
  OK(cuPointerGetAttribute(&block, 20, va));
  OK(cuPointerGetAttribute(&block2, 20, va + M));
  CHECK(type == 2 && ordinal == 1 && ipc == 0 && types == 0 && access == kReadWrite && block != block2);
  CHECK(cuMemFree_v2(va) != 0);                                     // it is not cuMemAlloc's
  CHECK(word(mid) == 0);

  // the same memory in two places, read and written by one kernel
  OK(cuMemMap(va + 2 * M, M, 0, h, 0));
  allow(va + 2 * M, M);
  unsigned long long alias = 0;
  OK(cuPointerGetAttribute(&alias, 20, va + 2 * M));
  CHECK(alias == block);
  OK(cuMemsetD32_v2(va, 100, 256));
  OK(launch("count", {va, va + 2 * M}, 1, 256));
  CHECK(word(va + 2 * M + 1020) == 355 && word(va + 1020) == 355);
  allow(va, M, kRead);                                              // kernels keep to the access too
  OK(launch("load", {va}, 1, 1));
  CHECK(launch("count", {va, va + 2 * M}, 1, 1) != 0);
  CHECK(word(va) == 100);
  OK(cuMemsetD32_v2(va + 2 * M, 7, 4));
  CHECK(word(va) == 7);                                             // the other view may still write
  allow(va, M);
  allow(va + M, M, kRead);
  CHECK(cuMemcpyHtoD_v2(mid, in.data(), 1024) != 0);                // the second one may only be read
  OK(cuMemcpyDtoH_v2(out.data(), mid, 1024));
  OK(cuMemUnmap(va + M, M));
  CHECK(cuMemcpyHtoD_v2(mid, in.data(), 1024) != 0);                // there is a gap now
  CHECK(cuMemcpyDtoH_v2(out.data(), mid, 1024) != 0);
  OK(cuMemUnmap(va, M));
  OK(cuMemUnmap(va + 2 * M, M));
  CHECK(launch("load", {va}, 1, 1) != 0);                           // nothing there: the kernel fails, not the program
  OK(cuMemFree_v2(plain));
  OK(cuMemRelease(h));
  OK(cuMemRelease(h2));
  OK(cuMemAddressFree(va, 3 * M));
}

// Copies between two devices' memory need no peer access.
void otherDevices(void **contexts) {
  CUdeviceptr a = 0, b = 0;
  OK(cuMemAlloc_v2(&a, 64));
  OK(cuCtxSetCurrent(contexts[1]));
  OK(cuMemAlloc_v2(&b, 64));
  OK(cuMemsetD32_v2(a, 1234, 16));
  OK(cuMemcpyDtoD_v2(b, a, 64));
  CHECK(word(b + 60) == 1234);
  OK(cuCtxSetCurrent(contexts[0]));
  OK(cuMemsetD32_v2(b, 4321, 16));
  OK(cuMemcpyDtoD_v2(a, b, 64));
  CHECK(word(a + 60) == 4321);
  OK(cuMemFree_v2(a));
  OK(cuMemFree_v2(b));
}

int importer(const char *text) {   // the other process
  OK(cuInit(0));
  const OsHandle os = (OsHandle)(intptr_t)std::strtoll(text, nullptr, 10);
  Handle h = 0;
  OK(cuMemImportFromShareableHandle(&h, asPointer(os), kExportable));
  closeHandle(os);
  CUmemAllocationProp prop{};
  OK(cuMemGetAllocationPropertiesFromHandle(&prop, h));
  CHECK(prop.location.id == 1 && prop.requestedHandleTypes == kExportable);
  const CUdeviceptr va = reserve(2 * M);
  CHECK(cuMemMap(va, 3 * M, 0, h, 0) == kInvalidValue);
  OK(cuMemMap(va, 2 * M, 0, h, 0));
  allow(va, 2 * M);
  CHECK(word(va + M) == 0xabcd);
  OK(cuMemsetD32_v2(va + M, 0xdcba, 1));
  return 0;
}

void otherProcess(const char *self) {
  const Handle h = create(2 * M, 1, kExportable), secret = create(M);
  OsHandle os{};
  CHECK(cuMemExportToShareableHandle(&os, secret, kExportable, 0) == kInvalidValue);
  CHECK(cuMemExportToShareableHandle(&os, h, kForeign, 0) == kInvalidValue);
  OK(cuMemExportToShareableHandle(&os, h, kExportable, 0));
  Handle again = 0;
  CHECK(cuMemImportFromShareableHandle(&again, asPointer(os), kForeign) == kNotSupported);
  OK(cuMemImportFromShareableHandle(&again, asPointer(os), kExportable));
  const CUdeviceptr va = reserve(4 * M);
  OK(cuMemMap(va, 2 * M, 0, h, 0));
  OK(cuMemMap(va + 2 * M, 2 * M, 0, again, 0));
  allow(va, 4 * M);
  OK(cuMemsetD32_v2(va + M, 0xabcd, 1));
  CHECK(word(va + 3 * M) == 0xabcd);
#if defined(_WIN32)
  SetHandleInformation(os, HANDLE_FLAG_INHERIT, HANDLE_FLAG_INHERIT);
  std::string command = "\"" + std::string(self) + "\" import " + std::to_string((intptr_t)os);
  STARTUPINFOA start{};
  start.cb = sizeof(start);
  PROCESS_INFORMATION child{};
  CHECK(CreateProcessA(nullptr, &command[0], nullptr, nullptr, TRUE, 0, nullptr, nullptr, &start, &child));
  WaitForSingleObject(child.hProcess, INFINITE);
  DWORD code = 1;
  GetExitCodeProcess(child.hProcess, &code);
  CHECK(code == 0);
  CloseHandle(child.hProcess);
  CloseHandle(child.hThread);
#else
  CHECK(fcntl(os, F_GETFD) & FD_CLOEXEC);
  fcntl(os, F_SETFD, 0);
  const std::string text = std::to_string(os);
  const pid_t child = fork();
  if (child == 0) {
    execl(self, self, "import", text.c_str(), static_cast<char *>(nullptr));
    _exit(9);
  }
  int status = 1;
  CHECK(waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 0);
#endif
  closeHandle(os);
  CHECK(word(va + M) == 0xdcba);
  OK(cuMemUnmap(va, 4 * M));
  OK(cuMemRelease(h));
  OK(cuMemRelease(again));
  OK(cuMemRelease(secret));
  OK(cuMemAddressFree(va, 4 * M));
}

void multicast() {
  int supported = 0;
  OK(cuDeviceGetAttribute(&supported, 132, 0));
  CHECK(supported == 1);
  CUmulticastObjectProp prop{2, 2 * M, 0, 0};
  size_t granularity = 0;
  OK(cuMulticastGetGranularity(&granularity, &prop, 0));
  CHECK(granularity == M);
  Handle team = 0;
  prop.numDevices = 3;
  CHECK(cuMulticastCreate(&team, &prop) == kInvalidValue);
  prop.numDevices = 2;
  prop.size = 100;
  CHECK(cuMulticastCreate(&team, &prop) == kInvalidValue);
  prop.size = 2 * M;
  OK(cuMulticastCreate(&team, &prop));
  OK(cuMulticastAddDevice(team, 0));
  CHECK(cuMulticastAddDevice(team, 0) == kInvalidValue);
  CHECK(cuMulticastAddDevice(team, 5) == kInvalidDevice);

  const Handle m0 = create(M, 0), m1 = create(2 * M, 1);
  std::atomic<bool> bound{false};
  std::thread waits([&] {                                           // until the team is complete
    OK(cuMulticastBindMem(team, M, m0, 0, M, 0));
    bound = true;
  });
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  CHECK(!bound);
  OK(cuMulticastAddDevice(team, 1));
  waits.join();
  CHECK(cuMulticastBindMem(team, M, m0, 0, M, 0) == kInvalidValue); // that place is taken
  CHECK(cuMulticastBindMem(team, 2 * M, m1, 0, M, 0) == kInvalidValue);
  const CUdeviceptr va = reserve(3 * M), mc = reserve(2 * M);
  OK(cuMemMap(va, M, 0, m0, 0));
  OK(cuMemMap(va + M, 2 * M, 0, m1, 0));
  allow(va, 3 * M);
  OK(cuMulticastBindAddr(team, M, va + 2 * M, M, 0));               // the second half of m1
  OK(cuMemMap(mc, 2 * M, 0, team, 0));
  allow(mc, 2 * M);

  struct Data { int i[2]; float f, g; double d; unsigned long long l; float v[4]; unsigned h, b; };
  static_assert(sizeof(Data) == 56, "as the kernel reads it");
  const Data x{{7, -5}, 1.5f, 0, 2.5, 1ull << 40, {1, 2, 3, 4}, 0x3c003c00, 0x3f804000},   // h: 1, 1; b: 1, 2
      y{{8, 3}, 2.25f, 0, -0.5, 5, {10, 20, 30, 40}, 0x00004000, 0x40403f80};              // h: 0, 2; b: 3, 1
  OK(cuMemcpyHtoD_v2(va, &x, sizeof(x)));
  OK(cuMemcpyHtoD_v2(va + 2 * M, &y, sizeof(y)));
  CUdeviceptr out = 0;
  OK(cuMemAlloc_v2(&out, 64));
  OK(launch("cast", {mc + M, out}, 1, 1));
  Data p{}, q{}, r{};
  OK(cuMemcpyDtoH_v2(&p, va, sizeof(p)));
  OK(cuMemcpyDtoH_v2(&q, va + 2 * M, sizeof(q)));
  OK(cuMemcpyDtoH_v2(&r, out, 48));
  CHECK(p.i[0] == 42 && q.i[0] == 42 && p.i[1] == -5 && q.i[1] == 3);
  CHECK(p.h == 0x42004000 && q.h == 0x40004200);                    // 1 + 2, 1 + 1; 0 + 2, 2 + 1
  CHECK(r.i[0] == 3 && r.i[1] == (-5 | 3) && r.f == 3.75f && r.d == 2.0 && r.l == (1ull << 40) + 5);
  unsigned packed = 0;
  std::memcpy(&packed, &r.g, 4);
  CHECK(packed == 0x40404000);
  CHECK(r.v[0] == 11 && r.v[1] == 22 && r.v[2] == 33 && r.v[3] == 44);
  CHECK(launch("cast", {mc, out}, 1, 1) != 0);                      // nothing is bound to the first half

  CHECK(cuMulticastUnbind(team, 1, 0, M) == kInvalidValue);
  OK(cuMulticastUnbind(team, 1, M, M));
  OK(cuMemsetD32_v2(va + 2 * M, 1, 1));
  (void)launch("cast", {mc + M, out}, 1, 1);
  CHECK(word(va) == 42 && word(va + 2 * M) == 1);                   // only the first device is reached now
  OK(cuMemUnmap(mc, 2 * M));
  OK(cuMemsetD32_v2(va, 6, 1));
  CHECK(launch("cast", {mc + M, out}, 1, 1) != 0);                  // the address leads nowhere any more
  CHECK(word(va) == 6);
  OK(cuMemRelease(team));
  OK(cuMemUnmap(va, 3 * M));
  OK(cuMemRelease(m0));
  OK(cuMemRelease(m1));
  OK(cuMemFree_v2(out));
  OK(cuMemAddressFree(va, 3 * M));
  OK(cuMemAddressFree(mc, 2 * M));
}
} // namespace

int main(int argc, char **argv) {
  if (argc == 3 && std::string(argv[1]) == "import") return importer(argv[2]);
  OK(cuInit(0));
  int devices = 0;
  OK(cuDeviceGetCount(&devices));
  CHECK(devices == 2);
  void *contexts[2] = {};
  for (int i = 0; i < 2; ++i) OK(cuDevicePrimaryCtxRetain(&contexts[i], i));
  OK(cuCtxSetCurrent(contexts[0]));
  const struct { const char *name; void (*run)(); } tests[] = {
      {"address ranges", addressRanges}, {"physical memory", physicalMemory}, {"mappings", mappings},
      {"access flags", accessFlags},     {"neighbouring mappings", neighbours}, {"multicast", multicast}};
  for (const auto &t : tests) {
    t.run();
    std::printf("[PASS] %s\n", t.name);
    std::fflush(stdout);
  }
  otherDevices(contexts);
  std::printf("[PASS] copies between devices\n");
  std::fflush(stdout);
  otherProcess(argv[0]);
  std::printf("[PASS] another process\n");
  return 0;
}
