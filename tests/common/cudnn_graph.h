// Building and running cuDNN backend graphs in tests: descriptors through the public API only, tensors
// with memory of their own read and written as doubles by conversions independent of the library's.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "vgre/api/cudnn_shim.h"

namespace dnntest {

typedef std::vector<int64_t> Dims;
typedef std::vector<double> Values;
typedef cudnnBackendDescriptor_t Desc;

inline int& failures() { static int n = 0; return n; }
inline int& checks() { static int n = 0; return n; }
inline bool check(bool ok, const std::string& what) {
    ++checks();
    if (!ok && ++failures() <= 60) std::cerr << "FAIL [" << what << "]\n";
    return ok;
}
inline bool ok(cudnnStatus_t s, const std::string& what) { return check(s == CUDNN_STATUS_SUCCESS, what + ": " + cudnnGetErrorString(s)); }
inline bool is(cudnnStatus_t s, cudnnStatus_t want, const std::string& what) {
    return check(s == want, what + ": " + cudnnGetErrorString(s) + ", expected " + cudnnGetErrorString(want));
}
inline int report(const char* name) {
    std::cout << name << ": " << checks() - failures() << "/" << checks() << " checks passed\n";
    return failures() ? 1 : 0;
}
inline double rnd() {   // in [-1, 1), a multiple of 2^-14
    static uint32_t s = 2024;
    s = s * 1103515245u + 12345u;
    return ((s >> 16) & 0x7fff) / 16384.0 - 1;
}

// ── Numbers ──────────────────────────────────────────────────────────────────
inline int bitsOf(cudnnDataType_t t) {
    switch (t) {
    case CUDNN_DATA_BOOLEAN: return 1;
    case CUDNN_DATA_FP4_E2M1: return 4;
    case CUDNN_DATA_INT8: case CUDNN_DATA_UINT8: case CUDNN_DATA_FP8_E4M3: case CUDNN_DATA_FP8_E5M2: case CUDNN_DATA_FP8_E8M0: return 8;
    case CUDNN_DATA_HALF: case CUDNN_DATA_BFLOAT16: return 16;
    case CUDNN_DATA_DOUBLE: case CUDNN_DATA_INT64: return 64;
    default: return 32;
    }
}
// The value of a code of a small float: sign, `e` exponent bits, `m` mantissa bits.
inline double decode(cudnnDataType_t t, uint32_t code) {
    if (t == CUDNN_DATA_FP8_E8M0) return code == 255 ? NAN : std::ldexp(1.0, static_cast<int>(code) - 127);
    const int e = t == CUDNN_DATA_FP4_E2M1 ? 2 : t == CUDNN_DATA_FP8_E4M3 ? 4 : t == CUDNN_DATA_BFLOAT16 ? 8 : 5;
    const int m = t == CUDNN_DATA_FP4_E2M1 ? 1 : t == CUDNN_DATA_FP8_E4M3 ? 3 : t == CUDNN_DATA_FP8_E5M2 ? 2 : t == CUDNN_DATA_HALF ? 10 : 7;
    const uint32_t man = code & ((1u << m) - 1), exp = (code >> m) & ((1u << e) - 1), top = (1u << e) - 1;
    const double sign = (code >> (e + m)) & 1 ? -1.0 : 1.0;
    if (t == CUDNN_DATA_FP8_E4M3 && exp == top && man == 7) return NAN;
    if (t != CUDNN_DATA_FP8_E4M3 && t != CUDNN_DATA_FP4_E2M1 && exp == top) return man ? NAN : sign * INFINITY;
    const int bias = (1 << (e - 1)) - 1;
    return sign * (exp ? std::ldexp(1.0 + static_cast<double>(man) / (1 << m), static_cast<int>(exp) - bias) : std::ldexp(static_cast<double>(man) / (1 << m), 1 - bias));
}
// The code whose value is nearest, the even one of two.
inline uint32_t encode(cudnnDataType_t t, double v) {
    if (t == CUDNN_DATA_BFLOAT16) {   // too many codes to try: the float's two neighbours
        const float f = static_cast<float>(v);
        uint32_t u;
        std::memcpy(&u, &f, 4);
        const uint32_t lo = u >> 16, hi = lo + 1;
        const double a = std::fabs(decode(t, lo) - v), b = std::fabs(decode(t, hi) - v);
        return a < b || (a == b && !(lo & 1)) ? lo : hi;
    }
    uint32_t best = 0;
    double err = INFINITY;
    for (uint32_t c = 0; c < (1u << bitsOf(t)); ++c) {
        const double d = decode(t, c);
        if (std::signbit(d) != std::signbit(v) || !std::isfinite(d)) continue;
        const double e = std::fabs(d - v);
        if (e < err || (e == err && !(c & 1))) { best = c; err = e; }
    }
    return best;
}
template <typename T> double as(const uint8_t* b, int64_t i) { T v; std::memcpy(&v, b + i * static_cast<int64_t>(sizeof(T)), sizeof v); return static_cast<double>(v); }
template <typename T> void to(uint8_t* b, int64_t i, double d) { const T v = static_cast<T>(d); std::memcpy(b + i * static_cast<int64_t>(sizeof(T)), &v, sizeof v); }
inline double get(cudnnDataType_t t, const uint8_t* b, int64_t i) {
    switch (t) {
    case CUDNN_DATA_FLOAT: return as<float>(b, i);
    case CUDNN_DATA_DOUBLE: return as<double>(b, i);
    case CUDNN_DATA_INT8: return as<int8_t>(b, i);
    case CUDNN_DATA_UINT8: return as<uint8_t>(b, i);
    case CUDNN_DATA_INT32: return as<int32_t>(b, i);
    case CUDNN_DATA_INT64: return as<int64_t>(b, i);
    case CUDNN_DATA_BOOLEAN: return (b[i / 8] >> (i % 8)) & 1;
    case CUDNN_DATA_FP4_E2M1: return decode(t, (b[i / 2] >> (i % 2 * 4)) & 15);
    case CUDNN_DATA_HALF: case CUDNN_DATA_BFLOAT16: { uint16_t c; std::memcpy(&c, b + i * 2, 2); return decode(t, c); }
    default: return decode(t, b[i]);
    }
}
inline void put(cudnnDataType_t t, uint8_t* b, int64_t i, double v) {
    switch (t) {
    case CUDNN_DATA_FLOAT: to<float>(b, i, v); break;
    case CUDNN_DATA_DOUBLE: to<double>(b, i, v); break;
    case CUDNN_DATA_INT8: to<int8_t>(b, i, v); break;
    case CUDNN_DATA_UINT8: to<uint8_t>(b, i, v); break;
    case CUDNN_DATA_INT32: to<int32_t>(b, i, v); break;
    case CUDNN_DATA_INT64: to<int64_t>(b, i, v); break;
    case CUDNN_DATA_BOOLEAN: b[i / 8] = static_cast<uint8_t>((b[i / 8] & ~(1 << (i % 8))) | ((v != 0) << (i % 8))); break;
    case CUDNN_DATA_FP4_E2M1: b[i / 2] = static_cast<uint8_t>((b[i / 2] & ~(15 << (i % 2 * 4))) | (encode(t, v) << (i % 2 * 4))); break;
    case CUDNN_DATA_HALF: case CUDNN_DATA_BFLOAT16: { const uint16_t c = static_cast<uint16_t>(encode(t, v)); std::memcpy(b + i * 2, &c, 2); break; }
    default: b[i] = static_cast<uint8_t>(encode(t, v));
    }
}

// ── Index spaces ─────────────────────────────────────────────────────────────
inline int64_t count(const Dims& d) { int64_t n = 1; for (int64_t v : d) n *= v; return n; }
inline void each(const Dims& d, const std::function<void(const Dims&, int64_t)>& fn) {   // fn(index, its row-major number)
    Dims i(d.size(), 0);
    const int64_t n = count(d);
    for (int64_t k = 0; k < n; ++k) {
        fn(i, k);
        for (size_t a = d.size(); a-- > 0;) { if (++i[a] < d[a]) break; i[a] = 0; }
    }
}
// The row-major number of index i in an array of shape d whose dims are 1 or divide the space's.
inline int64_t at(const Dims& i, const Dims& space, const Dims& d) {
    if (count(d) == 1) return 0;
    int64_t n = 0;
    for (size_t a = 0; a < d.size(); ++a) n = n * d[a] + i[a] / (space[a] / d[a]);
    return n;
}
inline Dims packed(const Dims& d) { Dims s(d.size(), 1); for (size_t i = d.size(); i-- > 1;) s[i - 1] = s[i] * d[i]; return s; }
// Strides with the dims in another memory order, outermost first, and `gap` elements left out after each row.
inline Dims ordered(const Dims& d, const std::vector<int>& order, int64_t gap = 0) {
    Dims s(d.size());
    int64_t step = 1;
    for (size_t k = order.size(); k-- > 0;) { s[order[k]] = step; step = step * d[order[k]] + (k + 1 == order.size() ? gap : 0); }
    return s;
}
inline double difference(const Values& a, const Values& b) {
    double worst = a.size() == b.size() ? 0 : INFINITY;
    for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
        if ((std::isnan(a[i]) && std::isnan(b[i])) || a[i] == b[i]) continue;
        const double e = std::fabs(a[i] - b[i]);
        if (!(e <= worst)) worst = std::isnan(e) ? INFINITY : e;
    }
    return worst;
}
inline bool same(const Values& got, const Values& want, double tol, const std::string& what) {
    const double d = difference(got, want);
    return check(d <= tol, what + ": off by " + std::to_string(d));
}

// ── Descriptors ──────────────────────────────────────────────────────────────
struct Attr {   // one attribute and its value
    cudnnBackendAttributeName_t name;
    cudnnBackendAttributeType_t type;
    std::vector<uint8_t> bytes;
    int64_t count;
    template <typename T>
    Attr(cudnnBackendAttributeName_t n, cudnnBackendAttributeType_t t, const std::vector<T>& v)
        : name(n), type(t), bytes(v.size() * sizeof(T)), count(static_cast<int64_t>(v.size())) {
        if (!v.empty()) std::memcpy(bytes.data(), v.data(), bytes.size());
    }
};
inline Attr i64(cudnnBackendAttributeName_t n, const Dims& v) { return Attr(n, CUDNN_TYPE_INT64, v); }
inline Attr i32(cudnnBackendAttributeName_t n, int32_t v) { return Attr(n, CUDNN_TYPE_INT32, std::vector<int32_t>{v}); }
inline Attr f64(cudnnBackendAttributeName_t n, double v) { return Attr(n, CUDNN_TYPE_DOUBLE, std::vector<double>{v}); }
inline Attr flag(cudnnBackendAttributeName_t n, bool v) { return Attr(n, CUDNN_TYPE_BOOLEAN, std::vector<uint8_t>{static_cast<uint8_t>(v)}); }
template <typename E> Attr value(cudnnBackendAttributeName_t n, cudnnBackendAttributeType_t t, E v) { return Attr(n, t, std::vector<int32_t>{static_cast<int32_t>(v)}); }
inline Attr type(cudnnBackendAttributeName_t n, cudnnDataType_t v) { return value(n, CUDNN_TYPE_DATA_TYPE, v); }
inline Attr desc(cudnnBackendAttributeName_t n, const std::vector<Desc>& v) { return Attr(n, CUDNN_TYPE_BACKEND_DESCRIPTOR, v); }

class Tensor {
public:
    Dims dims, strides;
    cudnnDataType_t type;
    int64_t uid;
    bool isVirtual;
    Desc d = nullptr;
    std::vector<uint64_t> memory;

    int64_t offset(const Dims& i) const { int64_t o = 0; for (size_t a = 0; a < i.size(); ++a) o += i[a] * strides[a]; return o; }
    uint8_t* bytes() { return reinterpret_cast<uint8_t*>(memory.data()); }
    void* data() { return memory.data(); }
    Tensor& fill(const Values& v) { each(dims, [&](const Dims& i, int64_t k) { put(type, bytes(), offset(i), v[v.size() == 1 ? 0 : k]); }); return *this; }
    Tensor& random(double scale = 1) { each(dims, [&](const Dims& i, int64_t) { put(type, bytes(), offset(i), rnd() * scale); }); return *this; }
    Values read() { Values v(count(dims)); each(dims, [&](const Dims& i, int64_t k) { v[k] = get(type, bytes(), offset(i)); }); return v; }
};

// Owns the descriptors and tensors of a test.
class Graph {
public:
    explicit Graph(cudnnHandle_t h) : handle(h) {}
    Graph(const Graph&) = delete;
    Graph& operator=(const Graph&) = delete;
    ~Graph() { for (Desc d : owned_) cudnnBackendDestroyDescriptor(d); }

    cudnnHandle_t handle;

    Desc make(cudnnBackendDescriptorType_t t) {
        Desc d = nullptr;
        ok(cudnnBackendCreateDescriptor(t, &d), "create descriptor " + std::to_string(t));
        owned_.push_back(d);
        return d;
    }
    // Creates, sets and finalizes; the first status that is not success, in `status`.
    Desc make(cudnnBackendDescriptorType_t t, const std::vector<Attr>& attrs) {
        Desc d = make(t);
        status = CUDNN_STATUS_SUCCESS;
        for (const Attr& a : attrs) if (!status) status = cudnnBackendSetAttribute(d, a.name, a.type, a.count, a.bytes.data());
        if (!status) status = cudnnBackendFinalize(d);
        return d;
    }
    cudnnStatus_t status = CUDNN_STATUS_SUCCESS;

    Tensor& tensor(const Dims& dims, cudnnDataType_t type = CUDNN_DATA_FLOAT, Dims strides = {}, bool isVirtual = false, const std::vector<Attr>& more = {}) {
        tensors_.push_back(std::make_unique<Tensor>());
        Tensor& t = *tensors_.back();
        t.dims = dims;
        t.strides = strides.empty() ? packed(dims) : strides;
        t.type = type;
        t.uid = 100 + static_cast<int64_t>(tensors_.size());
        t.isVirtual = isVirtual;
        int64_t span = 1;
        for (size_t a = 0; a < dims.size(); ++a) span += (dims[a] - 1) * t.strides[a];
        if (!isVirtual) t.memory.assign(static_cast<size_t>((span * bitsOf(type) + 63) / 64), 0);
        std::vector<Attr> a = {dnntest::type(CUDNN_ATTR_TENSOR_DATA_TYPE, type), i64(CUDNN_ATTR_TENSOR_DIMENSIONS, dims), i64(CUDNN_ATTR_TENSOR_STRIDES, t.strides),
                               i64(CUDNN_ATTR_TENSOR_UNIQUE_ID, {t.uid}), i64(CUDNN_ATTR_TENSOR_BYTE_ALIGNMENT, {std::max(bitsOf(type) / 8, 1)}),
                               flag(CUDNN_ATTR_TENSOR_IS_VIRTUAL, isVirtual)};
        a.insert(a.end(), more.begin(), more.end());
        t.d = make(CUDNN_BACKEND_TENSOR_DESCRIPTOR, a);
        ok(status, "tensor");
        return t;
    }
    Tensor& hidden(const Dims& dims, cudnnDataType_t type = CUDNN_DATA_FLOAT, Dims strides = {}) { return tensor(dims, type, std::move(strides), true); }
    Tensor& scalar(double v, cudnnDataType_t type = CUDNN_DATA_FLOAT) { return tensor({1}, type).fill({v}); }

    // An operation from its tensors and what else it is described by.
    Desc op(cudnnBackendDescriptorType_t t, const std::vector<std::pair<cudnnBackendAttributeName_t, Tensor*>>& ports, std::vector<Attr> more = {}) {
        for (const auto& p : ports) more.push_back(desc(p.first, {p.second->d}));
        return make(t, more);
    }
    Desc graph(const std::vector<Desc>& ops) { return make(CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR, {desc(CUDNN_ATTR_OPERATIONGRAPH_OPS, ops), handleAttr(CUDNN_ATTR_OPERATIONGRAPH_HANDLE)}); }
    // The plan the heuristics give for a graph, as an application gets it.
    Desc plan(Desc graph, const std::vector<Attr>& more = {}) {
        const Desc heur = make(CUDNN_BACKEND_ENGINEHEUR_DESCRIPTOR, {desc(CUDNN_ATTR_ENGINEHEUR_OPERATION_GRAPH, {graph}),
                                                                     value(CUDNN_ATTR_ENGINEHEUR_MODE, CUDNN_TYPE_HEUR_MODE, CUDNN_HEUR_MODE_A)});
        if (!ok(status, "heuristics")) return nullptr;
        Desc config = make(CUDNN_BACKEND_ENGINECFG_DESCRIPTOR);
        int64_t n = 0;
        if (!ok(cudnnBackendGetAttribute(heur, CUDNN_ATTR_ENGINEHEUR_RESULTS, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &n, &config), "engine configuration")) return nullptr;
        std::vector<Attr> a = {desc(CUDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG, {config}), handleAttr(CUDNN_ATTR_EXECUTION_PLAN_HANDLE)};
        a.insert(a.end(), more.begin(), more.end());
        return make(CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR, a);
    }
    Desc pack(const std::vector<Tensor*>& tensors, const std::vector<Attr>& more = {}) {
        Dims ids;
        std::vector<void*> data;
        for (Tensor* t : tensors) if (!t->isVirtual) { ids.push_back(t->uid); data.push_back(t->data()); }
        std::vector<Attr> a = {i64(CUDNN_ATTR_VARIANT_PACK_UNIQUE_IDS, ids), Attr(CUDNN_ATTR_VARIANT_PACK_DATA_POINTERS, CUDNN_TYPE_VOID_PTR, data)};
        a.insert(a.end(), more.begin(), more.end());
        return make(CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR, a);
    }
    std::vector<Tensor*> all() { std::vector<Tensor*> v; for (auto& t : tensors_) v.push_back(t.get()); return v; }
    // Operations to execution with every tensor made so far.
    cudnnStatus_t run(const std::vector<Desc>& ops) {
        const Desc g = graph(ops);
        if (status) return status;
        const Desc p = plan(g);
        if (status) return status;
        const Desc v = pack(all());
        return status ? status : cudnnBackendExecute(handle, p, v);
    }
    Attr handleAttr(cudnnBackendAttributeName_t n) const { return Attr(n, CUDNN_TYPE_HANDLE, std::vector<cudnnHandle_t>{handle}); }

private:
    std::vector<Desc> owned_;
    std::vector<std::unique_ptr<Tensor>> tensors_;
};

}  // namespace dnntest
