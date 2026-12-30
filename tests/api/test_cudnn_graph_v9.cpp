/**
 * Test: cuDNN operation graphs as a whole: several operations with virtual tensors between them, tensor
 * forms (scalars by value, vectorized, ragged), what each descriptor checks and gives back, shapes given
 * at execution, plans, kernel caches and devices as JSON, and plans inside CUDA graphs (captured, added,
 * updated, cloned). (Each operation by itself: test_cudnn_backend_v8, test_cudnn_resample_bwd.)
 */
#include "../common/cudnn_graph.h"
#include "vgre/core/runtime_engine.h"
#include "vgre/core/virtual_gpu_device.h"

using namespace dnntest;

#define A(a) CUDNN_ATTR_OPERATION_##a
#define OP(o) CUDNN_BACKEND_OPERATION_##o##_DESCRIPTOR

namespace {

Desc pointwise(Graph& g, cudnnPointwiseMode_t m, std::vector<std::pair<cudnnBackendAttributeName_t, Tensor*>> ports) {
    const Desc d = g.make(CUDNN_BACKEND_POINTWISE_DESCRIPTOR, {value(CUDNN_ATTR_POINTWISE_MODE, CUDNN_TYPE_POINTWISE_MODE, m), type(CUDNN_ATTR_POINTWISE_MATH_PREC, CUDNN_DATA_FLOAT)});
    return g.op(OP(POINTWISE), ports, {desc(A(POINTWISE_PW_DESCRIPTOR), {d})});
}
Desc binary(Graph& g, cudnnPointwiseMode_t m, Tensor& x, Tensor& b, Tensor& y) { return pointwise(g, m, {{A(POINTWISE_XDESC), &x}, {A(POINTWISE_BDESC), &b}, {A(POINTWISE_YDESC), &y}}); }
Desc unary(Graph& g, cudnnPointwiseMode_t m, Tensor& x, Tensor& y) { return pointwise(g, m, {{A(POINTWISE_XDESC), &x}, {A(POINTWISE_YDESC), &y}}); }
Desc product(Graph& g, Tensor& a, Tensor& b, Tensor& c) {
    const Desc m = g.make(CUDNN_BACKEND_MATMUL_DESCRIPTOR, {type(CUDNN_ATTR_MATMUL_COMP_TYPE, CUDNN_DATA_FLOAT)});
    return g.op(OP(MATMUL), {{A(MATMUL_ADESC), &a}, {A(MATMUL_BDESC), &b}, {A(MATMUL_CDESC), &c}}, {desc(A(MATMUL_DESC), {m})});
}
Desc reduce(Graph& g, cudnnReduceTensorOp_t r, Tensor& x, Tensor& y) {
    const Desc d = g.make(CUDNN_BACKEND_REDUCTION_DESCRIPTOR, {value(CUDNN_ATTR_REDUCTION_OPERATOR, CUDNN_TYPE_REDUCTION_OPERATOR_TYPE, r), type(CUDNN_ATTR_REDUCTION_COMP_TYPE, CUDNN_DATA_FLOAT)});
    return g.op(OP(REDUCTION), {{A(REDUCTION_XDESC), &x}, {A(REDUCTION_YDESC), &y}}, {desc(A(REDUCTION_DESC), {d})});
}
std::string text(Desc d, cudnnBackendAttributeName_t a, const std::string& what) {
    int64_t n = 0;
    ok(cudnnBackendGetAttribute(d, a, CUDNN_TYPE_CHAR, 0, &n, nullptr), what + " length");
    std::string s(static_cast<size_t>(n), ' ');
    ok(cudnnBackendGetAttribute(d, a, CUDNN_TYPE_CHAR, n, &n, &s[0]), what);
    check(n > 1 && s.back() == '\0', what + " ends with a NUL");
    return s;
}
Attr chars(cudnnBackendAttributeName_t a, const std::string& s) { return Attr(a, CUDNN_TYPE_CHAR, std::vector<char>(s.begin(), s.end())); }

// y = relu(x w + b), the simplest graph with something virtual in it. Its tensors in order: x w b y.
struct Layer { Tensor *x, *w, *b, *p, *s, *y; std::vector<Desc> ops; };
Layer layer(Graph& g, int64_t rows = 3, cudnnPointwiseMode_t last = CUDNN_POINTWISE_RELU_FWD) {
    Layer l;
    l.x = &g.tensor({rows, 4}).random(); l.w = &g.tensor({4, 5}).random(); l.b = &g.tensor({1, 5}).random();
    l.p = &g.hidden({rows, 5}); l.s = &g.hidden({rows, 5}); l.y = &g.tensor({rows, 5});
    // given in the wrong order: the graph sorts them
    l.ops = {unary(g, last, *l.s, *l.y), binary(g, CUDNN_POINTWISE_ADD, *l.p, *l.b, *l.s), product(g, *l.x, *l.w, *l.p)};
    ok(g.status, "layer");
    return l;
}
Values layerWants(const Values& x, const Values& w, const Values& b) {
    Values y(x.size() / 4 * 5, 0);
    for (size_t i = 0; i < y.size(); ++i) {
        for (int k = 0; k < 4; ++k) y[i] += x[i / 5 * 4 + k] * w[k * 5 + i % 5];
        y[i] = std::max(0.0, y[i] + b[i % 5]);
    }
    return y;
}

void several(cudnnHandle_t h) {
    {
        Graph g(h);
        const Layer l = layer(g);
        ok(g.run(l.ops), "layer");
        same(l.y->read(), layerWants(l.x->read(), l.w->read(), l.b->read()), 1e-6, "layer");
    }
    {   // attention spelled out: transposed reshape, products, a scalar by value, softmax in five steps
        Graph g(h);
        const int64_t B = 2, H = 2, S = 5, D = 3;
        Tensor &q = g.tensor({B, H, S, D}).random(), &k = g.tensor({B, S, H, D}).random(), &v = g.tensor({B, H, S, D}).random(), &o = g.tensor({B, H, S, D}), &o2 = g.tensor({B, H, S, D});
        Tensor &kt = g.hidden({B, H, D, S}, CUDNN_DATA_FLOAT, {k.strides[0], k.strides[2], k.strides[3], k.strides[1]});
        Tensor &scale = g.tensor({1, 1, 1, 1}, CUDNN_DATA_FLOAT, {}, false, {flag(CUDNN_ATTR_TENSOR_IS_BY_VALUE, true)}).fill({0.6});
        const Dims full = {B, H, S, S}, one = {B, H, S, 1};
        Tensor &e = g.hidden(full), &es = g.hidden(full), &top = g.hidden(one), &d = g.hidden(full), &x = g.hidden(full), &sum = g.hidden(one), &p = g.hidden(full);
        const std::vector<Desc> ops = {g.op(OP(RESHAPE), {{A(RESHAPE_XDESC), &k}, {A(RESHAPE_YDESC), &kt}}), product(g, q, kt, e), binary(g, CUDNN_POINTWISE_MUL, e, scale, es), reduce(g, CUDNN_REDUCE_TENSOR_MAX, es, top),
                                       binary(g, CUDNN_POINTWISE_SUB, es, top, d), unary(g, CUDNN_POINTWISE_EXP, d, x), reduce(g, CUDNN_REDUCE_TENSOR_ADD, x, sum), binary(g, CUDNN_POINTWISE_DIV, x, sum, p), product(g, p, v, o)};
        ok(g.run(ops), "attention, spelled out");
        // the one operation for it, with the keys' heads before their positions
        Tensor &k2 = g.tensor({B, H, S, D}), &sc = g.scalar(0.6);
        const Values kv = k.read();
        Values turned(kv.size());
        each({B, H, S, D}, [&](const Dims& i, int64_t n) { turned[n] = kv[((i[0] * S + i[2]) * H + i[1]) * D + i[3]]; });
        k2.fill(turned);
        ok(g.run({g.op(OP(SDPA_FWD), {{A(SDPA_FWD_QDESC), &q}, {A(SDPA_FWD_KDESC), &k2}, {A(SDPA_FWD_VDESC), &v}, {A(SDPA_FWD_SCALEDESC), &sc}, {A(SDPA_FWD_ODESC), &o2}})}), "attention");
        const Values got = o.read();
        same(got, o2.read(), 2e-6, "attention spelled out is attention");
        check(std::fabs(got[7]) > 1e-3, "attention is not 0");
    }
    {   // a virtual tensor rounds to its type
        Graph g(h);
        Tensor &x = g.tensor({4}).fill({1.0009765625 + 1.0 / 4096, 0.3, 300.7, -5.2}), &t = g.hidden({4}, CUDNN_DATA_HALF), &n = g.hidden({4}, CUDNN_DATA_INT8), &y = g.tensor({4}), &z = g.tensor({4});
        ok(g.run({unary(g, CUDNN_POINTWISE_IDENTITY, x, t), unary(g, CUDNN_POINTWISE_IDENTITY, t, y), unary(g, CUDNN_POINTWISE_IDENTITY, x, n), unary(g, CUDNN_POINTWISE_IDENTITY, n, z)}), "casts");
        Values want;
        for (double e : x.read()) want.push_back(decode(CUDNN_DATA_HALF, encode(CUDNN_DATA_HALF, e)));
        same(y.read(), want, 0, "through a half");
        const Values c = z.read();
        check(c[0] == 1 && c[1] == 0 && c[2] == 127 && c[3] == -5, "through an int8 it rounds and saturates");
    }
}

// What tensors can be: vectorized channels, ragged batches.
void forms(cudnnHandle_t h) {
    {
        Graph g(h);   // 8 channels as 2 vectors of 4: N, C / 4, W, then the vector
        Tensor &y = g.tensor({2, 8, 3}, CUDNN_DATA_INT8), &mem = g.tensor({48}, CUDNN_DATA_INT8).random(100);
        Tensor &x = g.tensor({2, 2, 3}, CUDNN_DATA_INT8, {}, false, {i64(CUDNN_ATTR_TENSOR_VECTOR_COUNT, {4}), i64(CUDNN_ATTR_TENSOR_VECTORIZED_DIMENSION, {1})});
        x.memory = mem.memory;
        const Values m = mem.read();
        Values want(48);
        each({2, 8, 3}, [&](const Dims& i, int64_t n) { want[n] = m[((i[0] * 2 + i[1] / 4) * 3 + i[2]) * 4 + i[1] % 4]; });
        ok(g.run({unary(g, CUDNN_POINTWISE_IDENTITY, x, y)}), "vectorized");
        same(y.read(), want, 0, "vectorized channels");
    }
    {
        Graph g(h);   // rows of 3, 0 and 5 values one after the other
        Tensor& off = g.tensor({4}, CUDNN_DATA_INT32).fill({0, 3, 3, 8});
        Tensor &x = g.tensor({3, 5}, CUDNN_DATA_FLOAT, {}, false, {desc(CUDNN_ATTR_TENSOR_RAGGED_OFFSET_DESC, {off.d})}), &y = g.tensor({3, 5}), &two = g.scalar(2),
               &back = g.tensor({3, 5}, CUDNN_DATA_FLOAT, {}, false, {desc(CUDNN_ATTR_TENSOR_RAGGED_OFFSET_DESC, {off.d})}).fill({9});
        for (int i = 0; i < 8; ++i) put(CUDNN_DATA_FLOAT, x.bytes(), i, i + 1);
        ok(g.run({binary(g, CUDNN_POINTWISE_MUL, x, two, y), binary(g, CUDNN_POINTWISE_MUL, y, two, back)}), "ragged");
        same(y.read(), {2, 4, 6, 0, 0, 0, 0, 0, 0, 0, 8, 10, 12, 14, 16}, 0, "ragged input");
        Values m(15), want(15, 9);
        for (int i = 0; i < 15; ++i) { m[i] = get(CUDNN_DATA_FLOAT, back.bytes(), i); if (i < 8) want[i] = 4 * (i + 1); }
        same(m, want, 0, "ragged output");
    }
}

void graphRules(cudnnHandle_t h) {
    Graph g(h);
    Tensor &x = g.tensor({4}).random(), &a = g.hidden({4}), &b = g.hidden({4}), &y = g.tensor({4});
    const Desc one = unary(g, CUDNN_POINTWISE_ABS, x, a), two = unary(g, CUDNN_POINTWISE_ABS, a, b), three = unary(g, CUDNN_POINTWISE_ABS, b, y);
    g.graph({three, two, one});
    ok(g.status, "a chain");
    g.graph({two, three});
    is(g.status, CUDNN_STATUS_BAD_PARAM, "a virtual tensor nothing computes");
    g.graph({one, unary(g, CUDNN_POINTWISE_EXP, x, a), two, three});
    is(g.status, CUDNN_STATUS_BAD_PARAM_DUPLICATED_ENTRIES, "a tensor written twice");
    g.graph({binary(g, CUDNN_POINTWISE_ADD, x, b, a), two, three});
    is(g.status, CUDNN_STATUS_BAD_PARAM, "a cycle");
    // the same id for two different tensors
    Tensor& other = g.tensor({2, 2});
    const Desc clash = g.make(CUDNN_BACKEND_TENSOR_DESCRIPTOR, {type(CUDNN_ATTR_TENSOR_DATA_TYPE, CUDNN_DATA_FLOAT), i64(CUDNN_ATTR_TENSOR_DIMENSIONS, {2, 2}), i64(CUDNN_ATTR_TENSOR_STRIDES, {2, 1}),
                                                                i64(CUDNN_ATTR_TENSOR_UNIQUE_ID, {x.uid}), i64(CUDNN_ATTR_TENSOR_BYTE_ALIGNMENT, {4})});
    const Desc pw = g.make(CUDNN_BACKEND_POINTWISE_DESCRIPTOR, {value(CUDNN_ATTR_POINTWISE_MODE, CUDNN_TYPE_POINTWISE_MODE, CUDNN_POINTWISE_ABS), type(CUDNN_ATTR_POINTWISE_MATH_PREC, CUDNN_DATA_FLOAT)});
    const Desc four = g.make(OP(POINTWISE), {desc(A(POINTWISE_PW_DESCRIPTOR), {pw}), desc(A(POINTWISE_XDESC), {clash}), desc(A(POINTWISE_YDESC), {other.d})});
    g.graph({one, two, three, four});
    is(g.status, CUDNN_STATUS_BAD_PARAM_DUPLICATED_ENTRIES, "one id for two tensors");

    // the variant pack
    const Desc plan = g.plan(g.graph({one, two, three}));
    is(cudnnBackendExecute(h, plan, g.pack({&x})), CUDNN_STATUS_BAD_PARAM_NULL_POINTER, "a tensor without memory");
    auto pack = [&](void* px, void* py) {
        return g.make(CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR, {i64(CUDNN_ATTR_VARIANT_PACK_UNIQUE_IDS, {x.uid, y.uid}), Attr(CUDNN_ATTR_VARIANT_PACK_DATA_POINTERS, CUDNN_TYPE_VOID_PTR, std::vector<void*>{px, py})});
    };
    is(cudnnBackendExecute(h, plan, pack(x.data(), nullptr)), CUDNN_STATUS_BAD_PARAM_NULL_POINTER, "a null pointer");
    is(cudnnBackendExecute(h, plan, pack(x.bytes() + 1, y.data())), CUDNN_STATUS_BAD_PARAM_MISALIGNED_POINTER, "a misaligned pointer");
    is(cudnnBackendExecute(nullptr, plan, pack(x.data(), y.data())), CUDNN_STATUS_BAD_PARAM_NULL_POINTER, "no handle");
    is(cudnnBackendExecute(h, one, plan), CUDNN_STATUS_BAD_PARAM_DESCRIPTOR_TYPE, "an operation for a plan");
    is(cudnnBackendExecute(h, plan, g.make(CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR)), CUDNN_STATUS_BAD_PARAM_NOT_FINALIZED, "an unfinished pack");
    g.make(CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR, {i64(CUDNN_ATTR_VARIANT_PACK_UNIQUE_IDS, {x.uid, y.uid}), Attr(CUDNN_ATTR_VARIANT_PACK_DATA_POINTERS, CUDNN_TYPE_VOID_PTR, std::vector<void*>{x.data()})});
    is(g.status, CUDNN_STATUS_BAD_PARAM, "two ids and one pointer");
    ok(cudnnBackendExecute(h, plan, pack(x.data(), y.data())), "the chain");
}

void descriptorRules(cudnnHandle_t h) {
    Graph g(h);
    Desc t = g.make(CUDNN_BACKEND_TENSOR_DESCRIPTOR);
    const int64_t dims[2] = {3, 4}, strides[2] = {4, 1}, id = 7, align = 4;
    const cudnnDataType_t f = CUDNN_DATA_FLOAT;
    int64_t got[4] = {0, 0, -1, -1}, n = 0;
    auto put64 = [&](cudnnBackendAttributeName_t a, int64_t c, const int64_t* v) { return cudnnBackendSetAttribute(t, a, CUDNN_TYPE_INT64, c, v); };
    is(cudnnBackendGetAttribute(t, CUDNN_ATTR_TENSOR_DIMENSIONS, CUDNN_TYPE_INT64, 2, &n, got), CUDNN_STATUS_NOT_INITIALIZED, "reading an unfinished descriptor");
    is(cudnnBackendFinalize(t), CUDNN_STATUS_BAD_PARAM, "a tensor without anything");
    is(cudnnBackendSetAttribute(t, CUDNN_ATTR_TENSOR_DATA_TYPE, CUDNN_TYPE_INT64, 1, &id), CUDNN_STATUS_BAD_PARAM_ATTRIBUTE_TYPE, "a data type as an int64");
    is(put64(CUDNN_ATTR_VARIANT_PACK_UNIQUE_IDS, 1, &id), CUDNN_STATUS_BAD_PARAM, "an attribute of another descriptor");
    is(put64(CUDNN_ATTR_TENSOR_DIMENSIONS, 2, nullptr), CUDNN_STATUS_BAD_PARAM_NULL_POINTER, "no values");
    ok(put64(CUDNN_ATTR_TENSOR_DIMENSIONS, 2, dims), "dimensions"); ok(put64(CUDNN_ATTR_TENSOR_STRIDES, 2, strides), "strides"); ok(put64(CUDNN_ATTR_TENSOR_UNIQUE_ID, 1, &id), "id");
    ok(cudnnBackendSetAttribute(t, CUDNN_ATTR_TENSOR_DATA_TYPE, CUDNN_TYPE_DATA_TYPE, 1, &f), "data type");
    is(cudnnBackendFinalize(t), CUDNN_STATUS_BAD_PARAM, "a tensor without an alignment");
    ok(put64(CUDNN_ATTR_TENSOR_BYTE_ALIGNMENT, 1, &align), "alignment");
    ok(cudnnBackendFinalize(t), "tensor");
    is(put64(CUDNN_ATTR_TENSOR_UNIQUE_ID, 1, &id), CUDNN_STATUS_NOT_INITIALIZED, "setting a finished descriptor");
    ok(cudnnBackendGetAttribute(t, CUDNN_ATTR_TENSOR_DIMENSIONS, CUDNN_TYPE_INT64, 4, &n, got), "dimensions");
    check(n == 2 && got[0] == 3 && got[1] == 4 && got[2] == -1, "as many values as there are");
    ok(cudnnBackendGetAttribute(t, CUDNN_ATTR_TENSOR_STRIDES, CUDNN_TYPE_INT64, 1, nullptr, got), "without asking for the count");
    check(got[0] == 4 && got[1] == 4, "as many values as asked for");
    uint8_t is1 = 9;
    ok(cudnnBackendGetAttribute(t, CUDNN_ATTR_TENSOR_IS_VIRTUAL, CUDNN_TYPE_BOOLEAN, 1, &n, &is1), "a default");
    check(is1 == 0 && n == 1, "a default's value");
    g.make(CUDNN_BACKEND_TENSOR_DESCRIPTOR, {type(CUDNN_ATTR_TENSOR_DATA_TYPE, f), i64(CUDNN_ATTR_TENSOR_DIMENSIONS, {3, 4}), i64(CUDNN_ATTR_TENSOR_STRIDES, {4}), i64(CUDNN_ATTR_TENSOR_UNIQUE_ID, {1}), i64(CUDNN_ATTR_TENSOR_BYTE_ALIGNMENT, {4})});
    is(g.status, CUDNN_STATUS_BAD_PARAM, "two dimensions and one stride");

    // values out of range
    const auto tensorWith = [&](cudnnDataType_t ty, int64_t alignment, int64_t vectors) {
        g.make(CUDNN_BACKEND_TENSOR_DESCRIPTOR, {type(CUDNN_ATTR_TENSOR_DATA_TYPE, ty), i64(CUDNN_ATTR_TENSOR_DIMENSIONS, {3, 4}), i64(CUDNN_ATTR_TENSOR_STRIDES, {4, 1}), i64(CUDNN_ATTR_TENSOR_UNIQUE_ID, {1}),
                                                 i64(CUDNN_ATTR_TENSOR_BYTE_ALIGNMENT, {alignment}), i64(CUDNN_ATTR_TENSOR_VECTOR_COUNT, {vectors}), i64(CUDNN_ATTR_TENSOR_VECTORIZED_DIMENSION, {1})});
        return g.status;
    };
    ok(tensorWith(f, 4, 1), "aligned"); ok(tensorWith(CUDNN_DATA_INT8, 1, 4), "vectors of 4"); ok(tensorWith(CUDNN_DATA_INT8, 1, 32), "vectors of 32");
    is(tensorWith(f, 0, 1), CUDNN_STATUS_BAD_PARAM, "alignment 0"); is(tensorWith(f, 2, 1), CUDNN_STATUS_BAD_PARAM, "alignment under the element's");
    is(tensorWith(f, 4, 4), CUDNN_STATUS_NOT_SUPPORTED, "vectors of floats"); is(tensorWith(CUDNN_DATA_INT8, 1, 8), CUDNN_STATUS_NOT_SUPPORTED, "vectors of 8");
    const auto convolution = [&](int64_t dilation, int64_t stride, int64_t pre, int64_t post) {
        g.make(CUDNN_BACKEND_CONVOLUTION_DESCRIPTOR, {value(CUDNN_ATTR_CONVOLUTION_CONV_MODE, CUDNN_TYPE_CONVOLUTION_MODE, CUDNN_CROSS_CORRELATION), type(CUDNN_ATTR_CONVOLUTION_COMP_TYPE, f), i64(CUDNN_ATTR_CONVOLUTION_SPATIAL_DIMS, {2}),
                                                      i64(CUDNN_ATTR_CONVOLUTION_DILATIONS, {1, dilation}), i64(CUDNN_ATTR_CONVOLUTION_FILTER_STRIDES, {1, stride}), i64(CUDNN_ATTR_CONVOLUTION_PRE_PADDINGS, {0, pre}),
                                                      i64(CUDNN_ATTR_CONVOLUTION_POST_PADDINGS, {0, post})});
        return g.status;
    };
    ok(convolution(1, 1, 0, 0), "convolution");
    is(convolution(0, 1, 0, 0), CUDNN_STATUS_BAD_PARAM, "dilation 0"); is(convolution(1, 0, 0, 0), CUDNN_STATUS_BAD_PARAM, "stride 0"); is(convolution(1, 1, -1, 0), CUDNN_STATUS_BAD_PARAM, "padding -1");

    // reals convert between float and double; descriptors come back into the caller's own
    const Desc pw = g.make(CUDNN_BACKEND_POINTWISE_DESCRIPTOR, {value(CUDNN_ATTR_POINTWISE_MODE, CUDNN_TYPE_POINTWISE_MODE, CUDNN_POINTWISE_ELU_FWD), type(CUDNN_ATTR_POINTWISE_MATH_PREC, f), f64(CUDNN_ATTR_POINTWISE_ELU_ALPHA, 1.5)});
    ok(g.status, "pointwise");
    float real = 0;
    ok(cudnnBackendGetAttribute(pw, CUDNN_ATTR_POINTWISE_ELU_ALPHA, CUDNN_TYPE_FLOAT, 1, nullptr, &real), "a double as a float");
    check(real == 1.5f, "a double as a float");
    is(cudnnBackendGetAttribute(pw, CUDNN_ATTR_POINTWISE_ELU_ALPHA, CUDNN_TYPE_INT64, 1, nullptr, got), CUDNN_STATUS_BAD_PARAM_ATTRIBUTE_TYPE, "a double as an int64");
    Tensor &x = g.tensor({3}).random(), &y = g.tensor({3});
    const Desc op = g.op(OP(POINTWISE), {{A(POINTWISE_XDESC), &x}, {A(POINTWISE_YDESC), &y}}, {desc(A(POINTWISE_PW_DESCRIPTOR), {pw})});
    Desc mine = g.make(CUDNN_BACKEND_TENSOR_DESCRIPTOR), wrong = g.make(CUDNN_BACKEND_POINTWISE_DESCRIPTOR);
    ok(cudnnBackendGetAttribute(op, A(POINTWISE_XDESC), CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &n, &mine), "an operation's tensor");
    int64_t uid = 0;
    ok(cudnnBackendGetAttribute(mine, CUDNN_ATTR_TENSOR_UNIQUE_ID, CUDNN_TYPE_INT64, 1, nullptr, &uid), "its id");
    check(uid == x.uid && n == 1, "an operation's tensor is the one it was given");
    is(cudnnBackendGetAttribute(op, A(POINTWISE_XDESC), CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &n, &wrong), CUDNN_STATUS_BAD_PARAM_DESCRIPTOR_TYPE, "a tensor into a pointwise descriptor");
    // what a descriptor holds must fit and be finished
    Desc bare = g.make(OP(POINTWISE));
    is(cudnnBackendSetAttribute(bare, A(POINTWISE_XDESC), CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &pw), CUDNN_STATUS_BAD_PARAM_DESCRIPTOR_TYPE, "a pointwise descriptor for a tensor");
    g.op(OP(POINTWISE), {{A(POINTWISE_XDESC), &x}, {A(POINTWISE_YDESC), &y}}, {desc(A(POINTWISE_PW_DESCRIPTOR), {wrong})});
    is(g.status, CUDNN_STATUS_BAD_PARAM_NOT_FINALIZED, "an unfinished descriptor inside another");
    const int32_t noMode = 24;
    is(cudnnBackendSetAttribute(wrong, CUDNN_ATTR_POINTWISE_MODE, CUDNN_TYPE_POINTWISE_MODE, 1, &noMode), CUDNN_STATUS_BAD_PARAM, "a mode that does not exist");

    // a descriptor's content outlives it, and an initialized one is empty again
    Desc d = nullptr;
    ok(cudnnBackendCreateDescriptor(CUDNN_BACKEND_POINTWISE_DESCRIPTOR, &d), "create");
    ok(cudnnBackendDestroyDescriptor(d), "destroy");
    is(cudnnBackendDestroyDescriptor(d), CUDNN_STATUS_BAD_PARAM, "destroying twice");
    is(cudnnBackendFinalize(d), CUDNN_STATUS_BAD_PARAM, "using a destroyed descriptor");
    ok(cudnnBackendDestroyDescriptor(nullptr), "destroying nothing");
    ok(cudnnBackendInitialize(x.d), "initialize");
    is(cudnnBackendGetAttribute(x.d, CUDNN_ATTR_TENSOR_UNIQUE_ID, CUDNN_TYPE_INT64, 1, nullptr, &uid), CUDNN_STATUS_NOT_INITIALIZED, "an initialized descriptor is unfinished");
    ok(g.run({op}), "an operation whose tensor descriptor was used again");
    Values want;
    for (double e : x.read()) want.push_back(e < 0 ? 1.5 * std::expm1(e) : e);
    same(y.read(), want, 1e-6, "an operation whose tensor descriptor was used again");
}

// Engines: one, without a workspace, usable from CUDA graphs, without knobs.
void engines(cudnnHandle_t h) {
    Graph g(h);
    const Layer l = layer(g);
    const Desc graph = g.graph(l.ops);
    int64_t n = 0, v = -1;
    ok(cudnnBackendGetAttribute(graph, CUDNN_ATTR_OPERATIONGRAPH_ENGINE_GLOBAL_COUNT, CUDNN_TYPE_INT64, 1, &n, &v), "engine count");
    check(v == 1, "one engine");
    const Desc engine = g.make(CUDNN_BACKEND_ENGINE_DESCRIPTOR, {desc(CUDNN_ATTR_ENGINE_OPERATION_GRAPH, {graph}), i64(CUDNN_ATTR_ENGINE_GLOBAL_INDEX, {0})});
    ok(g.status, "engine");
    int32_t note = -1;
    ok(cudnnBackendGetAttribute(engine, CUDNN_ATTR_ENGINE_BEHAVIOR_NOTE, CUDNN_TYPE_BEHAVIOR_NOTE, 1, &n, &note), "behavior note");
    check(n == 1 && note == CUDNN_BEHAVIOR_NOTE_SUPPORTS_CUDA_GRAPH_NATIVE_API, "behavior note");
    // a null array asks for the count, whatever was requested (cudnn_frontend asks this way)
    n = -1;
    ok(cudnnBackendGetAttribute(engine, CUDNN_ATTR_ENGINE_BEHAVIOR_NOTE, CUDNN_TYPE_BEHAVIOR_NOTE, CUDNN_BEHAVIOR_NOTE_TYPE_COUNT, &n, nullptr), "count of behavior notes");
    check(n == 1, "count of behavior notes");
    n = -1;
    ok(cudnnBackendGetAttribute(engine, CUDNN_ATTR_ENGINE_NUMERICAL_NOTE, CUDNN_TYPE_NUMERICAL_NOTE, CUDNN_NUMERICAL_NOTE_TYPE_COUNT, &n, nullptr), "count of numerical notes");
    check(n == 0, "count of numerical notes");
    check(cudnnBackendGetAttribute(engine, CUDNN_ATTR_ENGINE_BEHAVIOR_NOTE, CUDNN_TYPE_BEHAVIOR_NOTE, 1, nullptr, nullptr) == CUDNN_STATUS_BAD_PARAM_NULL_POINTER, "nowhere to write");
    ok(cudnnBackendGetAttribute(engine, CUDNN_ATTR_ENGINE_KNOB_INFO, CUDNN_TYPE_BACKEND_DESCRIPTOR, 0, &n, nullptr), "knobs");
    check(n == 0, "no knobs");
    g.make(CUDNN_BACKEND_ENGINE_DESCRIPTOR, {desc(CUDNN_ATTR_ENGINE_OPERATION_GRAPH, {graph}), i64(CUDNN_ATTR_ENGINE_GLOBAL_INDEX, {1})});
    is(g.status, CUDNN_STATUS_BAD_PARAM, "an engine there is not");
    const Desc config = g.make(CUDNN_BACKEND_ENGINECFG_DESCRIPTOR, {desc(CUDNN_ATTR_ENGINECFG_ENGINE, {engine})});
    const Desc plan = g.make(CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR, {desc(CUDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG, {config}), g.handleAttr(CUDNN_ATTR_EXECUTION_PLAN_HANDLE)});
    ok(g.status, "a plan from an engine");
    ok(cudnnBackendGetAttribute(plan, CUDNN_ATTR_EXECUTION_PLAN_WORKSPACE_SIZE, CUDNN_TYPE_INT64, 1, &n, &v), "workspace size");
    check(v == 0, "no workspace");
    ok(cudnnBackendExecute(h, plan, g.pack(g.all())), "a plan from an engine");
    same(l.y->read(), layerWants(l.x->read(), l.w->read(), l.b->read()), 1e-6, "a plan from an engine");
    const Desc knob = g.make(CUDNN_BACKEND_KNOB_CHOICE_DESCRIPTOR, {value(CUDNN_ATTR_KNOB_CHOICE_KNOB_TYPE, CUDNN_TYPE_KNOB_TYPE, CUDNN_KNOB_TYPE_SPLIT_H), i64(CUDNN_ATTR_KNOB_CHOICE_KNOB_VALUE, {1})});
    ok(g.status, "knob choice");
    g.make(CUDNN_BACKEND_ENGINECFG_DESCRIPTOR, {desc(CUDNN_ATTR_ENGINECFG_ENGINE, {engine}), desc(CUDNN_ATTR_ENGINECFG_KNOB_CHOICES, {knob})});
    is(g.status, CUDNN_STATUS_NOT_SUPPORTED, "a knob's value for an engine without knobs");
}

void json(cudnnHandle_t h) {
    std::string plan, cache, device;
    Values wants;
    std::vector<uint64_t> x, w, b;
    int64_t ids[4];
    {
        Graph g(h);
        const Layer l = layer(g);
        const Desc graph = g.graph(l.ops), kernels = g.make(CUDNN_BACKEND_KERNEL_CACHE_DESCRIPTOR, {desc(CUDNN_ATTR_KERNEL_CACHE_OPERATION_GRAPH, {graph})});
        ok(g.status, "kernel cache");
        Desc p = g.plan(graph, {desc(CUDNN_ATTR_EXECUTION_PLAN_KERNEL_CACHE, {kernels})});
        ok(g.status, "a plan with a kernel cache");
        plan = text(p, CUDNN_ATTR_EXECUTION_PLAN_JSON_REPRESENTATION, "plan as JSON");
        cache = text(kernels, CUDNN_ATTR_KERNEL_CACHE_JSON_REPRESENTATION, "kernel cache as JSON");
        const Desc dev = g.make(CUDNN_BACKEND_DEVICEPROP_DESCRIPTOR, {g.handleAttr(CUDNN_ATTR_DEVICEPROP_HANDLE)});
        ok(g.status, "device");
        device = text(dev, CUDNN_ATTR_DEVICEPROP_JSON_REPRESENTATION, "device as JSON");
        wants = layerWants(l.x->read(), l.w->read(), l.b->read());
        x = l.x->memory; w = l.w->memory; b = l.b->memory;
        const Tensor* t[4] = {l.x, l.w, l.b, l.y};
        for (int i = 0; i < 4; ++i) ids[i] = t[i]->uid;
    }
    // everything the plan was made from is gone
    Graph g(h);
    const Desc p = g.make(CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR, {chars(CUDNN_ATTR_EXECUTION_PLAN_JSON_REPRESENTATION, plan), g.handleAttr(CUDNN_ATTR_EXECUTION_PLAN_HANDLE)});
    ok(g.status, "a plan from JSON");
    std::vector<float> y(15);
    const Desc pack = g.make(CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR, {i64(CUDNN_ATTR_VARIANT_PACK_UNIQUE_IDS, Dims(ids, ids + 4)),
        Attr(CUDNN_ATTR_VARIANT_PACK_DATA_POINTERS, CUDNN_TYPE_VOID_PTR, std::vector<void*>{x.data(), w.data(), b.data(), y.data()})});
    ok(cudnnBackendExecute(h, p, pack), "a plan from JSON");
    same(Values(y.begin(), y.end()), wants, 1e-6, "a plan from JSON");
    check(text(p, CUDNN_ATTR_EXECUTION_PLAN_JSON_REPRESENTATION, "the plan again") == plan, "a plan from JSON gives the same JSON");
    auto load = [&](std::string s) {
        g.make(CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR, {chars(CUDNN_ATTR_EXECUTION_PLAN_JSON_REPRESENTATION, s), g.handleAttr(CUDNN_ATTR_EXECUTION_PLAN_HANDLE)});
        return g.status;
    };
    is(load("{}"), CUDNN_STATUS_BAD_PARAM, "JSON that is no plan");
    is(load(plan.substr(0, plan.size() / 2)), CUDNN_STATUS_BAD_PARAM, "half a plan");
    is(load(cache), CUDNN_STATUS_BAD_PARAM, "a kernel cache for a plan");
    std::string old = plan;
    const std::string version = std::to_string(CUDNN_VERSION);
    const size_t at2 = old.find(version);
    if (check(at2 != std::string::npos, "the plan names its version")) { old.replace(at2, version.size(), "80000"); is(load(old), CUDNN_STATUS_SERIALIZATION_VERSION_MISMATCH, "a plan of another version"); }
    // damaged anywhere it is refused or still a plan, and never crashes
    for (size_t i = 0; i < plan.size(); i += 7) { std::string s = plan; s[i] = s[i] == '1' ? '9' : '1'; load(s); }

    // the cache knows the graphs it was used for, by their topology
    const Desc kernels = g.make(CUDNN_BACKEND_KERNEL_CACHE_DESCRIPTOR, {chars(CUDNN_ATTR_KERNEL_CACHE_JSON_REPRESENTATION, cache)});
    ok(g.status, "a kernel cache from JSON");
    const Layer same1 = layer(g, 6), different = layer(g, 3, CUDNN_POINTWISE_TANH_FWD);
    const Desc g1 = g.graph(same1.ops), g2 = g.graph(different.ops);
    int64_t n = -1;
    for (const Desc graph : {g1, g2}) {
        const Desc engine = g.make(CUDNN_BACKEND_ENGINE_DESCRIPTOR, {desc(CUDNN_ATTR_ENGINE_OPERATION_GRAPH, {graph}), i64(CUDNN_ATTR_ENGINE_GLOBAL_INDEX, {0})});
        Desc config = g.make(CUDNN_BACKEND_ENGINECFG_DESCRIPTOR, {desc(CUDNN_ATTR_ENGINECFG_ENGINE, {engine})});
        ok(cudnnBackendGetAttribute(kernels, CUDNN_ATTR_KERNEL_CACHE_IS_ENGINECFG_KERNEL_CACHED, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &n, &config), "is it cached");
        check((n > 0) == (graph == g1), graph == g1 ? "a graph of other sizes is cached" : "a graph of other operations is not");
    }
    Desc q = g2, r = g.graph(layer(g, 2).ops);
    ok(cudnnBackendGetAttribute(g1, CUDNN_ATTR_OPERATIONGRAPH_IS_SAME_TOPOLOGY, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &n, &q), "topology");
    check(n == 0, "another topology");
    ok(cudnnBackendGetAttribute(g1, CUDNN_ATTR_OPERATIONGRAPH_IS_SAME_TOPOLOGY, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &n, &r), "topology");
    check(n > 0, "the same topology");

    // a device from JSON, and a plan made for it without a handle
    const Desc dev = g.make(CUDNN_BACKEND_DEVICEPROP_DESCRIPTOR, {chars(CUDNN_ATTR_DEVICEPROP_JSON_REPRESENTATION, device)});
    ok(g.status, "a device from JSON");
    int32_t number = -1;
    ok(cudnnBackendGetAttribute(dev, CUDNN_ATTR_DEVICEPROP_DEVICE_ID, CUDNN_TYPE_INT32, 1, nullptr, &number), "device id");
    check(number == 0, "device id");
    const Desc heur = g.make(CUDNN_BACKEND_ENGINEHEUR_DESCRIPTOR, {desc(CUDNN_ATTR_ENGINEHEUR_OPERATION_GRAPH, {g1}), value(CUDNN_ATTR_ENGINEHEUR_MODE, CUDNN_TYPE_HEUR_MODE, CUDNN_HEUR_MODE_FALLBACK),
                                                                   desc(CUDNN_ATTR_ENGINEHEUR_DEVICEPROP, {dev})});
    ok(g.status, "heuristics for a device");
    Desc config = g.make(CUDNN_BACKEND_ENGINECFG_DESCRIPTOR);
    ok(cudnnBackendGetAttribute(heur, CUDNN_ATTR_ENGINEHEUR_RESULTS, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &n, &config), "their result");
    const Desc away = g.make(CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR, {desc(CUDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG, {config}), desc(CUDNN_ATTR_EXECUTION_PLAN_DEVICEPROP, {dev})});
    ok(g.status, "a plan without a handle");
    ok(cudnnBackendExecute(h, away, g.pack(g.all())), "a plan without a handle");
    same(same1.y->read(), layerWants(same1.x->read(), same1.w->read(), same1.b->read()), 1e-6, "a plan without a handle");
}

// One plan for other sizes than it was made with; the virtual tensors follow.
void otherShapes(cudnnHandle_t h) {
    Graph g(h);
    const Layer l = layer(g), big = layer(g, 7);
    const Desc graph = g.make(CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR, {desc(CUDNN_ATTR_OPERATIONGRAPH_OPS, l.ops), g.handleAttr(CUDNN_ATTR_OPERATIONGRAPH_HANDLE),
                                                                        flag(CUDNN_ATTR_OPERATIONGRAPH_IS_DYNAMIC_SHAPE_ENABLED, true)});
    const Desc plan = g.plan(graph);
    auto run = [&](Dims xs, Dims ys) {
        Dims st = {5, 1}, xst = {4, 1};
        const Desc pack = g.make(CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR, {i64(CUDNN_ATTR_VARIANT_PACK_UNIQUE_IDS, {l.x->uid, l.w->uid, l.b->uid, l.y->uid}),
            Attr(CUDNN_ATTR_VARIANT_PACK_DATA_POINTERS, CUDNN_TYPE_VOID_PTR, std::vector<void*>{big.x->data(), big.w->data(), big.b->data(), big.y->data()}),
            i64(CUDNN_ATTR_VARIANT_PACK_OVERRIDE_UNIQUE_IDS, {l.x->uid, l.y->uid}), Attr(CUDNN_ATTR_VARIANT_PACK_OVERRIDE_SHAPES, CUDNN_TYPE_VOID_PTR, std::vector<void*>{xs.data(), ys.data()}),
            Attr(CUDNN_ATTR_VARIANT_PACK_OVERRIDE_STRIDES, CUDNN_TYPE_VOID_PTR, std::vector<void*>{xst.data(), st.data()})});
        ok(g.status, "a pack with shapes");
        return cudnnBackendExecute(h, plan, pack);
    };
    ok(run({7, 4}, {7, 5}), "other shapes");
    same(big.y->read(), layerWants(big.x->read(), big.w->read(), big.b->read()), 1e-6, "other shapes");
    check(run({7, 4}, {6, 5}) != CUDNN_STATUS_SUCCESS, "shapes that do not go together");
}

// Plans as nodes of CUDA graphs. A by-value scalar is read when the node is made, tensors when it runs.
void cudaGraphs(cudnnHandle_t h) {
    using vgre::VGREResult;
    auto& rt = vgre::core::RuntimeEngine::instance();
    rt.initialize();
    auto good = [](VGREResult r, const char* what) { return check(r == VGREResult::SUCCESS, what); };
    struct Scaled { Tensor *x, *k, *y; Desc plan, pack; };   // y = k x
    Graph g(h);
    auto scaled = [&](cudnnPointwiseMode_t m, int64_t n = 4) {
        Scaled s;
        s.x = &g.tensor({n}).random(); s.y = &g.tensor({n});
        s.k = &g.tensor({1}, CUDNN_DATA_FLOAT, {}, false, {flag(CUDNN_ATTR_TENSOR_IS_BY_VALUE, true)}).fill({3});
        s.plan = g.plan(g.graph({binary(g, m, *s.x, *s.k, *s.y)}));
        s.pack = g.pack({s.x, s.k, s.y});
        return s;
    };
    auto times = [](Values v, double k) { for (double& e : v) e *= k; return v; };
    auto cg = [](vgre::GraphId id) { return reinterpret_cast<struct CUgraph_st*>(static_cast<uintptr_t>(id)); };
    vgre::StreamId stream = 0;
    good(rt.getDevice().createStream(stream), "stream");
    auto launch = [&](vgre::GraphExecId e) { good(rt.graphLaunch(e, stream), "launch"); good(rt.streamSynchronize(stream), "synchronize"); };

    // captured: two plans, the second reading what the first writes
    const Scaled a = scaled(CUDNN_POINTWISE_MUL);
    Scaled b = scaled(CUDNN_POINTWISE_ADD);
    const Desc chained = g.make(CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR, {i64(CUDNN_ATTR_VARIANT_PACK_UNIQUE_IDS, {b.x->uid, b.k->uid, b.y->uid}),
        Attr(CUDNN_ATTR_VARIANT_PACK_DATA_POINTERS, CUDNN_TYPE_VOID_PTR, std::vector<void*>{a.y->data(), b.k->data(), b.y->data()})});
    ok(cudnnSetStream(h, reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream))), "set stream");
    good(rt.streamBeginCapture(stream), "begin capture");
    ok(cudnnBackendExecute(h, a.plan, a.pack), "captured execution"); ok(cudnnBackendExecute(h, b.plan, chained), "captured execution");
    vgre::GraphId captured = 0;
    good(rt.streamEndCapture(stream, captured), "end capture");
    ok(cudnnSetStream(h, nullptr), "default stream");
    same(a.y->read(), {0, 0, 0, 0}, 0, "a captured plan has not run");
    a.k->fill({100});   // too late: the value was taken
    vgre::GraphExecId exec = 0;
    good(rt.graphInstantiate(captured, exec), "instantiate");
    for (int i = 0; i < 2; ++i) {
        a.x->random();
        launch(exec);
        same(a.y->read(), times(a.x->read(), 3), 1e-6, "a captured plan");
        Values want = times(a.x->read(), 3);
        for (double& e : want) e += 3;
        same(b.y->read(), want, 1e-6, "a captured plan after another");
    }

    // added to a graph, its clone, and new tensors for one of them
    a.k->fill({3});
    vgre::GraphId graph = 0, clone = 0;
    good(rt.graphCreate(graph), "graph");
    ok(cudnnBackendPopulateCudaGraph(h, a.plan, a.pack, cg(graph)), "populate");
    good(rt.graphClone(graph, clone), "clone");
    vgre::GraphExecId e1 = 0, e2 = 0;
    const Scaled c = scaled(CUDNN_POINTWISE_MUL);
    c.k->fill({-2});
    ok(cudnnBackendUpdateCudaGraph(h, c.plan, c.pack, cg(clone)), "update");
    good(rt.graphInstantiate(graph, e1), "instantiate"); good(rt.graphInstantiate(clone, e2), "instantiate the clone");
    good(rt.graphDestroy(graph), "destroy the graph"); good(rt.graphDestroy(clone), "destroy the clone");
    a.y->fill({0}); c.y->fill({0});
    launch(e2);
    same(a.y->read(), {0, 0, 0, 0}, 0, "an updated clone leaves the old tensors alone");
    same(c.y->read(), times(c.x->read(), -2), 1e-6, "an updated clone");
    launch(e1);
    same(a.y->read(), times(a.x->read(), 3), 1e-6, "the graph the clone was made from");

    // only a node of the same topology, and only one, can be updated
    vgre::GraphId other = 0;
    good(rt.graphCreate(other), "graph");
    const Scaled d = scaled(CUDNN_POINTWISE_SUB);
    is(cudnnBackendUpdateCudaGraph(h, a.plan, a.pack, cg(other)), CUDNN_STATUS_BAD_PARAM_CUDA_GRAPH_MISMATCH, "updating an empty graph");
    ok(cudnnBackendPopulateCudaGraph(h, d.plan, d.pack, cg(other)), "populate");
    is(cudnnBackendUpdateCudaGraph(h, a.plan, a.pack, cg(other)), CUDNN_STATUS_BAD_PARAM_CUDA_GRAPH_MISMATCH, "updating with another topology");
    ok(cudnnBackendUpdateCudaGraph(h, d.plan, d.pack, cg(other)), "updating with the same");
    ok(cudnnBackendPopulateCudaGraph(h, d.plan, d.pack, cg(other)), "populate again");
    is(cudnnBackendUpdateCudaGraph(h, d.plan, d.pack, cg(other)), CUDNN_STATUS_BAD_PARAM_CUDA_GRAPH_MISMATCH, "updating one of two");
    is(cudnnBackendPopulateCudaGraph(h, d.plan, g.pack({d.x}), cg(other)), CUDNN_STATUS_BAD_PARAM_NULL_POINTER, "populating without all the memory");
    for (vgre::GraphExecId e : {exec, e1, e2}) good(rt.graphExecDestroy(e), "destroy");
    good(rt.graphDestroy(other), "destroy"); good(rt.graphDestroy(captured), "destroy");
    good(rt.getDevice().destroyStream(stream), "destroy stream");
}

}  // namespace

int main() {
    cudnnHandle_t h;
    if (cudnnCreate(&h) != CUDNN_STATUS_SUCCESS) { std::cerr << "FAIL: cudnnCreate\n"; return 1; }
    several(h);
    forms(h);
    graphRules(h);
    descriptorRules(h);
    engines(h);
    json(h);
    otherShapes(h);
    cudaGraphs(h);
    cudnnDestroy(h);
    return report("cuDNN operation graphs");
}
