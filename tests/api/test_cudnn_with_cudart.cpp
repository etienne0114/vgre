// A process with both libraries, as an application built against cuDNN and the CUDA runtime
// links them: cuDNN (libvgre) works on the runtime's (libvgre_cudart) memory, streams and
// graphs, and what both libraries contain is torn down once at exit.
#include "../common/cudnn_graph.h"

extern "C" {
typedef struct CUgraphExec_st* cudaGraphExec_t;
int cudaMalloc(void** p, size_t size);
int cudaFree(void* p);
int cudaMemcpy(void* dst, const void* src, size_t count, int kind);
int cudaMemset(void* p, int value, size_t count);
int cudaStreamCreate(cudaStream_t* s);
int cudaStreamDestroy(cudaStream_t s);
int cudaStreamSynchronize(cudaStream_t s);
int cudaStreamBeginCapture(cudaStream_t s, int mode);
int cudaStreamEndCapture(cudaStream_t s, struct CUgraph_st** graph);
int cudaGraphCreate(struct CUgraph_st** graph, unsigned flags);
int cudaGraphGetNodes(struct CUgraph_st* graph, void* nodes, size_t* count);
int cudaGraphInstantiateWithFlags(cudaGraphExec_t* exec, struct CUgraph_st* graph, unsigned flags);
int cudaGraphLaunch(cudaGraphExec_t exec, cudaStream_t s);
int cudaGraphExecDestroy(cudaGraphExec_t exec);
int cudaGraphDestroy(struct CUgraph_st* graph);
}

using dnntest::check;
using dnntest::ok;

namespace {
void set(cudnnBackendDescriptor_t d, cudnnBackendAttributeName_t a, cudnnBackendAttributeType_t t, int64_t n, const void* v) {
    ok(cudnnBackendSetAttribute(d, a, t, n, v), "attribute");
}
cudnnBackendDescriptor_t make(cudnnBackendDescriptorType_t t) {
    cudnnBackendDescriptor_t d = nullptr;
    ok(cudnnBackendCreateDescriptor(t, &d), "descriptor");
    return d;
}
void done(cudnnBackendDescriptor_t d) { ok(cudnnBackendFinalize(d), "finalize"); }
cudnnBackendDescriptor_t tensor(int64_t id) {
    const cudnnBackendDescriptor_t d = make(CUDNN_BACKEND_TENSOR_DESCRIPTOR);
    const cudnnDataType_t type = CUDNN_DATA_FLOAT;
    const int64_t dim = 4, stride = 1, alignment = 4;
    set(d, CUDNN_ATTR_TENSOR_DATA_TYPE, CUDNN_TYPE_DATA_TYPE, 1, &type);
    set(d, CUDNN_ATTR_TENSOR_DIMENSIONS, CUDNN_TYPE_INT64, 1, &dim);
    set(d, CUDNN_ATTR_TENSOR_STRIDES, CUDNN_TYPE_INT64, 1, &stride);
    set(d, CUDNN_ATTR_TENSOR_UNIQUE_ID, CUDNN_TYPE_INT64, 1, &id);
    set(d, CUDNN_ATTR_TENSOR_BYTE_ALIGNMENT, CUDNN_TYPE_INT64, 1, &alignment);
    done(d);
    return d;
}
}  // namespace

int main() {
    cudnnHandle_t h;
    ok(cudnnCreate(&h), "handle");
    cudaStream_t stream = nullptr, got = nullptr;
    check(cudaStreamCreate(&stream) == 0, "stream");
    ok(cudnnSetStream(h, stream), "stream");
    ok(cudnnGetStream(h, &got), "stream");
    check(got == stream, "the runtime's stream");

    float *x = nullptr, *y = nullptr, in[4] = {-1, 2, -3, 4}, out[4];
    check(cudaMalloc(reinterpret_cast<void**>(&x), 16) == 0 && cudaMalloc(reinterpret_cast<void**>(&y), 16) == 0, "memory");
    check(cudaMemcpy(x, in, 16, 1) == 0 && cudaMemset(y, 0, 16) == 0, "memory");

    // y = relu(x)
    const cudnnBackendDescriptor_t tx = tensor(1), ty = tensor(2), op = make(CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR),
                                   mode = make(CUDNN_BACKEND_POINTWISE_DESCRIPTOR), graph = make(CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR),
                                   engine = make(CUDNN_BACKEND_ENGINE_DESCRIPTOR), config = make(CUDNN_BACKEND_ENGINECFG_DESCRIPTOR),
                                   plan = make(CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR), pack = make(CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR);
    const cudnnPointwiseMode_t relu = CUDNN_POINTWISE_RELU_FWD;
    set(mode, CUDNN_ATTR_POINTWISE_MODE, CUDNN_TYPE_POINTWISE_MODE, 1, &relu);
    const cudnnDataType_t precision = CUDNN_DATA_FLOAT;
    set(mode, CUDNN_ATTR_POINTWISE_MATH_PREC, CUDNN_TYPE_DATA_TYPE, 1, &precision);
    done(mode);
    set(op, CUDNN_ATTR_OPERATION_POINTWISE_PW_DESCRIPTOR, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &mode);
    set(op, CUDNN_ATTR_OPERATION_POINTWISE_XDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &tx);
    set(op, CUDNN_ATTR_OPERATION_POINTWISE_YDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &ty);
    done(op);
    set(graph, CUDNN_ATTR_OPERATIONGRAPH_HANDLE, CUDNN_TYPE_HANDLE, 1, &h);
    set(graph, CUDNN_ATTR_OPERATIONGRAPH_OPS, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &op);
    done(graph);
    const int64_t index = 0, ids[2] = {1, 2};
    set(engine, CUDNN_ATTR_ENGINE_OPERATION_GRAPH, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &graph);
    set(engine, CUDNN_ATTR_ENGINE_GLOBAL_INDEX, CUDNN_TYPE_INT64, 1, &index);
    done(engine);
    set(config, CUDNN_ATTR_ENGINECFG_ENGINE, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &engine);
    done(config);
    set(plan, CUDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &config);   // needs no handle: the graph has it
    done(plan);
    void* const data[2] = {x, y};
    set(pack, CUDNN_ATTR_VARIANT_PACK_UNIQUE_IDS, CUDNN_TYPE_INT64, 2, ids);
    set(pack, CUDNN_ATTR_VARIANT_PACK_DATA_POINTERS, CUDNN_TYPE_VOID_PTR, 2, data);
    done(pack);

    const auto result = [&](bool written, const char* what) {
        check(cudaMemcpy(out, y, 16, 2) == 0, "memory");
        check(written ? out[0] == 0 && out[1] == 2 && out[2] == 0 && out[3] == 4 : !out[0] && !out[1] && !out[2] && !out[3], what);
        check(cudaMemset(y, 0, 16) == 0, "memory");
    };
    ok(cudnnBackendExecute(h, plan, pack), "execute");
    check(cudaStreamSynchronize(stream) == 0, "synchronize");
    result(true, "executed on the runtime's memory");

    for (bool capture : {true, false}) {   // captured on the runtime's stream, and added to its graph
        struct CUgraph_st* g = nullptr;
        if (capture) {
            check(cudaStreamBeginCapture(stream, 0) == 0, "capture");
            ok(cudnnBackendExecute(h, plan, pack), "captured");
            check(cudaStreamEndCapture(stream, &g) == 0, "capture");
        } else {
            check(cudaGraphCreate(&g, 0) == 0, "graph");
            ok(cudnnBackendPopulateCudaGraph(h, plan, pack, g), "populate");
        }
        result(false, "recorded, not run");
        size_t nodes = 0;
        check(cudaGraphGetNodes(g, nullptr, &nodes) == 0 && nodes == 1, "one node");
        cudaGraphExec_t exec = nullptr;
        check(cudaGraphInstantiateWithFlags(&exec, g, 0) == 0, "instantiate");
        check(cudaGraphLaunch(exec, stream) == 0 && cudaStreamSynchronize(stream) == 0, "launch");
        result(true, "run by the runtime's graph");
        check(cudaGraphExecDestroy(exec) == 0 && cudaGraphDestroy(g) == 0, "destroy");
    }
    for (cudnnBackendDescriptor_t d : {tx, ty, op, mode, graph, engine, config, plan, pack}) ok(cudnnBackendDestroyDescriptor(d), "destroy");
    check(cudaFree(x) == 0 && cudaFree(y) == 0 && cudaStreamDestroy(stream) == 0, "free");
    ok(cudnnDestroy(h), "destroy");
    return dnntest::report("cuDNN with the CUDA runtime");
}
