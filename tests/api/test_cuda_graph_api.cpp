// Graphs, stream capture, conditional nodes, graph memory, user objects and external semaphores
// through the runtime and the driver API, as a program compiled against CUDA 13's headers sees
// them: the structs below are declared as cuda.h and driver_types.h lay them out.
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <memory>
#include <string>
#include <thread>
#include <vector>
#if defined(__linux__)
#include <sys/eventfd.h>
#include <unistd.h>
#endif

using Graph = struct CUgraph_st *;
using Exec = struct CUgraphExec_st *;
using Node = struct CUgraphNode_st *;
using Stream = struct CUstream_st *;
using Event = struct CUevent_st *;
using Object = struct CUuserObject_st *;
using Function = struct CUfunc_st *;
using Module = struct CUmod_st *;
using Context = struct CUctx_st *;
using ull = unsigned long long;

struct Dim { unsigned x, y, z; };
struct EdgeData { unsigned char from, to, reserved[5], type; };
struct KernelParams { const void *func; Dim grid, block; unsigned shared; void **params; void **extra; };
struct MemsetParams { void *dst; size_t pitch; unsigned value, elementSize; size_t width, height; };
struct HostParams { void (*fn)(void *); void *data; };
struct Pitched { void *ptr; size_t pitch, xsize, ysize; };
struct Copy3D { void *srcArray; size_t srcPos[3]; Pitched src; void *dstArray; size_t dstPos[3]; Pitched dst; size_t extent[3]; int kind; };
struct PoolProps { int allocType, handleTypes; int locationType, locationId; void *security; size_t maxSize; unsigned short usage; unsigned char reserved[54]; };
struct AllocParams { PoolProps pool; const void *access; size_t accessCount, bytes; void *ptr; };
struct SemaphoreParams { ull value; ull sync; ull key; unsigned r0[12]; unsigned flags; unsigned r1[16]; };
struct SemaphoreNodeParams { void **semaphores; const SemaphoreParams *params; unsigned count; };
struct ConditionalParams { ull handle; int type; unsigned size; Graph *graphs; };
struct ChildParams { Graph graph; int ownership; };
struct DriverConditionalParams { ConditionalParams p; Context ctx; };
struct NodeParams {
    int type;
    int r0[3];
    union U {
        long long r1[29];
        KernelParams kernel;
        MemsetParams memset;
        HostParams host;
        ChildParams graph;
        AllocParams alloc;
        void *free;
        Event event;
        SemaphoreNodeParams semaphores;
        DriverConditionalParams conditional;
    } u;
    long long r2;
};
struct UpdateInfo { int result; Node node, from; };
struct InstantiateParams { ull flags; Stream upload; Node error; int result; };
struct DriverKernelParams { Function func; unsigned gx, gy, gz, bx, by, bz, shared; void **params; void **extra; };
struct DriverKernelParams2 { DriverKernelParams v1; void *kernel; Context ctx; };
struct DriverMemset { void *dst; size_t pitch; unsigned value, elementSize; size_t width, height; };
struct DriverCopy {
    size_t srcX, srcY, srcZ, srcLOD; int srcType; const void *srcHost; void *srcDevice; void *srcArray; void *r0; size_t srcPitch, srcHeight;
    size_t dstX, dstY, dstZ, dstLOD; int dstType; void *dstHost; void *dstDevice; void *dstArray; void *r1; size_t dstPitch, dstHeight;
    size_t width, height, depth;
};
struct MemOp { int op; void *address; ull value; unsigned flags; void *alias; ull pad; };
struct BatchParams { Context ctx; unsigned count; MemOp *ops; unsigned flags; };
static_assert(sizeof(NodeParams) == 256 && sizeof(SemaphoreParams) == 144 && sizeof(DriverCopy) == 200 && sizeof(MemOp) == 48 &&
              sizeof(AllocParams) == 120 && sizeof(Copy3D) == 160, "the headers' sizes");

extern "C" {
void **__cudaRegisterFatBinary(void *); void __cudaUnregisterFatBinary(void **);
void __cudaRegisterFunction(void **, const char *, char *, const char *, int, void *, void *, void *, void *, int *);
int cudaMalloc(void **, size_t); int cudaFree(void *); int cudaMemcpy(void *, const void *, size_t, int); int cudaMemset(void *, int, size_t);
int cudaMemcpyAsync(void *, const void *, size_t, int, Stream); int cudaMemsetAsync(void *, int, size_t, Stream);
int cudaLaunchKernel(const void *, Dim, Dim, void **, size_t, Stream); int cudaLaunchHostFunc(Stream, void (*)(void *), void *);
int cudaStreamCreate(Stream *); int cudaStreamDestroy(Stream); int cudaStreamSynchronize(Stream); int cudaStreamQuery(Stream);
int cudaStreamWaitEvent(Stream, Event, unsigned); int cudaDeviceSynchronize(); int cudaGetLastError();
int cudaEventCreate(Event *); int cudaEventDestroy(Event); int cudaEventRecord(Event, Stream); int cudaEventQuery(Event);
int cudaEventRecordWithFlags(Event, Stream, unsigned); int cudaEventSynchronize(Event);
int cudaMallocAsync(void **, size_t, Stream); int cudaFreeAsync(void *, Stream);
int cudaGraphCreate(Graph *, unsigned); int cudaGraphDestroy(Graph); int cudaGraphClone(Graph *, Graph);
int cudaGraphInstantiate(Exec *, Graph, ull); int cudaGraphInstantiateWithFlags(Exec *, Graph, ull); int cudaGraphInstantiateWithParams(Exec *, Graph, InstantiateParams *);
int cudaGraphLaunch(Exec, Stream); int cudaGraphUpload(Exec, Stream); int cudaGraphExecDestroy(Exec); int cudaGraphExecGetFlags(Exec, ull *);
int cudaGraphExecUpdate(Exec, Graph, UpdateInfo *);
int cudaGraphAddNode(Node *, Graph, const Node *, const EdgeData *, size_t, NodeParams *);
int cudaGraphNodeSetParams(Node, NodeParams *); int cudaGraphExecNodeSetParams(Exec, Node, NodeParams *);
int cudaGraphAddKernelNode(Node *, Graph, const Node *, size_t, const KernelParams *); int cudaGraphKernelNodeGetParams(Node, KernelParams *);
int cudaGraphKernelNodeSetParams(Node, const KernelParams *); int cudaGraphExecKernelNodeSetParams(Exec, Node, const KernelParams *);
int cudaGraphKernelNodeSetAttribute(Node, int, const void *); int cudaGraphKernelNodeGetAttribute(Node, int, void *); int cudaGraphKernelNodeCopyAttributes(Node, Node);
int cudaGraphAddMemcpyNode(Node *, Graph, const Node *, size_t, const Copy3D *); int cudaGraphMemcpyNodeGetParams(Node, Copy3D *);
int cudaGraphAddMemcpyNode1D(Node *, Graph, const Node *, size_t, void *, const void *, size_t, int);
int cudaGraphExecMemcpyNodeSetParams1D(Exec, Node, void *, const void *, size_t, int);
int cudaGraphAddMemsetNode(Node *, Graph, const Node *, size_t, const MemsetParams *); int cudaGraphMemsetNodeGetParams(Node, MemsetParams *);
int cudaGraphExecMemsetNodeSetParams(Exec, Node, const MemsetParams *);
int cudaGraphAddHostNode(Node *, Graph, const Node *, size_t, const HostParams *); int cudaGraphHostNodeGetParams(Node, HostParams *);
int cudaGraphAddChildGraphNode(Node *, Graph, const Node *, size_t, Graph); int cudaGraphChildGraphNodeGetGraph(Node, Graph *);
int cudaGraphAddEmptyNode(Node *, Graph, const Node *, size_t); int cudaGraphAddEventRecordNode(Node *, Graph, const Node *, size_t, Event);
int cudaGraphAddEventWaitNode(Node *, Graph, const Node *, size_t, Event); int cudaGraphEventRecordNodeGetEvent(Node, Event *);
int cudaGraphExecEventRecordNodeSetEvent(Exec, Node, Event);
int cudaGraphAddMemAllocNode(Node *, Graph, const Node *, size_t, AllocParams *); int cudaGraphMemAllocNodeGetParams(Node, AllocParams *);
int cudaGraphAddMemFreeNode(Node *, Graph, const Node *, size_t, void *); int cudaGraphMemFreeNodeGetParams(Node, void *);
int cudaDeviceGetGraphMemAttribute(int, int, void *); int cudaDeviceSetGraphMemAttribute(int, int, void *); int cudaDeviceGraphMemTrim(int);
int cudaGraphConditionalHandleCreate(ull *, Graph, unsigned, unsigned);
int cudaGraphDestroyNode(Node); int cudaGraphNodeGetType(Node, int *); int cudaGraphNodeFindInClone(Node *, Node, Graph);
int cudaGraphGetNodes(Graph, Node *, size_t *); int cudaGraphGetRootNodes(Graph, Node *, size_t *);
int cudaGraphGetEdges(Graph, Node *, Node *, EdgeData *, size_t *); int cudaGraphNodeGetDependencies(Node, Node *, EdgeData *, size_t *);
int cudaGraphNodeGetDependentNodes(Node, Node *, EdgeData *, size_t *);
int cudaGraphAddDependencies(Graph, const Node *, const Node *, const EdgeData *, size_t); int cudaGraphRemoveDependencies(Graph, const Node *, const Node *, const EdgeData *, size_t);
int cudaGraphNodeSetEnabled(Exec, Node, unsigned); int cudaGraphNodeGetEnabled(Exec, Node, unsigned *);
int cudaGraphDebugDotPrint(Graph, const char *, unsigned);
int cudaUserObjectCreate(Object *, void *, void (*)(void *), unsigned, unsigned); int cudaUserObjectRetain(Object, unsigned); int cudaUserObjectRelease(Object, unsigned);
int cudaGraphRetainUserObject(Graph, Object, unsigned, unsigned); int cudaGraphReleaseUserObject(Graph, Object, unsigned);
int cudaStreamBeginCapture(Stream, int); int cudaStreamBeginCaptureToGraph(Stream, Graph, const Node *, const EdgeData *, size_t, int); int cudaStreamEndCapture(Stream, Graph *);
int cudaStreamIsCapturing(Stream, int *); int cudaStreamGetCaptureInfo(Stream, int *, ull *, Graph *, const Node **, const EdgeData **, size_t *);
int cudaStreamUpdateCaptureDependencies(Stream, Node *, const EdgeData *, size_t, unsigned); int cudaThreadExchangeStreamCaptureMode(int *);
int cudaImportExternalSemaphore(void **, const void *); int cudaDestroyExternalSemaphore(void *);
int cudaSignalExternalSemaphoresAsync(void *const *, const SemaphoreParams *, unsigned, Stream); int cudaWaitExternalSemaphoresAsync(void *const *, const SemaphoreParams *, unsigned, Stream);
int cudaGraphAddExternalSemaphoresSignalNode(Node *, Graph, const Node *, size_t, const SemaphoreNodeParams *);
int cudaGraphExternalSemaphoresSignalNodeGetParams(Node, SemaphoreNodeParams *);

int cuCtxGetCurrent(Context *); int cuModuleLoadData(Module *, const void *); int cuModuleGetFunction(Function *, Module, const char *); int cuModuleUnload(Module);
int cuGraphCreate(Graph *, unsigned); int cuGraphDestroy(Graph); int cuGraphInstantiateWithFlags(Exec *, Graph, ull); int cuGraphLaunch(Exec, Stream); int cuGraphExecDestroy(Exec);
int cuGraphAddKernelNode(Node *, Graph, const Node *, size_t, const DriverKernelParams *); int cuGraphAddKernelNode_v2(Node *, Graph, const Node *, size_t, const DriverKernelParams2 *);
int cuGraphKernelNodeGetParams_v2(Node, DriverKernelParams2 *); int cuGraphExecKernelNodeSetParams_v2(Exec, Node, const DriverKernelParams2 *);
int cuGraphAddMemcpyNode(Node *, Graph, const Node *, size_t, const DriverCopy *, Context); int cuGraphMemcpyNodeGetParams(Node, DriverCopy *);
int cuGraphAddMemsetNode(Node *, Graph, const Node *, size_t, const DriverMemset *, Context); int cuGraphMemsetNodeGetParams(Node, DriverMemset *);
int cuGraphAddBatchMemOpNode(Node *, Graph, const Node *, size_t, const BatchParams *); int cuGraphBatchMemOpNodeGetParams(Node, BatchParams *);
int cuGraphExecBatchMemOpNodeSetParams(Exec, Node, const BatchParams *); int cuGraphNodeGetType(Node, int *);
int cuGraphExecUpdate_v2(Exec, Graph, UpdateInfo *); int cuGraphExecUpdate(Exec, Graph, Node *, int *);
int cuGraphConditionalHandleCreate(ull *, Graph, Context, unsigned, unsigned); int cuGraphAddNode_v2(Node *, Graph, const Node *, const EdgeData *, size_t, NodeParams *);
int cuStreamBeginCapture_v2(Stream, int); int cuStreamEndCapture(Stream, Graph *); int cuLaunchKernel(Function, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, Stream, void **, void **);
int cuStreamWriteValue32_v2(Stream, void *, unsigned, unsigned); int cuStreamWaitValue32_v2(Stream, void *, unsigned, unsigned); int cuStreamSynchronize(Stream);
int cuStreamSetAttribute(Stream, int, const void *); int cuStreamGetAttribute(Stream, int, void *); int cuStreamCopyAttributes(Stream, Stream);
}

static int failures = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d: %s\n", __func__, __LINE__, #c); ++failures; } } while (0)
#define IS(call, want) do { const int got_ = (call); if (got_ != (want)) { std::printf("FAIL %s:%d: %s is %d, not %d\n", __func__, __LINE__, #call, got_, (int)(want)); ++failures; } } while (0)
#define OK(call) IS(call, 0)
enum { InvalidValue = 1, InvalidContext = 201, InvalidHandle = 400, LossyQuery = 402, NotReady = 600, NotSupported = 801,
       CaptureUnsupported = 900, CaptureInvalidated = 901, CaptureUnmatched = 903, CaptureUnjoined = 904, CaptureImplicit = 906,
       CapturedEvent = 907, CaptureWrongThread = 908, UpdateFailure = 910 };
enum { H2D = 1, D2H = 2, D2D = 3 };
enum { Kernel, Memcpy, Memset, Host, Child, Empty, WaitEvent, RecordEvent, SignalSemaphore, WaitSemaphore, MemAlloc, MemFree, BatchOp, Conditional };

// add(p, v): p[thread] += v.   less(p, handle): sets the condition to --*p.
static const char kPtx[] = R"(.version 7.0
.target sm_70
.address_size 64
.extern .func cudaGraphSetConditional(.param .b64 h, .param .b32 v);
.visible .entry add(.param .u64 p, .param .u32 v)
{
  .reg .b32 %r<8>;
  .reg .b64 %d<4>;
  ld.param.u64 %d1, [p];
  ld.param.u32 %r1, [v];
  mov.u32 %r2, %tid.x;
  mov.u32 %r3, %ctaid.x;
  mov.u32 %r4, %ntid.x;
  mad.lo.s32 %r5, %r3, %r4, %r2;
  mul.wide.u32 %d2, %r5, 4;
  add.s64 %d3, %d1, %d2;
  atom.global.add.u32 %r6, [%d3], %r1;
  ret;
}
.visible .entry less(.param .u64 p, .param .u64 h)
{
  .reg .b32 %r<4>;
  .reg .b64 %d<4>;
  ld.param.u64 %d1, [p];
  ld.param.u64 %d2, [h];
  ld.global.u32 %r1, [%d1];
  sub.s32 %r2, %r1, 1;
  st.global.u32 [%d1], %r2;
  {
    .param .b64 param0;
    st.param.b64 [param0+0], %d2;
    .param .b32 param1;
    st.param.b32 [param1+0], %r2;
    call.uni cudaGraphSetConditional, (param0, param1);
  }
  ret;
}
)";
// The same as `less` in CUDA C++, for the compilers' front-ends.
static const char kSource[] = R"(
__global__ void down(unsigned int* p, cudaGraphConditionalHandle h) {
    if (threadIdx.x == 0) { p[0] = p[0] - 1; cudaGraphSetConditional(h, p[0]); }
}
)";
static char add, less;   // the kernels' host functions: only their addresses matter
constexpr int N = 256;

static void **registerKernels() {
    // a fat binary of one entry, uncompressed PTX, in the wrapper nvcc makes
    static struct {
        unsigned magic = 0xba55ed50; unsigned short version = 1, header = 16; ull size = 64 + sizeof kPtx;
        unsigned short kind = 1, entryVersion = 0x101; unsigned entryHeader = 64; ull payload = sizeof kPtx;
        unsigned compressed = 0, options = 0; unsigned short major = 7, minor = 0; unsigned arch = 70, name = 0, nameSize = 0;
        ull flags = 0, reserved = 0, uncompressed = 0;
        char text[sizeof kPtx];
    } fat;
    std::memcpy(fat.text, kPtx, sizeof kPtx);
    static struct { int magic, version; const void *data; void *more; } wrapper{0x466243b1, 1, &fat, nullptr};
    void **handle = __cudaRegisterFatBinary(&wrapper);
    CHECK(handle != nullptr);
    __cudaRegisterFunction(handle, &add, const_cast<char *>("add"), "add", -1, nullptr, nullptr, nullptr, nullptr, nullptr);
    __cudaRegisterFunction(handle, &less, const_cast<char *>("less"), "less", -1, nullptr, nullptr, nullptr, nullptr, nullptr);
    return handle;
}

struct Buffer {   // N ints of device memory
    void *p = nullptr;
    explicit Buffer(int v = 0) { OK(cudaMalloc(&p, N * 4)); fill(v); }
    ~Buffer() { OK(cudaFree(p)); }
    Buffer(const Buffer &) = delete;
    void fill(int v) { const std::vector<int> h(N, v); OK(cudaMemcpy(p, h.data(), N * 4, H2D)); }
    std::vector<int> read() const { std::vector<int> h(N); OK(cudaMemcpy(h.data(), p, N * 4, D2H)); return h; }
    bool all(int v) const { return read() == std::vector<int>(N, v); }
};
struct AddArgs {   // of `add`; what the arrays point to may go once a node is made
    void *p; unsigned v; void *a[2];
    AddArgs(void *p_, int v_) : p(p_), v((unsigned)v_), a{&p, &v} {}
    KernelParams params() { return {&add, {4, 1, 1}, {N / 4, 1, 1}, 0, a, nullptr}; }
};
static Node addNode(Graph g, void *p, int v, std::vector<Node> deps = {}) {
    Node n = nullptr;
    AddArgs args(p, v);
    const KernelParams k = args.params();
    OK(cudaGraphAddKernelNode(&n, g, deps.data(), deps.size(), &k));
    return n;
}
static void launch(Stream s, void *p, int v) { AddArgs a(p, v); OK(cudaLaunchKernel(&add, {4, 1, 1}, {N / 4, 1, 1}, a.a, 0, s)); }
static void run(Exec e, Stream s) { OK(cudaGraphLaunch(e, s)); OK(cudaStreamSynchronize(s)); }
static size_t nodes(Graph g) { size_t n = 0; OK(cudaGraphGetNodes(g, nullptr, &n)); return n; }

static void topology(Stream s) {
    Buffer a(1), b;
    std::vector<int> out(N);
    static std::atomic<int> calls{0};
    calls = 0;
    HostParams host{[](void *v) { calls += *static_cast<int *>(v); }, nullptr}, hostGot{};
    int three = 3;
    host.data = &three;
    Graph g = nullptr, clone = nullptr, child = nullptr;
    IS(cudaGraphCreate(&g, 1), InvalidValue);
    IS(cudaGetLastError(), InvalidValue);
    OK(cudaGraphCreate(&g, 0));
    MemsetParams set{b.p, 0, 7, 4, N, 1}, setGot{};
    Node n[6] = {}, none = nullptr;
    OK(cudaGraphAddMemsetNode(&n[0], g, nullptr, 0, &set));
    n[1] = addNode(g, b.p, 5, {n[0]});
    OK(cudaGraphAddMemcpyNode1D(&n[2], g, &n[1], 1, out.data(), b.p, N * 4, D2H));
    OK(cudaGraphAddHostNode(&n[3], g, &n[1], 1, &host));
    OK(cudaGraphAddEmptyNode(&n[4], g, &n[2], 2));
    set.elementSize = 3;
    IS(cudaGraphAddMemsetNode(&none, g, nullptr, 0, &set), InvalidValue);
    const Node twice[2] = {n[0], n[0]};
    IS(cudaGraphAddEmptyNode(&none, g, twice, 2), InvalidValue);
    CHECK(nodes(g) == 5);

    int type = -1;
    const int types[5] = {Memset, Kernel, Memcpy, Host, Empty};
    for (int i = 0; i < 5; ++i) { OK(cudaGraphNodeGetType(n[i], &type)); CHECK(type == types[i]); }
    OK(cudaGraphMemsetNodeGetParams(n[0], &setGot));
    CHECK(setGot.dst == b.p && setGot.value == 7 && setGot.elementSize == 4 && setGot.width == N && setGot.height == 1);
    OK(cudaGraphHostNodeGetParams(n[3], &hostGot));
    CHECK(hostGot.fn == host.fn && hostGot.data == &three);
    KernelParams k{};
    OK(cudaGraphKernelNodeGetParams(n[1], &k));
    CHECK(k.func == &add && k.grid.x == 4 && k.block.x == N / 4 && *static_cast<void **>(k.params[0]) == b.p && *static_cast<int *>(k.params[1]) == 5);
    IS(cudaGraphMemsetNodeGetParams(n[1], &setGot), InvalidValue);
    Copy3D c{};
    OK(cudaGraphMemcpyNodeGetParams(n[2], &c));
    CHECK(c.src.ptr == b.p && c.dst.ptr == out.data() && c.extent[0] == N * 4 && c.kind == D2H);

    Node from[8], to[8];
    size_t count = 8;
    OK(cudaGraphGetEdges(g, from, to, nullptr, &count));
    CHECK(count == 5);
    count = 8;
    OK(cudaGraphGetRootNodes(g, from, &count));
    CHECK(count == 1 && from[0] == n[0]);
    count = 8;
    OK(cudaGraphNodeGetDependencies(n[4], from, nullptr, &count));
    CHECK(count == 2 && ((from[0] == n[2] && from[1] == n[3]) || (from[0] == n[3] && from[1] == n[2])));
    count = 4;
    from[2] = from[3] = n[0];
    OK(cudaGraphNodeGetDependentNodes(n[1], from, nullptr, &count));
    CHECK(count == 2 && !from[2] && !from[3]);   // the rest of the array is cleared
    IS(cudaGraphAddDependencies(g, &n[4], &n[0], nullptr, 1), InvalidValue);   // a cycle
    IS(cudaGraphAddDependencies(g, &n[0], &n[1], nullptr, 1), InvalidValue);   // there already
    OK(cudaGraphRemoveDependencies(g, &n[3], &n[4], nullptr, 1));
    IS(cudaGraphRemoveDependencies(g, &n[3], &n[4], nullptr, 1), InvalidValue);
    OK(cudaGraphAddDependencies(g, &n[3], &n[4], nullptr, 1));

    Exec e = nullptr;
    OK(cudaGraphInstantiate(&e, g, 0));
    run(e, s); run(e, s);
    CHECK(b.all(12) && out == std::vector<int>(N, 12) && calls == 6);
    OK(cudaGraphExecDestroy(e));

    // a clone is its own; an original's node is found in it
    OK(cudaGraphClone(&clone, g));
    OK(cudaGraphNodeFindInClone(&n[5], n[1], clone));
    CHECK(n[5] && n[5] != n[1]);
    AddArgs args(a.p, 10);
    k = args.params();
    OK(cudaGraphKernelNodeSetParams(n[5], &k));
    IS(cudaGraphNodeFindInClone(&none, n[5], g), InvalidValue);
    OK(cudaGraphInstantiate(&e, clone, 0));
    run(e, s);
    CHECK(a.all(11) && b.all(7));
    OK(cudaGraphExecDestroy(e));
    OK(cudaGraphDestroy(clone));

    // a child graph is a copy; destroying a node takes its edges along
    OK(cudaGraphCreate(&child, 0));
    addNode(child, a.p, 1);
    OK(cudaGraphAddChildGraphNode(&n[5], g, &n[4], 1, child));
    addNode(child, a.p, 100);
    Graph inside = nullptr;
    OK(cudaGraphChildGraphNodeGetGraph(n[5], &inside));
    CHECK(inside && inside != child && nodes(inside) == 1);
    OK(cudaGraphDestroyNode(n[1]));
    count = 8;
    OK(cudaGraphNodeGetDependencies(n[2], from, nullptr, &count));
    CHECK(count == 0 && nodes(g) == 5);
    IS(cudaGraphNodeGetType(n[1], &type), InvalidValue);
    OK(cudaGraphInstantiate(&e, g, 0));
    run(e, s);
    CHECK(a.all(12) && b.all(7));
    OK(cudaGraphExecDestroy(e));

    // cudaGraphAddNode moves a child graph in on request
    NodeParams p{};
    p.type = Child;
    p.u.graph = {child, 1};
    OK(cudaGraphAddNode(&none, g, nullptr, nullptr, 0, &p));
    IS(cudaGraphDestroy(child), InvalidValue);   // the node's now
    OK(cudaGraphInstantiate(&e, g, 0));
    run(e, s);
    CHECK(a.all(12 + 1 + 101));

    const std::string dot = "vgre_graph_api_test.dot";
    OK(cudaGraphDebugDotPrint(g, dot.c_str(), 1));
    std::string text((std::istreambuf_iterator<char>(*std::make_unique<std::ifstream>(dot))), {});
    CHECK(text.find("digraph") != std::string::npos && text.find("->") != std::string::npos);
    std::remove(dot.c_str());
    OK(cudaGraphExecDestroy(e));
    OK(cudaGraphDestroy(g));
}

static void copies(Stream s) {   // a pitched copy, and what cannot be changed later
    Buffer a, b;
    std::vector<int> h(N);
    for (int i = 0; i < N; ++i) h[(size_t)i] = i;
    OK(cudaMemcpy(a.p, h.data(), N * 4, H2D));
    Copy3D c{}, got{};
    c.src = {a.p, 64, 16, 16};
    c.dst = {b.p, 32, 16, 8};
    c.srcPos[1] = 2;
    c.extent[0] = 16; c.extent[1] = 4; c.extent[2] = 1;
    c.kind = D2D;
    Graph g = nullptr;
    Exec e = nullptr;
    Node n = nullptr;
    OK(cudaGraphCreate(&g, 0));
    OK(cudaGraphAddMemcpyNode(&n, g, nullptr, 0, &c));
    OK(cudaGraphMemcpyNodeGetParams(n, &got));
    CHECK(!std::memcmp(&c, &got, sizeof c));
    OK(cudaGraphInstantiate(&e, g, 0));
    run(e, s);
    const auto v = b.read();
    bool right = true;
    for (size_t y = 0; y < 8; ++y) for (size_t x = 0; x < 8; ++x) right &= v[y * 8 + x] == (y < 4 && x < 4 ? h[(y + 2) * 16 + x] : 0);
    CHECK(right);
    IS(cudaGraphExecMemcpyNodeSetParams1D(e, n, b.p, a.p, 16, D2D), InvalidValue);   // was 2-D
    OK(cudaGraphExecDestroy(e));
    OK(cudaGraphDestroy(g));
}

static void updates(Stream s) {
    Buffer a, b, c;
    Graph g = nullptr, h = nullptr;
    Exec e = nullptr;
    OK(cudaGraphCreate(&g, 0));
    MemsetParams set{a.p, 0, 1, 4, N, 1};
    Node n0 = nullptr, n2 = nullptr;
    OK(cudaGraphAddMemsetNode(&n0, g, nullptr, 0, &set));
    const Node n1 = addNode(g, a.p, 1, {n0});
    OK(cudaGraphAddMemcpyNode1D(&n2, g, &n1, 1, b.p, a.p, N * 4, D2D));
    OK(cudaGraphInstantiate(&e, g, 0));

    set.value = 40;
    OK(cudaGraphExecMemsetNodeSetParams(e, n0, &set));
    AddArgs args(a.p, 2);
    KernelParams k = args.params();
    OK(cudaGraphExecKernelNodeSetParams(e, n1, &k));
    OK(cudaGraphExecMemcpyNodeSetParams1D(e, n2, c.p, a.p, N * 4, D2D));
    run(e, s);
    CHECK(b.all(0) && c.all(42));
    k.func = &s;   // no kernel
    IS(cudaGraphExecKernelNodeSetParams(e, n1, &k), 98);

    unsigned enabled = 9;
    OK(cudaGraphNodeSetEnabled(e, n1, 0));
    OK(cudaGraphNodeGetEnabled(e, n1, &enabled));
    CHECK(enabled == 0);
    run(e, s);
    CHECK(c.all(40));
    OK(cudaGraphNodeSetEnabled(e, n1, 1));
    MemsetParams got{};
    OK(cudaGraphMemsetNodeGetParams(n0, &got));
    CHECK(got.value == 1);   // the graph itself has not changed

    // the whole graph at once: the same topology, or nothing
    UpdateInfo info{};
    OK(cudaGraphExecUpdate(e, g, &info));
    CHECK(info.result == 0);
    c.fill(0);
    run(e, s);
    CHECK(b.all(2) && c.all(0));
    OK(cudaGraphClone(&h, g));
    Node extra = nullptr;
    OK(cudaGraphAddEmptyNode(&extra, h, nullptr, 0));
    IS(cudaGraphExecUpdate(e, h, &info), UpdateFailure);
    CHECK(info.result == 2);
    OK(cudaGraphDestroy(h));
    OK(cudaGraphCreate(&h, 0));
    Node m0 = nullptr, m1 = nullptr, m2 = nullptr;
    OK(cudaGraphAddMemsetNode(&m0, h, nullptr, 0, &set));
    OK(cudaGraphAddMemsetNode(&m1, h, &m0, 1, &set));
    OK(cudaGraphAddMemcpyNode1D(&m2, h, &m1, 1, b.p, a.p, N * 4, D2D));
    IS(cudaGraphExecUpdate(e, h, &info), UpdateFailure);
    CHECK(info.result == 3 && info.node == m1 && !info.from);
    run(e, s);
    CHECK(b.all(2));   // as before the failed updates
    OK(cudaGraphDestroy(h));

    // attributes: cooperative (2) and priority (8)
    char v[64] = {}, w[64] = {};
    int seven = -3;
    std::memcpy(v, &seven, 4);
    OK(cudaGraphKernelNodeSetAttribute(n1, 8, v));
    OK(cudaGraphKernelNodeGetAttribute(n1, 8, w));
    CHECK(!std::memcmp(v, w, 64));
    const Node other = addNode(g, a.p, 1, {n2});
    OK(cudaGraphKernelNodeCopyAttributes(other, n1));
    std::memset(w, 0, 64);
    OK(cudaGraphKernelNodeGetAttribute(other, 8, w));
    CHECK(!std::memcmp(v, w, 64));
    IS(cudaGraphKernelNodeSetAttribute(n1, 77, v), InvalidValue);

    ull flags = 9;
    OK(cudaGraphExecDestroy(e));
    IS(cudaGraphInstantiateWithFlags(&e, g, 2), InvalidValue);   // uploading takes a stream
    InstantiateParams ip{2 | 8, s, nullptr, -1};
    OK(cudaGraphInstantiateWithParams(&e, g, &ip));
    CHECK(ip.result == 0 && !ip.error);
    OK(cudaGraphExecGetFlags(e, &flags));
    CHECK(flags == 8);   // uploading was once
    OK(cudaGraphUpload(e, s));
    run(e, s);
    CHECK(b.all(2) && a.all(3));
    OK(cudaGraphExecDestroy(e));
    OK(cudaGraphDestroy(g));
}

static void capture(Stream s) {
    Buffer a, b;
    Stream t = nullptr;
    Event e = nullptr, late = nullptr;
    Graph g = nullptr, now = nullptr;
    Exec x = nullptr;
    OK(cudaStreamCreate(&t));
    OK(cudaEventCreate(&e));
    OK(cudaEventCreate(&late));
    int status = -1;
    IS(cudaStreamBeginCapture(nullptr, 0), InvalidValue);   // the legacy stream
    OK(cudaStreamBeginCapture(s, 0));
    IS(cudaStreamBeginCapture(s, 0), InvalidValue);          // captures already
    OK(cudaMemsetAsync(a.p, 0, N * 4, s));
    launch(s, a.p, 1);
    OK(cudaEventRecord(e, s));
    launch(t, b.p, 100);                       // not captured: t is not part of it yet
    OK(cudaStreamWaitEvent(t, e, 0));          // now it is
    launch(t, a.p, 10);
    launch(s, b.p, 1);
    OK(cudaEventRecord(late, t));
    OK(cudaStreamWaitEvent(s, late, 0));
    OK(cudaMemcpyAsync(b.p, a.p, N * 2, D2D, s));
    IS(cudaStreamSynchronize(s), CaptureUnsupported);
    OK(cudaStreamIsCapturing(s, &status));
    CHECK(status == 2);                        // which breaks the capture
    IS(cudaStreamEndCapture(s, &g), CaptureInvalidated);
    OK(cudaStreamSynchronize(t));

    b.fill(0);
    OK(cudaStreamBeginCapture(s, 0));
    ull id = 0;
    const Node *deps = nullptr;
    size_t count = 9;
    OK(cudaStreamGetCaptureInfo(s, &status, &id, &now, &deps, nullptr, &count));
    CHECK(status == 1 && id && now && count == 0);
    OK(cudaMemsetAsync(a.p, 0, N * 4, s));
    launch(s, a.p, 1);
    OK(cudaEventRecord(e, s));
    OK(cudaStreamEndCapture(s, &g));
    CHECK(g == now && nodes(g) == 2 && a.all(0));   // nothing ran; events are edges, not nodes
    OK(cudaStreamIsCapturing(s, &status));
    CHECK(status == 0);
    OK(cudaGraphDestroy(g));

    OK(cudaStreamBeginCapture(s, 0));
    OK(cudaEventRecord(e, s));
    IS(cudaEventQuery(e), CapturedEvent);
    IS(cudaStreamEndCapture(s, &g), CaptureInvalidated);

    // two streams, joined at the end by an event
    OK(cudaStreamBeginCapture(s, 0));
    OK(cudaMemsetAsync(a.p, 0, N * 4, s));
    OK(cudaEventRecord(e, s));
    OK(cudaStreamWaitEvent(t, e, 0));
    launch(t, a.p, 10);
    launch(s, b.p, 1);
    IS(cudaStreamEndCapture(t, &g), CaptureUnmatched);   // s began it
    OK(cudaStreamIsCapturing(s, &status));
    if (status != 1) { (void)cudaStreamEndCapture(s, &g); std::printf("FAIL: an end on the wrong stream broke the capture\n"); ++failures; return; }
    OK(cudaEventRecord(late, t));
    OK(cudaStreamWaitEvent(s, late, 0));
    static std::atomic<int> ran{0};
    ran = 0;
    OK(cudaLaunchHostFunc(s, [](void *) { ++ran; }, nullptr));
    OK(cudaStreamEndCapture(s, &g));
    CHECK(nodes(g) == 4 && ran == 0);
    size_t edges = 0;
    OK(cudaGraphGetEdges(g, nullptr, nullptr, nullptr, &edges));
    CHECK(edges == 4);
    OK(cudaGraphInstantiate(&x, g, 0));
    run(x, s); run(x, s);
    CHECK(a.all(10) && b.all(2) && ran == 2);
    OK(cudaGraphExecDestroy(x));
    OK(cudaGraphDestroy(g));

    OK(cudaStreamBeginCapture(s, 0));          // t is left out at the end
    launch(s, a.p, 1);
    OK(cudaEventRecord(e, s));
    OK(cudaStreamWaitEvent(t, e, 0));
    launch(t, a.p, 1);
    IS(cudaStreamEndCapture(s, &g), CaptureUnjoined);
    OK(cudaStreamIsCapturing(t, &status));
    CHECK(status == 0);

    // another thread cannot end a capture, unless it is a relaxed one
    int other = 0;
    OK(cudaStreamBeginCapture(s, 1));
    launch(s, a.p, 1);
    std::thread([&] { other = cudaStreamEndCapture(s, &g); }).join();
    CHECK(other == CaptureWrongThread);
    OK(cudaStreamEndCapture(s, &g));
    OK(cudaGraphDestroy(g));
    OK(cudaStreamBeginCapture(s, 2));
    launch(s, a.p, 1);
    std::thread([&] { other = cudaStreamEndCapture(s, &g); }).join();
    CHECK(other == 0);
    OK(cudaGraphDestroy(g));
    int mode = 2;
    OK(cudaThreadExchangeStreamCaptureMode(&mode));
    CHECK(mode == 0);
    OK(cudaThreadExchangeStreamCaptureMode(&mode));
    CHECK(mode == 2);

    // into a graph that exists, after a node of it; and other dependencies half way
    a.fill(0);
    OK(cudaGraphCreate(&g, 0));
    MemsetParams set{a.p, 0, 5, 4, N, 1};
    Node first = nullptr;
    OK(cudaGraphAddMemsetNode(&first, g, nullptr, 0, &set));
    OK(cudaStreamBeginCaptureToGraph(s, g, &first, nullptr, 1, 0));
    launch(s, a.p, 1);
    OK(cudaStreamUpdateCaptureDependencies(s, &first, nullptr, 1, 1));
    launch(s, b.p, 1);
    OK(cudaStreamGetCaptureInfo(s, &status, nullptr, nullptr, &deps, nullptr, &count));
    CHECK(count == 1);
    const Node last = deps[0];
    OK(cudaStreamEndCapture(s, &now));
    CHECK(now == g && nodes(g) == 3);
    Node before = nullptr;
    size_t one = 1;
    OK(cudaGraphNodeGetDependencies(last, &before, nullptr, &one));
    CHECK(one == 1 && before == first);
    OK(cudaGraphInstantiate(&x, g, 0));
    run(x, s);
    CHECK(a.all(6));
    OK(cudaGraphExecDestroy(x));

    // a launch of a graph is no node: programs add a child graph's
    OK(cudaGraphInstantiate(&x, g, 0));
    Graph outer = nullptr;
    OK(cudaStreamBeginCapture(s, 0));
    IS(cudaGraphLaunch(x, s), CaptureUnsupported);
    IS(cudaStreamEndCapture(s, &outer), CaptureInvalidated);
    CHECK(a.all(6));
    OK(cudaGraphExecDestroy(x));
    OK(cudaGraphDestroy(g));
    OK(cudaEventDestroy(e));
    OK(cudaEventDestroy(late));
    OK(cudaStreamDestroy(t));
}

static void events(Stream s) {
    Event a = nullptr, b = nullptr, got = nullptr;
    OK(cudaEventCreate(&a));
    OK(cudaEventCreate(&b));
    Buffer m;
    Graph g = nullptr;
    Exec x = nullptr;
    Node w = nullptr, r = nullptr;
    OK(cudaGraphCreate(&g, 0));
    OK(cudaGraphAddEventWaitNode(&w, g, nullptr, 0, a));
    const Node k = addNode(g, m.p, 1, {w});
    OK(cudaGraphAddEventRecordNode(&r, g, &k, 1, a));
    OK(cudaGraphEventRecordNodeGetEvent(r, &got));
    CHECK(got == a);
    OK(cudaGraphInstantiate(&x, g, 0));
    OK(cudaGraphExecEventRecordNodeSetEvent(x, r, b));
    // the wait is for whatever was recorded when the graph runs
    Stream slow = nullptr;
    static std::atomic<bool> go{false};
    go = false;
    OK(cudaStreamCreate(&slow));
    OK(cudaLaunchHostFunc(slow, [](void *) { while (!go) std::this_thread::sleep_for(std::chrono::milliseconds(1)); }, nullptr));
    OK(cudaEventRecord(a, slow));
    OK(cudaGraphLaunch(x, s));
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    IS(cudaStreamQuery(s), NotReady);
    go = true;
    OK(cudaStreamSynchronize(s));
    CHECK(m.all(1));
    OK(cudaEventQuery(b));
    OK(cudaGraphExecDestroy(x));
    OK(cudaGraphDestroy(g));

    // cudaEventRecordExternal: nodes of a capture, and nothing else
    IS(cudaEventRecordWithFlags(a, s, 1), InvalidValue);
    OK(cudaStreamBeginCapture(s, 0));
    OK(cudaEventRecordWithFlags(a, s, 1));
    OK(cudaStreamWaitEvent(s, b, 1));
    OK(cudaStreamEndCapture(s, &g));
    CHECK(nodes(g) == 2);
    OK(cudaGraphDestroy(g));
    OK(cudaStreamDestroy(slow));
    OK(cudaEventDestroy(a));
    OK(cudaEventDestroy(b));
}

static void memory(Stream s) {
    ull used = 0, high = 0, zero = 0;
    OK(cudaDeviceGetGraphMemAttribute(0, 0, &used));
    CHECK(used == 0);
    Buffer out;
    Graph g = nullptr, h = nullptr;
    Exec x = nullptr, y = nullptr;
    AllocParams p{};
    p.pool.allocType = 1;
    p.pool.locationType = 1;
    p.bytes = N * 4;
    Node n0 = nullptr, n1 = nullptr, n2 = nullptr, n3 = nullptr;
    OK(cudaGraphCreate(&g, 0));
    OK(cudaGraphAddMemAllocNode(&n0, g, nullptr, 0, &p));
    CHECK(p.ptr);
    AllocParams got{};
    OK(cudaGraphMemAllocNodeGetParams(n0, &got));
    CHECK(got.ptr == p.ptr && got.bytes == p.bytes);
    MemsetParams set{p.ptr, 0, 3, 4, N, 1};
    OK(cudaGraphAddMemsetNode(&n1, g, &n0, 1, &set));
    OK(cudaGraphAddMemcpyNode1D(&n2, g, &n1, 1, out.p, p.ptr, N * 4, D2D));
    IS(cudaGraphAddMemFreeNode(&n3, g, &n2, 1, out.p), InvalidValue);   // not a graph's
    OK(cudaGraphAddMemFreeNode(&n3, g, &n2, 1, p.ptr));
    IS(cudaGraphAddMemFreeNode(&n3, g, &n2, 1, p.ptr), InvalidValue);   // freed already
    void *freed = nullptr;
    OK(cudaGraphMemFreeNodeGetParams(n3, &freed));
    CHECK(freed == p.ptr);
    IS(cudaGraphClone(&h, g), NotSupported);
    IS(cudaGraphDestroyNode(n3), NotSupported);
    OK(cudaGraphInstantiate(&x, g, 0));
    IS(cudaGraphInstantiate(&y, g, 0), InvalidValue);                   // one executable graph at a time
    run(x, s); run(x, s);
    CHECK(out.all(3));
    OK(cudaDeviceGetGraphMemAttribute(0, 0, &used));
    OK(cudaDeviceGetGraphMemAttribute(0, 1, &high));
    CHECK(used == 0 && high >= N * 4);
    OK(cudaDeviceGetGraphMemAttribute(0, 2, &used));
    CHECK(used >= N * 4);                                              // kept for the next launch
    OK(cudaDeviceGraphMemTrim(0));
    OK(cudaDeviceGetGraphMemAttribute(0, 2, &used));
    CHECK(used == 0);
    OK(cudaDeviceSetGraphMemAttribute(0, 1, &zero));
    OK(cudaDeviceGetGraphMemAttribute(0, 1, &high));
    CHECK(high == 0);
    IS(cudaDeviceSetGraphMemAttribute(0, 0, &zero), InvalidValue);
    run(x, s);
    CHECK(out.all(3));
    OK(cudaGraphExecDestroy(x));
    OK(cudaGraphDestroy(g));

    // allocated by a graph and freed by the program, from a capture
    void *m = nullptr;
    OK(cudaStreamBeginCapture(s, 0));
    OK(cudaMallocAsync(&m, N * 4, s));
    CHECK(m);
    OK(cudaMemsetAsync(m, 0, N * 4, s));
    launch(s, m, 8);
    OK(cudaStreamEndCapture(s, &g));
    OK(cudaGraphInstantiate(&x, g, 0));
    run(x, s);
    std::vector<int> v(N);
    OK(cudaMemcpy(v.data(), m, N * 4, D2H));
    CHECK(v == std::vector<int>(N, 8));
    IS(cudaGraphLaunch(x, s), InvalidValue);                            // it holds what the last launch allocated
    OK(cudaFreeAsync(m, s));
    run(x, s);
    OK(cudaFree(m));
    OK(cudaGraphExecDestroy(x));
    OK(cudaGraphInstantiateWithFlags(&x, g, 1));                        // cudaGraphInstantiateFlagAutoFreeOnLaunch
    run(x, s); run(x, s);
    OK(cudaFree(m));
    OK(cudaGraphExecDestroy(x));
    OK(cudaGraphDestroy(g));
}

static void conditions(Stream s) {
    Buffer a, b;
    Graph g = nullptr;
    Exec x = nullptr;
    ull handle = 0;
    // a loop: `less` counts *a down and sets the condition to what is left
    OK(cudaGraphCreate(&g, 0));
    OK(cudaGraphConditionalHandleCreate(&handle, g, 1, 1));   // 1 at every launch
    CHECK(handle);
    NodeParams p{};
    p.type = Conditional;
    p.u.conditional.p = {handle, 1, 1, nullptr};
    Node n = nullptr;
    OK(cudaGraphAddNode(&n, g, nullptr, nullptr, 0, &p));
    Graph *bodies = p.u.conditional.p.graphs;
    CHECK(bodies && bodies[0]);
    if (!bodies || !bodies[0]) return;
    addNode(bodies[0], b.p, 1);
    void *counter = a.p, *args[2] = {&counter, &handle};
    const KernelParams k{&less, {1, 1, 1}, {1, 1, 1}, 0, args, nullptr};
    Node tail = nullptr;
    OK(cudaGraphAddKernelNode(&tail, bodies[0], nullptr, 0, &k));
    p.u.conditional.p = {handle, 1, 1, nullptr};
    Node again = nullptr;
    IS(cudaGraphAddNode(&again, g, nullptr, nullptr, 0, &p), InvalidValue);   // one node for a handle
    OK(cudaGraphInstantiate(&x, g, 0));
    a.fill(5);
    run(x, s);
    CHECK(b.all(5) && a.read()[0] == 0);
    a.fill(2);
    run(x, s);
    CHECK(b.all(7));
    OK(cudaGraphExecDestroy(x));
    OK(cudaGraphDestroy(g));

    // if-else and switch: `less` in front decides
    for (const int type : {0, 2}) {
        a.fill(0); b.fill(0);
        OK(cudaGraphCreate(&g, 0));
        OK(cudaGraphConditionalHandleCreate(&handle, g, 0, 0));
        Node first = nullptr;
        OK(cudaGraphAddKernelNode(&first, g, nullptr, 0, &k));
        const unsigned size = type == 0 ? 2 : 3;
        p.u.conditional.p = {handle, type, size, nullptr};
        OK(cudaGraphAddNode(&n, g, &first, nullptr, 1, &p));
        bodies = p.u.conditional.p.graphs;
        for (unsigned i = 0; i < size; ++i) addNode(bodies[i], b.p, i == 0 ? 1 : i == 1 ? 10 : 100);
        OK(cudaGraphInstantiate(&x, g, 0));
        for (const int v : {1, 2, 3, 4}) {   // conditions 0, 1, 2, 3
            a.fill(v); b.fill(0);
            run(x, s);
            const int c = v - 1, want = type == 0 ? (c ? 1 : 10) : c == 0 ? 1 : c == 1 ? 10 : c == 2 ? 100 : 0;
            CHECK(b.all(want));
        }
        OK(cudaGraphExecDestroy(x));
        OK(cudaGraphDestroy(g));
    }
    // a kernel compiled from source, by whatever backend this build and VGRE_EXEC_BACKEND choose
    Module module = nullptr;
    Function down = nullptr;
    OK(cuModuleLoadData(&module, kSource));
    OK(cuModuleGetFunction(&down, module, "down"));
    OK(cudaGraphCreate(&g, 0));
    OK(cudaGraphConditionalHandleCreate(&handle, g, 1, 1));
    p.u.conditional.p = {handle, 1, 1, nullptr};
    OK(cudaGraphAddNode(&n, g, nullptr, nullptr, 0, &p));
    addNode(p.u.conditional.p.graphs[0], b.p, 1);
    const DriverKernelParams d{down, 1, 1, 1, 4, 1, 1, 0, args, nullptr};
    OK(cuGraphAddKernelNode(&tail, p.u.conditional.p.graphs[0], nullptr, 0, &d));
    OK(cudaGraphInstantiate(&x, g, 0));
    a.fill(6); b.fill(0);
    run(x, s);
    CHECK(b.all(6) && a.read()[0] == 0);
    OK(cudaGraphExecDestroy(x));
    OK(cudaGraphDestroy(g));
    OK(cuModuleUnload(module));

    // a handle no node uses
    OK(cudaGraphCreate(&g, 0));
    OK(cudaGraphConditionalHandleCreate(&handle, g, 0, 0));
    InstantiateParams ip{0, nullptr, nullptr, -1};
    CHECK(cudaGraphInstantiateWithParams(&x, g, &ip) != 0 && ip.result == 5);
    OK(cudaGraphDestroy(g));
}

static void userObjects(Stream s) {
    static std::atomic<int> gone{0};
    gone = 0;
    const auto destroy = [](void *v) { gone += *static_cast<int *>(v); };
    int one = 1;
    Object o = nullptr;
    IS(cudaUserObjectCreate(&o, &one, destroy, 1, 0), InvalidValue);
    OK(cudaUserObjectCreate(&o, &one, destroy, 1, 1));
    OK(cudaUserObjectRetain(o, 2));
    OK(cudaUserObjectRelease(o, 2));
    CHECK(gone == 0);
    Buffer a;
    Graph g = nullptr, clone = nullptr;
    Exec x = nullptr;
    OK(cudaGraphCreate(&g, 0));
    addNode(g, a.p, 1);
    OK(cudaGraphRetainUserObject(g, o, 1, 1));   // the reference moves to the graph
    OK(cudaGraphInstantiate(&x, g, 0));
    OK(cudaGraphClone(&clone, g));
    OK(cudaGraphDestroy(g));
    OK(cudaGraphDestroy(clone));
    CHECK(gone == 0);                            // the executable graph holds it
    run(x, s);
    OK(cudaGraphExecDestroy(x));
    for (int i = 0; i < 2000 && gone == 0; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    CHECK(gone == 1);
}

static void semaphores(Stream s) {
#if defined(__linux__)
    const int fd = eventfd(0, 0), mine = dup(fd);
    struct { int type; int pad; union { int fd; void *w[2]; } handle; unsigned flags, reserved[16]; } desc{};
    static_assert(sizeof desc == 96, "driver_types.h's struct");
    desc.type = 1;
    desc.handle.fd = fd;
    void *sem = nullptr;
    OK(cudaImportExternalSemaphore(&sem, &desc));   // the descriptor is the library's now
    if (!sem) return;
    Graph g = nullptr;
    Exec x = nullptr;
    const SemaphoreParams sp{};
    const SemaphoreNodeParams np{&sem, &sp, 1};
    SemaphoreNodeParams got{};
    Node n = nullptr;
    OK(cudaGraphCreate(&g, 0));
    OK(cudaGraphAddExternalSemaphoresSignalNode(&n, g, nullptr, 0, &np));
    OK(cudaGraphExternalSemaphoresSignalNodeGetParams(n, &got));
    CHECK(got.count == 1 && got.semaphores[0] == sem);
    OK(cudaGraphInstantiate(&x, g, 0));
    run(x, s);
    uint64_t v = 0;
    CHECK(read(mine, &v, sizeof v) == sizeof v && v == 1);
    // a wait lasts until another party signals
    OK(cudaWaitExternalSemaphoresAsync(&sem, &sp, 1, s));
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    IS(cudaStreamQuery(s), NotReady);
    v = 1;
    CHECK(write(mine, &v, sizeof v) == sizeof v);
    OK(cudaStreamSynchronize(s));
    OK(cudaStreamBeginCapture(s, 0));
    OK(cudaSignalExternalSemaphoresAsync(&sem, &sp, 1, s));
    Graph c = nullptr;
    OK(cudaStreamEndCapture(s, &c));
    CHECK(nodes(c) == 1);
    OK(cudaGraphDestroy(c));
    OK(cudaGraphExecDestroy(x));
    OK(cudaGraphDestroy(g));
    OK(cudaDestroyExternalSemaphore(sem));
    close(mine);
#else
    (void)s;
#endif
}

static void driver(Stream s) {
    Context ctx = nullptr;
    Module module = nullptr;
    Function f = nullptr;
    OK(cuCtxGetCurrent(&ctx));
    OK(cuModuleLoadData(&module, kPtx));
    OK(cuModuleGetFunction(&f, module, "add"));
    Buffer a, b, flag;
    Graph g = nullptr;
    Exec x = nullptr;
    Node n0 = nullptr, n1 = nullptr, n2 = nullptr, n3 = nullptr, n4 = nullptr;
    OK(cuGraphCreate(&g, 0));
    const DriverMemset set{a.p, 0, 4, 4, N, 1};
    OK(cuGraphAddMemsetNode(&n0, g, nullptr, 0, &set, ctx));
    AddArgs args(a.p, 1);
    DriverKernelParams2 k{{f, 4, 1, 1, N / 4, 1, 1, 0, args.a, nullptr}, nullptr, ctx}, got{};
    OK(cuGraphAddKernelNode_v2(&n1, g, &n0, 1, &k));
    // the arguments as one block, as cuLaunchKernel's `extra` takes them
    struct { void *p; unsigned v; } block{a.p, 2};
    size_t bytes = 12;
    void *extra[] = {(void *)1, &block, (void *)2, &bytes, nullptr};
    const DriverKernelParams k1{f, 4, 1, 1, N / 4, 1, 1, 0, nullptr, extra};
    bytes = 11;   // less than the parameters take
    IS(cuGraphAddKernelNode(&n2, g, &n1, 1, &k1), InvalidValue);
    bytes = 12;
    OK(cuGraphAddKernelNode(&n2, g, &n1, 1, &k1));
    OK(cuGraphKernelNodeGetParams_v2(n1, &got));
    CHECK(got.v1.func == f && got.v1.gx == 4 && got.v1.bx == N / 4 && *static_cast<unsigned *>(got.v1.params[1]) == 1);
    DriverCopy c{}, cg{};
    c.srcType = 2; c.srcDevice = a.p; c.srcPitch = 64; c.srcHeight = 16; c.srcX = 4;
    c.dstType = 2; c.dstDevice = b.p; c.dstPitch = 32; c.dstHeight = 8; c.dstY = 1;
    c.width = 16; c.height = 4; c.depth = 1;
    OK(cuGraphAddMemcpyNode(&n3, g, &n2, 1, &c, ctx));
    OK(cuGraphMemcpyNodeGetParams(n3, &cg));
    CHECK(cg.srcDevice == a.p && cg.srcX == 4 && cg.srcPitch == 64 && cg.dstDevice == b.p && cg.dstY == 1 && cg.dstPitch == 32 &&
          cg.width == 16 && cg.height == 4 && cg.depth == 1 && cg.srcType == 2 && cg.dstType == 2);
    MemOp ops[3] = {};
    ops[0] = {2, flag.p, 77, 0, nullptr, 0};
    ops[1] = {5, static_cast<int *>(flag.p) + 2, 1ull << 40, 0, nullptr, 0};
    ops[2] = {1, flag.p, 77, 1, nullptr, 0};   // equal by now
    BatchParams batch{ctx, 3, ops, 0}, bg{};
    OK(cuGraphAddBatchMemOpNode(&n4, g, &n3, 1, &batch));
    OK(cuGraphBatchMemOpNodeGetParams(n4, &bg));
    CHECK(bg.count == 3 && bg.ops != ops && bg.ops[1].value == 1ull << 40);
    int type = -1;
    OK(cuGraphNodeGetType(n4, &type));
    CHECK(type == BatchOp);
    IS(cuGraphAddMemsetNode(&n4, g, nullptr, 0, &set, reinterpret_cast<Context>(&bytes)), InvalidContext);
    OK(cuGraphInstantiateWithFlags(&x, g, 0));
    OK(cuGraphLaunch(x, s));
    OK(cuStreamSynchronize(s));
    CHECK(a.all(7));
    auto v = b.read();
    CHECK(v[0] == 0 && v[8] == 7 && v[11] == 7 && v[12] == 0 && v[32] == 7 && v[40] == 0);
    v = flag.read();
    CHECK(v[0] == 77 && v[2] == 0 && v[3] == 256);
    ops[0].value = 78; ops[2].value = 78;
    OK(cuGraphExecBatchMemOpNodeSetParams(x, n4, &batch));
    args.v = 20;
    OK(cuGraphExecKernelNodeSetParams_v2(x, n1, &k));
    OK(cuGraphLaunch(x, s));
    OK(cuStreamSynchronize(s));
    CHECK(a.all(26) && flag.read()[0] == 78);
    Node errorNode = nullptr;
    int result = -1;
    OK(cuGraphExecUpdate(x, g, &errorNode, &result));
    CHECK(result == 0 && !errorNode);
    OK(cuGraphExecDestroy(x));
    OK(cuGraphDestroy(g));

    // captured: a launch and both kinds of memory operations
    OK(cuStreamBeginCapture_v2(s, 0));
    args.v = 5;
    OK(cuLaunchKernel(f, 4, 1, 1, N / 4, 1, 1, 0, s, args.a, nullptr));
    OK(cuStreamWriteValue32_v2(s, flag.p, 5, 0));
    OK(cuStreamWaitValue32_v2(s, flag.p, 5, 1));
    OK(cuStreamEndCapture(s, &g));
    CHECK(nodes(g) == 3 && a.all(26) && flag.read()[0] == 78);
    ull handle = 0;
    OK(cuGraphConditionalHandleCreate(&handle, g, ctx, 1, 1));
    NodeParams p{};
    p.type = Conditional;
    p.u.conditional = {{handle, 0, 1, nullptr}, ctx};
    OK(cuGraphAddNode_v2(&n0, g, nullptr, nullptr, 0, &p));
    CHECK(p.u.conditional.p.graphs);
    if (p.u.conditional.p.graphs) addNode(p.u.conditional.p.graphs[0], b.p, 1000);
    b.fill(0);
    OK(cuGraphInstantiateWithFlags(&x, g, 0));
    OK(cuGraphLaunch(x, s));
    OK(cuStreamSynchronize(s));
    CHECK(a.all(31) && b.all(1000) && flag.read()[0] == 5);
    OK(cuGraphExecDestroy(x));
    OK(cuGraphDestroy(g));
    OK(cuModuleUnload(module));

    char v0[64] = {}, v1[64] = {};
    int policy = 4;
    std::memcpy(v0, &policy, 4);
    Stream t = nullptr;
    OK(cudaStreamCreate(&t));
    OK(cuStreamSetAttribute(s, 3, v0));
    OK(cuStreamCopyAttributes(t, s));
    OK(cuStreamGetAttribute(t, 3, v1));
    CHECK(!std::memcmp(v0, v1, 64));
    policy = 3;
    std::memcpy(v0, &policy, 4);
    IS(cuStreamSetAttribute(s, 3, v0), InvalidValue);
    OK(cudaStreamDestroy(t));
}

int main() {
    void **const kernels = registerKernels();
    Stream s = nullptr;
    OK(cudaStreamCreate(&s));
    const struct { const char *name; void (*test)(Stream); } tests[] = {
        {"topology", topology}, {"copies", copies}, {"updates", updates}, {"capture", capture}, {"events", events}, {"memory", memory},
        {"conditions", conditions}, {"user objects", userObjects}, {"semaphores", semaphores}, {"driver API", driver}};
    for (const auto &t : tests) {
        const int before = failures;
        t.test(s);
        std::printf("%s: %s\n", t.name, failures == before ? "ok" : "FAILED");
        std::fflush(stdout);
    }
    OK(cudaStreamDestroy(s));
    OK(cudaDeviceSynchronize());
    __cudaUnregisterFatBinary(kernels);
    std::printf(failures ? "FAILED: %d checks\n" : "PASS: CUDA graphs\n", failures);
    return failures != 0;
}
