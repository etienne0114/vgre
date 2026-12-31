// The runtime API as a program compiled against NVIDIA's headers sees it: device properties at the
// offsets of CUDA 12's and CUDA 13's cudaDeviceProp, the last error, pitched and patterned fills,
// events, memory pools, contexts, and memory shared with a second process (this program again).
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>
#if !defined(_WIN32)
#include <execinfo.h>
#include <exception>
#include <fcntl.h>
#include <unistd.h>
#endif

extern "C" {
typedef int cudaError_t;
cudaError_t cudaGetDeviceCount(int *);
cudaError_t cudaGetDeviceProperties(void *, int);          // CUDA 13's struct
cudaError_t cudaGetDeviceProperties_v2(void *, int);       // CUDA 12's: its headers rename the call
cudaError_t cudaChooseDevice(int *, const void *);
cudaError_t cudaDeviceGetAttribute(int *, int, int);
cudaError_t cudaMalloc(void **, size_t);
cudaError_t cudaFree(void *);
cudaError_t cudaMemcpy(void *, const void *, size_t, int);
cudaError_t cudaDeviceSynchronize(void);
int cuDeviceGetUuid_v2(unsigned char *, int);
int cuDeviceGetAttribute(int *, int, int);

typedef struct CUctx_st *CUcontext;
typedef uintptr_t cudaStream_t;
typedef struct CUevent_st *cudaEvent_t;
typedef struct CUmemPoolHandle_st *cudaMemPool_t;
struct cudaPitchedPtr { void *ptr; size_t pitch, xsize, ysize; };
struct cudaExtent { size_t width, height, depth; };
struct cudaMemLocation { int type, id; };
struct cudaMemAccessDesc { cudaMemLocation location; int flags; };
struct cudaMemPoolProps {
    int allocType, handleTypes;
    cudaMemLocation location;
    void *win32SecurityAttributes;
    size_t maxSize;
    unsigned short usage;
    unsigned char reserved[54];
};
struct Handle64 { unsigned char bytes[64]; };                // cudaIpc*Handle_t, cudaMemPoolPtrExportData
cudaError_t cudaGetLastError(void);
cudaError_t cudaPeekAtLastError(void);
cudaError_t cudaSetDevice(int);
cudaError_t cudaDeviceReset(void);
cudaError_t cudaHostAlloc(void **, size_t, unsigned);
cudaError_t cudaFreeHost(void *);
cudaError_t cudaMemset(void *, int, size_t);
cudaError_t cudaMemset2D(void *, size_t, int, size_t, size_t);
cudaError_t cudaMemset3D(cudaPitchedPtr, int, cudaExtent);
cudaError_t cudaMemset2DAsync(void *, size_t, int, size_t, size_t, cudaStream_t);
int cuMemsetD16_v2(void *, unsigned short, size_t);
int cuMemsetD32_v2(void *, unsigned, size_t);
int cuMemsetD2D32_v2(void *, size_t, unsigned, size_t, size_t);
cudaError_t cudaStreamCreate(cudaStream_t *);
cudaError_t cudaStreamDestroy(cudaStream_t);
cudaError_t cudaStreamSynchronize(cudaStream_t);
cudaError_t cudaLaunchHostFunc(cudaStream_t, void (*)(void *), void *);
cudaError_t cudaEventCreateWithFlags(cudaEvent_t *, unsigned);
cudaError_t cudaEventRecord(cudaEvent_t, cudaStream_t);
cudaError_t cudaEventRecordWithFlags(cudaEvent_t, cudaStream_t, unsigned);
cudaError_t cudaEventQuery(cudaEvent_t);
cudaError_t cudaEventSynchronize(cudaEvent_t);
cudaError_t cudaEventElapsedTime(float *, cudaEvent_t, cudaEvent_t);
cudaError_t cudaEventDestroy(cudaEvent_t);
int cuEventRecordWithFlags(cudaEvent_t, cudaStream_t, unsigned);
int cuStreamWaitValue32_v2(cudaStream_t, void *, uint32_t, unsigned);
int cuStreamWriteValue64_v2(cudaStream_t, void *, uint64_t, unsigned);
int cuStreamBatchMemOp_v2(cudaStream_t, unsigned, void *, unsigned);
int cuPointerGetAttribute(void *, int, void *);
int cuPointerGetAttributes(unsigned, int *, void **, void *);
int cuMemGetAddressRange_v2(void **, size_t *, void *);
int cuGetProcAddress_v2(const char *, void **, int, unsigned long long, int *);
cudaError_t cudaGetDriverEntryPointByVersion(const char *, void **, unsigned, unsigned long long, int *);
int cuMemAlloc_v2(void **, size_t);
int cuCtxCreate_v2(CUcontext *, unsigned, int);
int cuCtxDestroy_v2(CUcontext);
int cuCtxGetCurrent(CUcontext *);
int cuCtxSetCurrent(CUcontext);
int cuCtxPushCurrent_v2(CUcontext);
int cuCtxPopCurrent_v2(CUcontext *);
int cuCtxGetDevice(int *);
int cuStreamGetCtx(cudaStream_t, CUcontext *);
int cuDevicePrimaryCtxRetain(CUcontext *, int);
int cuDevicePrimaryCtxRelease_v2(int);
int cuDevicePrimaryCtxGetState(int, unsigned *, int *);
cudaError_t cudaDeviceGetDefaultMemPool(cudaMemPool_t *, int);
cudaError_t cudaDeviceGetMemPool(cudaMemPool_t *, int);
cudaError_t cudaDeviceSetMemPool(int, cudaMemPool_t);
cudaError_t cudaMallocAsync(void **, size_t, cudaStream_t);
cudaError_t cudaMallocFromPoolAsync(void **, size_t, cudaMemPool_t, cudaStream_t);
cudaError_t cudaFreeAsync(void *, cudaStream_t);
cudaError_t cudaMemPoolCreate(cudaMemPool_t *, const cudaMemPoolProps *);
cudaError_t cudaMemPoolDestroy(cudaMemPool_t);
cudaError_t cudaMemPoolSetAttribute(cudaMemPool_t, int, void *);
cudaError_t cudaMemPoolGetAttribute(cudaMemPool_t, int, void *);
cudaError_t cudaMemPoolTrimTo(cudaMemPool_t, size_t);
cudaError_t cudaMemPoolSetAccess(cudaMemPool_t, const cudaMemAccessDesc *, size_t);
cudaError_t cudaMemPoolGetAccess(int *, cudaMemPool_t, cudaMemLocation *);
cudaError_t cudaMemPoolExportToShareableHandle(void *, cudaMemPool_t, int, unsigned);
cudaError_t cudaMemPoolImportFromShareableHandle(cudaMemPool_t *, void *, int, unsigned);
cudaError_t cudaMemPoolExportPointer(Handle64 *, void *);
cudaError_t cudaMemPoolImportPointer(void **, cudaMemPool_t, Handle64 *);
cudaError_t cudaIpcGetMemHandle(Handle64 *, void *);
cudaError_t cudaIpcOpenMemHandle(void **, Handle64, unsigned);
cudaError_t cudaIpcCloseMemHandle(void *);
cudaError_t cudaIpcGetEventHandle(Handle64 *, cudaEvent_t);
cudaError_t cudaIpcOpenEventHandle(cudaEvent_t *, Handle64);
}

enum { Success = 0, InvalidValue = 1, OutOfMemory = 2, InvalidContext = 201, InvalidHandle = 400, NotReady = 600, NotSupported = 801 };

static int failures = 0;
#define CHECK(cond) do { if (!(cond)) { ++failures; printf("FAIL %s:%d: %s\n", __func__, __LINE__, #cond); } } while (0)

template <class T> static T at(const std::vector<unsigned char> &p, size_t offset) {
    T v;
    memcpy(&v, p.data() + offset, sizeof v);
    return v;
}
static int attribute(int which) {
    int v = -12345;
    CHECK(cudaDeviceGetAttribute(&v, which, 0) == 0);
    return v;
}

// `size` bytes are the struct; what follows it must not be written
static std::vector<unsigned char> properties(cudaError_t (*get)(void *, int), size_t size) {
    std::vector<unsigned char> p(size + 64, 0xa5);
    CHECK(get(p.data(), 0) == 0);
    for (size_t i = size; i < p.size(); ++i) CHECK(p[i] == 0xa5);
    CHECK(get(p.data(), 1000) != 0 && get(nullptr, 0) != 0);
    return p;
}

static void deviceProperties() {
    const auto p12 = properties(cudaGetDeviceProperties_v2, 1032), p13 = properties(cudaGetDeviceProperties, 1008);
    unsigned char uuid[16];
    CHECK(cuDeviceGetUuid_v2(uuid, 0) == 0);
    for (const auto &p : {p12, p13}) {               // the same up to maxGridSize
        CHECK(memchr(p.data(), 0, 256) && p[0]);
        CHECK(!memcmp(p.data() + 256, uuid, 16));
        CHECK(at<size_t>(p, 288) >= (size_t(1) << 30));                // totalGlobalMem
        CHECK(at<size_t>(p, 296) == size_t(attribute(8)));             // sharedMemPerBlock
        CHECK(at<int>(p, 308) == 32 && at<size_t>(p, 312) == size_t(attribute(11)));   // warpSize, memPitch
        CHECK(at<int>(p, 320) == attribute(1) && at<int>(p, 332) == attribute(4) && at<int>(p, 336) == attribute(5));
    }
    CHECK(at<int>(p12, 348) == attribute(13) && at<size_t>(p12, 352) == 65536);        // clockRate, totalConstMem
    CHECK(at<int>(p12, 360) == attribute(75) && at<int>(p12, 364) == attribute(76));
    CHECK(at<int>(p12, 388) == attribute(16) && at<int>(p12, 776) == 0 && at<size_t>(p12, 720) == 0);
    CHECK(at<size_t>(p13, 352) == 65536 && at<int>(p13, 360) == attribute(75) && at<int>(p13, 364) == attribute(76));
    CHECK(at<int>(p13, 384) == attribute(16));                         // multiProcessorCount
    CHECK(at<int>(p13, 760) == -1);                                    // deviceNumaId

    int d = -1;
    CHECK(cudaChooseDevice(&d, p13.data()) == 0 && d == 0 && cudaChooseDevice(nullptr, p13.data()) != 0);
    int v = 0;
    CHECK(cuDeviceGetAttribute(&v, 102, 0) == 0 && v == 1 && cuDeviceGetAttribute(&v, 102, 1000) != 0);
    CHECK(cudaDeviceGetAttribute(&v, 102, 0) != 0 && cuDeviceGetAttribute(&v, 1, 0) == 0 && v == attribute(1));
}

// Holds a stream until open() is called.
struct Gate {
    std::atomic<bool> passed{false};
    static void wait(void *self) {
        while (!static_cast<Gate *>(self)->passed) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    void close(cudaStream_t s) { CHECK(cudaLaunchHostFunc(s, wait, this) == Success); }
    void open() { passed = true; }
};

// A failure is remembered until it is asked for, whatever succeeds in between.
static void lastError() {
    void *p = nullptr;
    (void)cudaGetLastError();
    CHECK(cudaGetLastError() == Success);
    CHECK(cudaMemcpy(nullptr, nullptr, 4, 1) != Success && cudaMalloc(&p, 16) == Success && cudaFree(p) == Success);
    CHECK(cudaPeekAtLastError() == InvalidValue && cudaGetLastError() == InvalidValue && cudaGetLastError() == Success);
    CHECK(cudaStreamCreate(nullptr) == InvalidValue && cudaGetLastError() == InvalidValue);
    CHECK(cuMemAlloc_v2(nullptr, 16) != Success && cudaGetLastError() == Success);      // the driver API keeps none
}

static void fills() {
    const size_t pitch = 64, rows = 8;
    unsigned char *p = nullptr;
    std::vector<unsigned char> want(pitch * rows, 0), got(want.size());
    CHECK(cudaMalloc((void **)&p, want.size()) == Success && cudaMemset(p, 0, want.size()) == Success);
    const auto same = [&] { return cudaMemcpy(got.data(), p, got.size(), 2) == Success && got == want; };

    CHECK(cudaMemset2D(p + 3, pitch, 7, 10, 4) == Success);
    for (int y = 0; y < 4; ++y) memset(&want[y * pitch + 3], 7, 10);
    CHECK(same());
    CHECK(cudaMemset3D({p, pitch, 64, 3}, 9, {5, 2, 2}) == Success);                    // slices are 3 rows apart
    for (int y : {0, 1, 3, 4}) memset(&want[y * pitch], 9, 5);
    CHECK(same());
    CHECK(cuMemsetD2D32_v2(p + 16, pitch, 0x01020304, 3, 2) == Success);
    for (int y = 0; y < 2; ++y) for (int x = 0; x < 3; ++x) for (int b = 0; b < 4; ++b) want[y * pitch + 16 + 4 * x + b] = static_cast<unsigned char>(4 - b);
    CHECK(same());
    CHECK(cuMemsetD16_v2(p + 128, 0xabcd, 3) == Success);
    for (int x = 0; x < 3; ++x) { want[128 + 2 * x] = 0xcd; want[129 + 2 * x] = 0xab; }
    CHECK(same());
    cudaStream_t s = 0;
    CHECK(cudaStreamCreate(&s) == Success && cudaMemset2DAsync(p, pitch, 1, 2, rows, s) == Success && cudaStreamSynchronize(s) == Success);
    for (size_t y = 0; y < rows; ++y) memset(&want[y * pitch], 1, 2);
    CHECK(same());

    CHECK(cudaMemset2D(p, pitch, 1, pitch + 1, 2) != Success && cudaMemset2D(p, 1, 1, 2, 1) == Success && cudaMemset2D(p, pitch, 1, 8, rows + 1) != Success);
    CHECK(cuMemsetD32_v2(p + 1, 1, 1) != Success && cuMemsetD32_v2(p, 1, want.size() / 4 + 1) != Success);
    CHECK(cudaMemset2D(p, pitch, 1, ~size_t{0}, 2) != Success && cudaMemset2D(p, ~size_t{0} / 2, 1, 8, 4) != Success);
    CHECK(cudaMemset2D(p, size_t{1} << 62, 1, 8, 5) != Success);                         // the last row's offset is 2^64
    CHECK(cudaMemset3D({p, pitch, 64, 4}, 1, {8, 1, 3}) != Success);                     // the third slice is outside
    CHECK(cudaMemset2D(p, pitch, 1, 0, 5) == Success && same());            // (the pitch is unused with one row)
    CHECK(cudaStreamDestroy(s) == Success && cudaFree(p) == Success);
}

static void eventsAndStreamMemory() {
    cudaStream_t s = 0;
    cudaEvent_t a = nullptr, b = nullptr, untimed = nullptr;
    float ms = -1;
    CHECK(cudaStreamCreate(&s) == Success && cudaEventCreateWithFlags(&a, 0) == Success && cudaEventCreateWithFlags(&b, 0) == Success);
    CHECK(cudaEventQuery(a) == Success && cudaEventSynchronize(a) == Success);          // nothing to wait for
    CHECK(cudaEventElapsedTime(&ms, a, b) == InvalidHandle);
    CHECK(cudaEventCreateWithFlags(&untimed, 4) == InvalidValue && cudaEventCreateWithFlags(&untimed, 2) == Success);
    Gate gate;
    CHECK(cudaEventRecord(a, s) == Success);
    gate.close(s);
    CHECK(cudaEventRecordWithFlags(b, s, 0) == Success && cudaEventRecord(untimed, s) == Success);
    CHECK(cudaEventRecordWithFlags(b, s, 2) == InvalidValue && cuEventRecordWithFlags(b, s, 2) == InvalidValue);
    CHECK(cudaEventQuery(b) == NotReady && cudaEventElapsedTime(&ms, a, b) == NotReady);
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    gate.open();
    CHECK(cudaEventSynchronize(b) == Success && cudaEventElapsedTime(&ms, a, b) == Success && ms >= 15);
    CHECK(cudaEventSynchronize(untimed) == Success && cudaEventElapsedTime(&ms, a, untimed) == InvalidHandle);
    CHECK(cudaEventDestroy(a) == Success && cudaEventDestroy(b) == Success && cudaEventDestroy(untimed) == Success);

    // A stream that waits for memory another one writes
    cudaStream_t t = 0;
    uint64_t *flag = nullptr;
    CHECK(cudaStreamCreate(&t) == Success && cudaHostAlloc((void **)&flag, 32, 0) == Success);
    memset(flag, 0, 32);
    std::atomic<bool> after{false};
    CHECK(cuStreamWaitValue32_v2(s, flag, 5, 0) == Success);                            // >= 5
    CHECK(cudaLaunchHostFunc(s, [](void *p) { *static_cast<std::atomic<bool> *>(p) = true; }, &after) == Success);
    CHECK(cuStreamWriteValue64_v2(t, flag, 4, 0) == Success && cudaStreamSynchronize(t) == Success && flag[0] == 4);
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    CHECK(!after);
    struct Op { uint32_t op, pad; void *address; uint64_t value; uint32_t flags, pad2; void *alias; uint64_t rest; };
    static_assert(sizeof(Op) == 48, "CUstreamBatchMemOpParams");
    Op ops[2] = {{5, 0, flag + 1, 77, 0, 0, nullptr, 0}, {2, 0, flag, 6, 0, 0, nullptr, 0}};
    CHECK(cuStreamBatchMemOp_v2(t, 2, ops, 0) == Success);
    CHECK(cudaStreamSynchronize(s) == Success && after && flag[0] == 6 && flag[1] == 77);
    ops[1].op = 99;
    CHECK(cuStreamBatchMemOp_v2(t, 2, ops, 0) != Success && cuStreamWaitValue32_v2(s, (char *)flag + 1, 0, 0) != Success);
    CHECK(cudaStreamSynchronize(t) == Success && cudaStreamDestroy(s) == Success && cudaStreamDestroy(t) == Success && cudaFreeHost(flag) == Success);
}

static uint64_t number(cudaMemPool_t pool, int attribute) {
    uint64_t v = ~0ull;
    CHECK(cudaMemPoolGetAttribute(pool, attribute, &v) == Success);
    return v;
}
enum { FollowEvents = 1, Opportunistic = 2, Threshold = 4, Reserved = 5, ReservedHigh = 6, Used = 7, UsedHigh = 8 };

static void memoryPools() {
    static_assert(sizeof(cudaMemPoolProps) == 88, "driver_types.h's struct");
    cudaMemPool_t standard = nullptr, pool = nullptr, current = nullptr;
    CHECK(cudaDeviceGetDefaultMemPool(&standard, 0) == Success && cudaDeviceGetMemPool(&current, 0) == Success && current == standard);
    CHECK(cudaMemPoolDestroy(standard) != Success && number(standard, Threshold) == 0);
    int yes = 0;
    CHECK(cudaMemPoolGetAttribute(standard, FollowEvents, &yes) == Success && yes == 1);

    cudaMemPoolProps props{};
    CHECK(cudaMemPoolCreate(&pool, &props) == InvalidValue);                            // no allocation type
    props.allocType = 1;
    props.location = {1, 0};
    props.maxSize = 1 << 20;
    CHECK(cudaMemPoolCreate(&pool, &props) == Success);
    uint64_t keep = ~0ull;
    CHECK(cudaMemPoolSetAttribute(pool, Threshold, &keep) == Success && number(pool, Threshold) == keep);

    // A block freed on a stream serves that stream again at once, and another only when it is done
    cudaStream_t s = 0, t = 0;
    void *a = nullptr, *b = nullptr, *c = nullptr;
    CHECK(cudaStreamCreate(&s) == Success && cudaStreamCreate(&t) == Success);
    CHECK(cudaMallocFromPoolAsync(&a, 10000, pool, s) == Success && cudaMemset(a, 3, 10000) == Success);
    const uint64_t used = number(pool, Used);
    CHECK(used >= 10000 && number(pool, Reserved) == used);
    Gate gate;
    gate.close(s);
    CHECK(cudaFreeAsync(a, s) == Success && number(pool, Used) == 0 && number(pool, Reserved) == used);
    CHECK(cudaFreeAsync(a, s) != Success);
    CHECK(cudaMallocFromPoolAsync(&b, 10000, pool, t) == Success && b != a);
    CHECK(cudaMallocFromPoolAsync(&c, 10000, pool, s) == Success && c == a);
    CHECK(number(pool, UsedHigh) == 2 * used && cudaFreeAsync(c, s) == Success);
    CHECK(cudaMemPoolTrimTo(pool, 0) == Success && number(pool, Reserved) == 2 * used); // still in use
    gate.open();
    CHECK(cudaStreamSynchronize(s) == Success);
    CHECK(cudaMallocFromPoolAsync(&c, 10000, pool, t) == Success && c == a && cudaFreeAsync(c, t) == Success);
    CHECK(cudaStreamSynchronize(t) == Success && cudaMemPoolTrimTo(pool, 0) == Success && number(pool, Reserved) == used);
    uint64_t zero = 0, one = 1;
    CHECK(cudaMemPoolSetAttribute(pool, UsedHigh, &zero) == Success && number(pool, UsedHigh) == used);
    CHECK(cudaMemPoolSetAttribute(pool, UsedHigh, &one) != Success && cudaMemPoolSetAttribute(pool, Used, &zero) != Success);
    CHECK(cudaMallocFromPoolAsync(&c, 2 << 20, pool, s) == OutOfMemory);

    // With a threshold of 0 what is unused goes back at the next synchronisation
    CHECK(cudaMemPoolSetAttribute(pool, Threshold, &zero) == Success && cudaFreeAsync(b, t) == Success);
    CHECK(cudaStreamSynchronize(t) == Success && number(pool, Reserved) == 0);
    unsigned type = 0;
    CHECK(cuPointerGetAttribute(&type, 2, b) != Success);

    CHECK(cudaDeviceSetMemPool(0, pool) == Success && cudaMallocAsync(&a, 100, s) == Success && number(pool, Used) >= 100);
    void *owner = nullptr;
    CHECK(cuPointerGetAttribute(&owner, 17, a) == Success && owner == pool);
    int access = -1;
    cudaMemLocation here{1, 0};
    const cudaMemAccessDesc none{{1, 0}, 0}, all{{1, 0}, 3};
    CHECK(cudaMemPoolGetAccess(&access, pool, &here) == Success && access == 3);
    CHECK(cudaMemPoolSetAccess(pool, &none, 1) != Success && cudaMemPoolSetAccess(pool, &all, 1) == Success);
    // Its memory outlives the call that destroys the pool
    CHECK(cudaMemPoolDestroy(pool) == Success && cudaMemPoolDestroy(pool) != Success);
    CHECK(cudaDeviceGetMemPool(&current, 0) == Success && current == standard);
    unsigned char seen = 0;
    CHECK(cudaMemset(a, 8, 100) == Success && cudaMemcpy(&seen, (char *)a + 99, 1, 2) == Success && seen == 8 && cudaFree(a) == Success);

    // cudaFreeAsync takes cudaMalloc's memory as well
    CHECK(cudaMalloc(&a, 64) == Success && cudaFreeAsync(a, s) == Success && cudaStreamSynchronize(s) == Success);
    CHECK(cuPointerGetAttribute(&type, 2, a) != Success);
    CHECK(cudaStreamDestroy(s) == Success && cudaStreamDestroy(t) == Success);
}

static void pointers() {
    char *p = nullptr;
    void *base = nullptr, *host = &base;
    size_t size = 0;
    unsigned type = 0;
    int ordinal = -1;
    CHECK(cudaMalloc((void **)&p, 5000) == Success);
    CHECK(cuMemGetAddressRange_v2(&base, &size, p + 4999) == Success && base == p && size == 5000);
    CHECK(cuPointerGetAttribute(&type, 2, p + 10) == Success && type == 2 && cuPointerGetAttribute(&host, 4, p) != Success);
    int which[] = {2, 9, 11, 12, 4};
    void *into[] = {&type, &ordinal, &base, &size, &host};
    CHECK(cuPointerGetAttributes(5, which, into, p + 1) == Success && type == 2 && ordinal == 0 && base == p && size == 5000 && !host);
    int here = 0;
    CHECK(cuPointerGetAttributes(5, which, into, &here) == Success && type == 0 && ordinal == -2 && !base);
    CHECK(cudaFree(p) == Success && cuMemGetAddressRange_v2(&base, &size, p) != Success);

    void *fn = nullptr;
    int status = -1;
    CHECK(cuGetProcAddress_v2("cuMemAlloc", &fn, 13000, 0, &status) == Success && fn && status == 0);
    CHECK(cuGetProcAddress_v2("cuNoSuchCall", &fn, 13000, 0, &status) == Success && !fn && status == 1);
    CHECK(cudaGetDriverEntryPointByVersion("cuCtxCreate", &fn, 12000, 0, &status) == Success && fn);
    CHECK(cudaGetDriverEntryPointByVersion("cuNoSuchCall", &fn, 13000, 0, nullptr) != Success);
}

static void contexts() {
    CUcontext primary = nullptr, own = nullptr, now = nullptr, popped = nullptr;
    unsigned flags = 99;
    int active = -1, device = -1;
    CHECK(cudaSetDevice(0) == Success && cuCtxGetCurrent(&primary) == Success && primary);
    CHECK(cuDevicePrimaryCtxGetState(0, &flags, &active) == Success && active == 1);
    CHECK(cuDevicePrimaryCtxRetain(&now, 0) == Success && now == primary && cuDevicePrimaryCtxRelease_v2(0) == Success);
    CHECK(cuDevicePrimaryCtxGetState(0, &flags, &active) == Success && active == 1);    // the runtime API uses it

    CHECK(cuCtxCreate_v2(&own, 0, 0) == Success && own != primary && cuCtxGetCurrent(&now) == Success && now == own);
    void *mine = nullptr;
    unsigned type = 0;
    CHECK(cuMemAlloc_v2(&mine, 100) == Success && cuPointerGetAttribute(&now, 1, mine) == Success && now == own);
    cudaStream_t s = 0;
    CHECK(cudaStreamCreate(&s) == Success && cuStreamGetCtx(s, &now) == Success && now == own && cudaStreamDestroy(s) == Success);
    CHECK(cuCtxPushCurrent_v2(primary) == Success && cuCtxGetCurrent(&now) == Success && now == primary);
    CHECK(cuCtxPopCurrent_v2(&popped) == Success && popped == primary && cuCtxGetCurrent(&now) == Success && now == own);
    std::thread([&] {                                                                   // each thread has its own stack
        CUcontext c = own;
        CHECK(cuCtxGetCurrent(&c) == Success && c == nullptr && cuCtxGetDevice(&device) == InvalidContext);
    }).join();
    CHECK(cuCtxDestroy_v2(own) == Success && cuPointerGetAttribute(&type, 2, mine) != Success);
    CHECK(cuCtxDestroy_v2(own) != Success && cuCtxPushCurrent_v2(own) != Success && cuCtxDestroy_v2(primary) != Success);
    CHECK(cuCtxSetCurrent(primary) == Success && cuCtxGetDevice(&device) == Success && device == 0);
}

// ── A second process ────────────────────────────────────────────────────────
static std::string hex(const Handle64 &h) {
    std::string s;
    for (unsigned char c : h.bytes) { s += "0123456789abcdef"[c >> 4]; s += "0123456789abcdef"[c & 15]; }
    return s;
}
static Handle64 parse(const char *s) {
    Handle64 h;
    for (auto &c : h.bytes) { unsigned v = 0; sscanf(s, "%2x", &v); c = static_cast<unsigned char>(v); s += 2; }
    return h;
}
static bool runAgain(const char *program, const std::string &arguments) {
#if defined(_WIN32)
    return system(("\"\"" + std::string(program) + "\" " + arguments + "\"").c_str()) == 0;
#else
    return system(("\"" + std::string(program) + "\" " + arguments).c_str()) == 0;
#endif
}

static int otherProcess(int argc, char **argv) {
    const std::string what = argv[1];
    if (what == "event") {
        cudaEvent_t e = nullptr;
        CHECK(argc == 3 && cudaIpcOpenEventHandle(&e, parse(argv[2])) == Success);
        CHECK(cudaEventQuery(e) == Success && cudaEventSynchronize(e) == Success);
        CHECK(cudaEventRecord(e, 0) == Success && cudaEventSynchronize(e) == Success && cudaEventDestroy(e) == Success);
    }
    if (what == "memory") {
        const Handle64 h = parse(argv[2]);
        int *p = nullptr, *q = nullptr;
        CHECK(cudaIpcOpenMemHandle((void **)&p, h, 0) == Success && cudaIpcOpenMemHandle((void **)&q, h, 0) == Success && p == q);
        std::vector<int> v(3000);
        CHECK(cudaMemcpy(v.data(), p, 12000, 2) == Success && v[0] == 0 && v[2999] == 2999);
        for (int &x : v) x *= 2;
        CHECK(cudaMemcpy(p, v.data(), 12000, 1) == Success);
        CHECK(cudaIpcCloseMemHandle(p) == Success && cudaMemcpy(p, v.data(), 4, 1) == Success);      // opened twice
        CHECK(cudaIpcCloseMemHandle(p) == Success && cudaIpcCloseMemHandle(p) != Success && cudaMemset(p, 0, 4) != Success);
    }
#if !defined(_WIN32)
    if (what == "pool") {
        cudaMemPool_t pool = nullptr;
        Handle64 h = parse(argv[3]);
        char *p = nullptr;
        void *no = nullptr;
        CHECK(cudaMemPoolImportFromShareableHandle(&pool, (void *)(intptr_t)atoi(argv[2]), 1, 0) == Success);
        CHECK(cudaMemPoolImportPointer((void **)&p, pool, &h) == Success && cudaMallocFromPoolAsync(&no, 16, pool, 0) != Success);
        char v[2] = {};
        CHECK(cudaMemcpy(v, p + 69999, 1, 2) == Success && v[0] == 21 && cudaMemset(p, 22, 70000) == Success && cudaFree(p) == Success);
        h.bytes[20] ^= 0x40;                                                            // more than the pool has
        CHECK(cudaMemPoolImportPointer((void **)&p, pool, &h) != Success);
    }
#endif
    return failures != 0;
}

static void sharing(const char *program) {
    Handle64 h{};
    cudaEvent_t e = nullptr, plain = nullptr;
    CHECK(cudaEventCreateWithFlags(&e, 2 | 4) == Success && cudaEventCreateWithFlags(&plain, 2) == Success);
    CHECK(cudaIpcGetEventHandle(&h, plain) != Success && cudaIpcGetEventHandle(&h, e) == Success && cudaEventRecord(e, 0) == Success);
    CHECK(cudaEventSynchronize(e) == Success && runAgain(program, "event " + hex(h)));
    CHECK(cudaEventQuery(e) == Success && cudaEventDestroy(e) == Success && cudaEventDestroy(plain) == Success);

    std::vector<int> v(3000);
    for (int i = 0; i < 3000; ++i) v[size_t(i)] = i;
    void *p = nullptr;
    CHECK(cudaMalloc(&p, 12000) == Success && cudaMemcpy(p, v.data(), 12000, 1) == Success);
    int attribute = -1;
#if defined(_WIN32)
    CHECK(cudaIpcGetMemHandle(&h, p) == NotSupported && cudaDeviceGetAttribute(&attribute, 119, 0) == Success && attribute == 0);
#else
    CHECK(cudaIpcGetMemHandle(&h, p) == Success && runAgain(program, "memory " + hex(h)));
    CHECK(cudaMemcpy(v.data(), p, 12000, 2) == Success && v[1] == 2 && v[2999] == 5998);
    void *q = nullptr;
    h.bytes[0] ^= 1;
    CHECK(cudaIpcOpenMemHandle(&q, h, 0) != Success);
    h.bytes[0] ^= 1;
    memset(h.bytes + 8, 0x7f, 3);                                                      // larger than its segment
    CHECK(cudaIpcOpenMemHandle(&q, h, 0) != Success);

    CHECK(cudaDeviceGetAttribute(&attribute, 119, 0) == Success && attribute == 1);
    cudaMemPoolProps props{};
    props.allocType = props.handleTypes = 1;
    props.location = {1, 0};
    cudaMemPool_t pool = nullptr;
    int fd = -1;
    char *a = nullptr, *b = nullptr;
    CHECK(cudaMemPoolCreate(&pool, &props) == Success && cudaMemPoolExportToShareableHandle(&fd, pool, 1, 0) == Success && fd >= 0);
    CHECK(cudaMallocFromPoolAsync((void **)&a, 5000, pool, 0) == Success && cudaMallocFromPoolAsync((void **)&b, 70000, pool, 0) == Success);
    CHECK(cudaMemset(a, 20, 5000) == Success && cudaMemset(b, 21, 70000) == Success && cudaMemPoolExportPointer(&h, b) == Success);
    CHECK(fcntl(fd, F_SETFD, 0) == 0 && runAgain(program, "pool " + std::to_string(fd) + " " + hex(h)));
    char x = 0, y = 0;
    CHECK(cudaMemcpy(&x, a + 4999, 1, 2) == Success && x == 20 && cudaMemcpy(&y, b + 69999, 1, 2) == Success && y == 22);
    CHECK(close(fd) == 0 && cudaFree(a) == Success && cudaFree(b) == Success && cudaMemPoolDestroy(pool) == Success);
    CHECK(cudaIpcGetMemHandle(&h, p) == Success);
#endif
    CHECK(cudaFree(p) == Success);
}

int main(int argc, char **argv) {
#if !defined(_WIN32)
    std::set_terminate([] {   // says where: an exception at exit has no other witness
        void *frames[64];
        backtrace_symbols_fd(frames, backtrace(frames, 64), 2);
        abort();
    });
#endif
    if (argc > 1) return otherProcess(argc, argv);
    int count = 0;
    CHECK(cudaGetDeviceCount(&count) == 0 && count >= 1);
    deviceProperties();
    std::vector<float> in(1000, 42.0f), out(1000);
    void *p = nullptr;
    CHECK(cudaMalloc(&p, 4000) == 0 && p);
    CHECK(cudaMemcpy(p, in.data(), 4000, 1) == 0 && cudaMemcpy(out.data(), p, 4000, 2) == 0 && in == out);
    CHECK(cudaFree(p) == 0 && cudaDeviceSynchronize() == 0);
    lastError();
    fills();
    eventsAndStreamMemory();
    memoryPools();
    pointers();
    contexts();
    sharing(argv[0]);
    CHECK(cudaDeviceReset() == Success && cudaMalloc(&p, 16) == Success && cudaFree(p) == Success);
    printf("%s: the runtime API on NVIDIA's structs\n", failures ? "FAILED" : "[PASS]");
    return failures != 0;
}
