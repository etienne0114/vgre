// The runtime API's arrays through its C entry points: creation, what they say about
// themselves, copies in every shape, mipmapped arrays, and buffers and arrays mapped from
// memory another API or process shares.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <string>
#endif

extern "C" {
typedef int cudaError_t;
typedef uint64_t cudaArray_t, cudaStream_t, cudaExternalMemory_t, cudaTextureObject_t;
struct cudaChannelFormatDesc { int x, y, z, w, f; };
struct cudaExtent { size_t width, height, depth; };
struct cudaPos { size_t x, y, z; };
struct cudaPitchedPtr { void *ptr; size_t pitch, xsize, ysize; };
struct cudaMemcpy3DPeerParms {
    cudaArray_t srcArray; cudaPos srcPos; cudaPitchedPtr srcPtr; int srcDevice;
    cudaArray_t dstArray; cudaPos dstPos; cudaPitchedPtr dstPtr; int dstDevice;
    cudaExtent extent;
};
struct cudaArrayMemoryRequirements { size_t size, alignment; unsigned reserved[4]; };
struct cudaArraySparseProperties { unsigned tile[3], miptailFirstLevel; unsigned long long miptailSize; unsigned flags, reserved[4]; };
struct cudaExternalMemoryHandleDesc {
    int type;
    union { int fd; struct { void *handle; const void *name; } win32; const void *nvSciBufObject; } handle;
    unsigned long long size;
    unsigned flags, reserved[16];
};
struct cudaExternalMemoryBufferDesc { unsigned long long offset, size; unsigned flags, reserved[16]; };
struct cudaExternalMemoryMipmappedArrayDesc {
    unsigned long long offset; cudaChannelFormatDesc formatDesc; cudaExtent extent; unsigned flags, numLevels, reserved[16];
};

cudaError_t cudaMallocArray(cudaArray_t *, const cudaChannelFormatDesc *, size_t, size_t, unsigned);
cudaError_t cudaMalloc3DArray(cudaArray_t *, const cudaChannelFormatDesc *, cudaExtent, unsigned);
cudaError_t cudaFreeArray(cudaArray_t);
cudaError_t cudaMallocMipmappedArray(cudaArray_t *, const cudaChannelFormatDesc *, cudaExtent, unsigned, unsigned);
cudaError_t cudaGetMipmappedArrayLevel(cudaArray_t *, cudaArray_t, unsigned);
cudaError_t cudaFreeMipmappedArray(cudaArray_t);
cudaError_t cudaArrayGetInfo(cudaChannelFormatDesc *, cudaExtent *, unsigned *, cudaArray_t);
cudaError_t cudaGetChannelDesc(cudaChannelFormatDesc *, cudaArray_t);
cudaChannelFormatDesc cudaCreateChannelDesc(int, int, int, int, int);
cudaError_t cudaArrayGetPlane(cudaArray_t *, cudaArray_t, unsigned);
cudaError_t cudaArrayGetMemoryRequirements(cudaArrayMemoryRequirements *, cudaArray_t, int);
cudaError_t cudaMipmappedArrayGetMemoryRequirements(cudaArrayMemoryRequirements *, cudaArray_t, int);
cudaError_t cudaArrayGetSparseProperties(cudaArraySparseProperties *, cudaArray_t);
cudaError_t cudaMemcpyToArray(cudaArray_t, size_t, size_t, const void *, size_t, int);
cudaError_t cudaMemcpyFromArray(void *, cudaArray_t, size_t, size_t, size_t, int);
cudaError_t cudaMemcpyArrayToArray(cudaArray_t, size_t, size_t, cudaArray_t, size_t, size_t, size_t, int);
cudaError_t cudaMemcpy2DToArray(cudaArray_t, size_t, size_t, const void *, size_t, size_t, size_t, int);
cudaError_t cudaMemcpy2DFromArray(void *, size_t, cudaArray_t, size_t, size_t, size_t, size_t, int);
cudaError_t cudaMemcpy2DArrayToArray(cudaArray_t, size_t, size_t, cudaArray_t, size_t, size_t, size_t, size_t, int);
cudaError_t cudaMemcpy2DToArrayAsync(cudaArray_t, size_t, size_t, const void *, size_t, size_t, size_t, int, cudaStream_t);
cudaError_t cudaMemcpy2DFromArrayAsync(void *, size_t, cudaArray_t, size_t, size_t, size_t, size_t, int, cudaStream_t);
cudaError_t cudaMemcpy3DPeer(const cudaMemcpy3DPeerParms *);
cudaError_t cudaMalloc(void **, size_t);
cudaError_t cudaFree(void *);
cudaError_t cudaMemcpy(void *, const void *, size_t, int);
cudaError_t cudaMemset(void *, int, size_t);
cudaError_t cudaStreamCreate(cudaStream_t *);
cudaError_t cudaStreamSynchronize(cudaStream_t);
cudaError_t cudaStreamDestroy(cudaStream_t);
cudaError_t cudaImportExternalMemory(cudaExternalMemory_t *, const cudaExternalMemoryHandleDesc *);
cudaError_t cudaDestroyExternalMemory(cudaExternalMemory_t);
cudaError_t cudaExternalMemoryGetMappedBuffer(void **, cudaExternalMemory_t, const cudaExternalMemoryBufferDesc *);
cudaError_t cudaExternalMemoryGetMappedMipmappedArray(cudaArray_t *, cudaExternalMemory_t, const cudaExternalMemoryMipmappedArrayDesc *);
}
enum { Success = 0, InvalidValue = 1, InvalidPitch = 12, InvalidChannel = 20, InvalidDevice = 101, InvalidHandle = 400, NotSupported = 801 };
enum { ToDevice = 1, ToHost = 2, OnDevice = 3, Default = 4 };
enum { Signed = 0, Unsigned = 1, Float = 2 };

static int failures = 0;
#define CHECK(cond) do { if (!(cond)) { ++failures; printf("FAIL %s:%d: %s\n", __func__, __LINE__, #cond); } } while (0)

static void creation() {
    const cudaChannelFormatDesc f = cudaCreateChannelDesc(32, 0, 0, 0, Float), u4 = cudaCreateChannelDesc(8, 8, 8, 8, Unsigned),
                                half2 = cudaCreateChannelDesc(16, 16, 0, 0, Float);
    cudaArray_t a = 0;
    cudaChannelFormatDesc d{};
    cudaExtent e{};
    unsigned flags = 9;
    CHECK(cudaMallocArray(&a, &f, 16, 0, 0) == Success);                 // 1-D: height 0
    CHECK(cudaArrayGetInfo(&d, &e, &flags, a) == Success && !memcmp(&d, &f, sizeof d));
    CHECK(e.width == 16 && e.height == 0 && e.depth == 0 && flags == 0);
    CHECK(cudaFreeArray(a) == Success && cudaFreeArray(a) == InvalidHandle && cudaFreeArray(0) == Success);
    CHECK(cudaMallocArray(&a, &half2, 8, 8, 2) == Success);
    CHECK(cudaArrayGetInfo(&d, &e, &flags, a) == Success && !memcmp(&d, &half2, sizeof d) && e.height == 8 && flags == 2);
    CHECK(cudaGetChannelDesc(&d, a) == Success && d.x == 16 && d.y == 16 && d.z == 0 && d.f == Float);
    cudaArray_t plane = 0;
    CHECK(cudaArrayGetPlane(&plane, a, 0) == InvalidValue);
    cudaArraySparseProperties sparse;
    CHECK(cudaArrayGetSparseProperties(&sparse, a) == InvalidValue);
    cudaFreeArray(a);
    CHECK(cudaMalloc3DArray(&a, &u4, {4, 4, 3}, 1) == Success);          // three layers
    CHECK(cudaArrayGetInfo(&d, &e, &flags, a) == Success && !memcmp(&d, &u4, sizeof d) && e.depth == 3 && flags == 1);
    cudaFreeArray(a);
    // memory requirements are for arrays that get their memory later
    cudaArrayMemoryRequirements r;
    CHECK(cudaMallocArray(&a, &f, 64, 64, 0) == Success);
    CHECK(cudaArrayGetMemoryRequirements(&r, a, 0) == InvalidValue && cudaArrayGetMemoryRequirements(nullptr, a, 0) == InvalidValue);
    cudaFreeArray(a);
    CHECK(cudaMallocArray(&a, &f, 64, 64, 0x40) == NotSupported);        // sparse

    const cudaChannelFormatDesc none{0, 0, 0, 0, Signed}, three{32, 32, 32, 0, Float};
    CHECK(cudaMallocArray(nullptr, &f, 4, 4, 0) == InvalidValue && cudaMallocArray(&a, nullptr, 4, 4, 0) == InvalidValue);
    CHECK(cudaMallocArray(&a, &f, 0, 4, 0) == InvalidValue && cudaMalloc3DArray(&a, &f, {0, 4, 4}, 0) == InvalidValue);
    CHECK(cudaMallocArray(&a, &none, 4, 4, 0) == InvalidChannel && cudaMallocArray(&a, &three, 4, 4, 0) == InvalidChannel);
}

static void copies() {
    const cudaChannelFormatDesc i32{32, 0, 0, 0, Signed};
    cudaArray_t a = 0, b = 0;
    CHECK(cudaMallocArray(&a, &i32, 6, 4, 0) == Success && cudaMallocArray(&b, &i32, 6, 4, 0) == Success);
    std::vector<int> v(40), w(40, -1);
    for (int i = 0; i < 40; ++i) v[i] = i;
    // rows 8 apart in memory, 6 in the array; offsets and widths in bytes
    CHECK(cudaMemcpy2DToArray(a, 0, 0, v.data(), 32, 24, 4, ToDevice) == Success);
    CHECK(cudaMemcpy2DFromArray(w.data(), 32, a, 4, 1, 16, 3, ToHost) == Success);
    for (int y = 0; y < 5; ++y) for (int x = 0; x < 8; ++x) CHECK(w[y * 8 + x] == (y < 3 && x < 4 ? (y + 1) * 8 + x + 1 : -1));
    // a run of bytes goes on into the next row
    CHECK(cudaMemcpyFromArray(w.data(), a, 16, 0, 16, ToHost) == Success && w[0] == 4 && w[1] == 5 && w[2] == 8 && w[3] == 9);
    CHECK(cudaMemcpyToArray(b, 20, 1, v.data() + 30, 12, ToDevice) == Success);
    CHECK(cudaMemcpyFromArray(w.data(), b, 0, 0, 96, ToHost) == Success && w[10] == 0 && w[11] == 30 && w[13] == 32 && w[14] == 0);
    CHECK(cudaMemcpyArrayToArray(b, 0, 0, a, 8, 3, 16, OnDevice) == Success);
    CHECK(cudaMemcpyFromArray(w.data(), b, 0, 0, 16, ToHost) == Success && w[0] == 26 && w[3] == 29);
    CHECK(cudaMemcpy2DArrayToArray(b, 12, 2, a, 0, 0, 12, 2, OnDevice) == Success);
    CHECK(cudaMemcpy2DFromArray(w.data(), 12, b, 12, 2, 12, 2, Default) == Success && w[0] == 0 && w[2] == 2 && w[3] == 8 && w[5] == 10);
    // past the array's edges, rows wider than the pitch
    CHECK(cudaMemcpy2DToArray(a, 4, 0, v.data(), 32, 24, 1, ToDevice) == InvalidValue);
    CHECK(cudaMemcpy2DToArray(a, 0, 3, v.data(), 32, 24, 2, ToDevice) == InvalidValue);
    CHECK(cudaMemcpyToArray(a, 0, 3, v.data(), 28, ToDevice) == InvalidValue);
    CHECK(cudaMemcpy2DToArray(a, 0, 0, v.data(), 20, 24, 2, ToDevice) == InvalidPitch);
    CHECK(cudaMemcpy2DToArray(a + 1000000, 0, 0, v.data(), 24, 24, 1, ToDevice) == InvalidHandle);
    CHECK(cudaMemcpy2DToArray(a, 0, 0, v.data(), 24, 24, 0, ToDevice) == Success);

    cudaStream_t s = 0;
    CHECK(cudaStreamCreate(&s) == Success);
    for (int &x : v) x += 1000;
    CHECK(cudaMemcpy2DToArrayAsync(a, 0, 0, v.data(), 24, 24, 4, ToDevice, s) == Success);
    CHECK(cudaMemcpy2DFromArrayAsync(w.data(), 24, a, 0, 0, 24, 4, ToHost, s) == Success);
    CHECK(cudaStreamSynchronize(s) == Success && !memcmp(v.data(), w.data(), 96));
    cudaStreamDestroy(s);

    void *p = nullptr;
    CHECK(cudaMalloc(&p, 96) == Success);
    cudaMemcpy3DPeerParms q{};
    q.srcArray = a;
    q.dstPtr = {p, 24, 6, 4};
    q.extent = {6, 4, 1};
    CHECK(cudaMemcpy3DPeer(&q) == Success && cudaMemcpy(w.data(), p, 96, ToHost) == Success && w[23] == 1023);
    q.srcDevice = 4096;
    CHECK(cudaMemcpy3DPeer(&q) == InvalidDevice);
    cudaFree(p);
    cudaFreeArray(a);
    cudaFreeArray(b);
}

static void mipmapped() {
    const cudaChannelFormatDesc i32{32, 0, 0, 0, Signed};
    cudaArray_t m = 0, l = 0;
    cudaExtent e{};
    CHECK(cudaMallocMipmappedArray(&m, &i32, {8, 8, 0}, 3, 0) == Success);
    for (unsigned i = 0; i < 3; ++i)
        CHECK(cudaGetMipmappedArrayLevel(&l, m, i) == Success && cudaArrayGetInfo(nullptr, &e, nullptr, l) == Success && e.width == 8u >> i && e.height == 8u >> i);
    CHECK(cudaGetMipmappedArrayLevel(&l, m, 3) == InvalidValue && cudaGetMipmappedArrayLevel(&l, l, 0) == InvalidHandle);
    CHECK(cudaFreeArray(m) == InvalidHandle && cudaFreeMipmappedArray(m) == Success && cudaFreeMipmappedArray(m) == InvalidHandle);
}

// `size` bytes shared by a handle; `view` is how the other API sees them.
struct Shared {
    static constexpr size_t size = 1 << 18;
    unsigned char *view = nullptr;
    cudaExternalMemoryHandleDesc desc{};
#if defined(_WIN32)
    HANDLE h = nullptr;
    Shared() {
        h = CreateFileMappingW(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE, 0, DWORD(size), nullptr);
        view = static_cast<unsigned char *>(MapViewOfFile(h, FILE_MAP_ALL_ACCESS, 0, 0, size));
        desc.type = 2;   // opaque Win32: the application keeps its handle
        desc.handle.win32.handle = h;
        desc.handle.win32.name = nullptr;   // {} clears the first member of the union only
        desc.size = size;
    }
    ~Shared() { UnmapViewOfFile(view); CloseHandle(h); }
#else
    Shared() {
        const std::string name = "/vgre_" + std::to_string(getpid());
        const int fd = shm_open(name.c_str(), O_RDWR | O_CREAT | O_EXCL, 0600);
        shm_unlink(name.c_str());
        if (fd < 0 || ftruncate(fd, off_t(size))) { perror("shm_open"); return; }
        view = static_cast<unsigned char *>(mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0));
        desc.type = 1;   // opaque descriptor: the import takes it over
        desc.handle.fd = fd;
        desc.size = size;
    }
    ~Shared() { munmap(view, size); }
#endif
};

static void externalMemory() {
    Shared shared;
    CHECK(shared.view != nullptr && shared.view != reinterpret_cast<unsigned char *>(-1));
    cudaExternalMemory_t mem = 0;
    auto desc = shared.desc;
    desc.size = 0;
    CHECK(cudaImportExternalMemory(&mem, &desc) == InvalidValue);
#if !defined(_WIN32)
    desc.size = Shared::size * 2;                    // more than there is
    CHECK(cudaImportExternalMemory(&mem, &desc) == InvalidValue);
    desc.size = Shared::size;
    desc.handle.fd = -1;
    CHECK(cudaImportExternalMemory(&mem, &desc) == InvalidValue);
#endif
    desc = shared.desc;
    desc.type = 5;                                   // a Direct3D 12 resource
    CHECK(cudaImportExternalMemory(&mem, &desc) == NotSupported);
    CHECK(cudaImportExternalMemory(&mem, &shared.desc) == Success);

    // A buffer at an offset no page starts at: writes are seen on both sides
    void *p = nullptr, *q = nullptr;
    cudaExternalMemoryBufferDesc b{};
    b.offset = 70000;
    b.size = 1000;
    CHECK(cudaExternalMemoryGetMappedBuffer(&p, mem, &b) == Success);
    for (int i = 0; i < 1000; ++i) shared.view[70000 + i] = static_cast<unsigned char>(i);
    std::vector<unsigned char> back(1000);
    CHECK(cudaMemcpy(back.data(), p, 1000, ToHost) == Success && back[0] == 0 && back[255] == 255 && back[999] == (999 & 255));
    CHECK(cudaMemset(p, 0x5a, 1000) == Success && shared.view[70000] == 0x5a && shared.view[70999] == 0x5a && shared.view[71000] == 0 && shared.view[69999] == 0);
    b.offset = Shared::size - 10;
    CHECK(cudaExternalMemoryGetMappedBuffer(&q, mem, &b) == InvalidValue);
    b.offset = ~0ull - 100;                          // offset + size wraps around
    CHECK(cudaExternalMemoryGetMappedBuffer(&q, mem, &b) == InvalidValue);

    // A mipmapped array in it: its levels are the shared bytes
    cudaExternalMemoryMipmappedArrayDesc m{};
    m.offset = 131072;
    m.formatDesc = {32, 0, 0, 0, Signed};
    m.extent = {16, 16, 0};
    m.numLevels = 2;
    cudaArray_t array = 0, level = 0;
    CHECK(cudaExternalMemoryGetMappedMipmappedArray(&array, mem, &m) == Success);
    CHECK(cudaGetMipmappedArrayLevel(&level, array, 0) == Success);
    std::vector<int> v(256);
    for (int i = 0; i < 256; ++i) v[i] = i * 7 + 1;
    CHECK(cudaMemcpy2DToArray(level, 0, 0, v.data(), 64, 64, 16, ToDevice) == Success);
    CHECK(!memcmp(shared.view + 131072, v.data(), 1024));
    CHECK(cudaGetMipmappedArrayLevel(&level, array, 1) == Success);
    const int seven = 777;
    memcpy(shared.view + 131072 + 1024, &seven, 4);
    int got = 0;
    CHECK(cudaMemcpyFromArray(&got, level, 0, 0, 4, ToHost) == Success && got == 777);
    m.extent = {1024, 1024, 0};
    cudaArray_t big = 0;
    CHECK(cudaExternalMemoryGetMappedMipmappedArray(&big, mem, &m) == InvalidValue);

    // Mappings outlive the object, and are freed like any memory
    CHECK(cudaDestroyExternalMemory(mem) == Success && cudaDestroyExternalMemory(mem) == InvalidHandle);
    CHECK(cudaExternalMemoryGetMappedBuffer(&q, mem, &b) == InvalidValue);
    CHECK(cudaMemset(p, 1, 4) == Success && shared.view[70003] == 1 && shared.view[70004] == 0x5a);
    CHECK(cudaFree(p) == Success && cudaFree(p) != Success);
    CHECK(cudaFreeMipmappedArray(array) == Success);
    CHECK(shared.view[70000] == 1);                  // still the other API's
#if defined(__linux__)
    // nothing of it stays mapped but the test's own view
    int mapped = 0;
    std::ifstream maps("/proc/self/maps");
    for (std::string line; std::getline(maps, line);) mapped += line.find("/vgre_" + std::to_string(getpid())) != std::string::npos;
    CHECK(mapped == 1);
#endif
}

int main() {
    creation();
    copies();
    mipmapped();
    externalMemory();
    printf("%s: arrays and external memory\n", failures ? "FAILED" : "[PASS]");
    return failures != 0;
}
