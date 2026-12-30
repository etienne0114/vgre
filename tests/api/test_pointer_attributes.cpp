// cudaPointerGetAttributes on CUDA's struct, and page-locked host memory: registration, its
// flags, and its use where a device address is asked for.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

extern "C" {
typedef int cudaError_t;
struct cudaPointerAttributes { int type, device; void *devicePointer, *hostPointer; };   // CUDA 12's: 24 bytes

cudaError_t cudaPointerGetAttributes(cudaPointerAttributes *, const void *);
cudaError_t cudaMalloc(void **, size_t);
cudaError_t cudaFree(void *);
cudaError_t cudaMallocManaged(void **, size_t, unsigned);
cudaError_t cudaHostAlloc(void **, size_t, unsigned);
cudaError_t cudaFreeHost(void *);
cudaError_t cudaHostRegister(void *, size_t, unsigned);
cudaError_t cudaHostUnregister(void *);
cudaError_t cudaHostGetFlags(unsigned *, void *);
cudaError_t cudaHostGetDevicePointer(void **, void *, unsigned);
cudaError_t cudaMemcpy(void *, const void *, size_t, int);
cudaError_t cudaMemcpy2D(void *, size_t, const void *, size_t, size_t, size_t, int);
cudaError_t cudaMemset(void *, int, size_t);
}
enum { Success = 0, InvalidValue = 1, AlreadyRegistered = 712, NotRegistered = 713 };
enum { Unregistered = 0, Host = 1, Device = 2, Managed = 3 };
enum { ToDevice = 1, ToHost = 2, OnDevice = 3 };

static int failures = 0;
#define CHECK(cond) do { if (!(cond)) { ++failures; printf("FAIL %s:%d: %s\n", __func__, __LINE__, #cond); } } while (0)

static cudaPointerAttributes of(const void *p) {
    struct { cudaPointerAttributes a; uint64_t after; } s;
    memset(&s, 0x5c, sizeof s);
    CHECK(cudaPointerGetAttributes(&s.a, p) == Success);
    CHECK(s.after == 0x5c5c5c5c5c5c5c5cull);         // nothing past the struct is written
    return s.a;
}

static void attributes() {
    static_assert(sizeof(cudaPointerAttributes) == 8 + 2 * sizeof(void *), "the struct of driver_types.h");
    int local = 42;
    CHECK(cudaPointerGetAttributes(nullptr, &local) == InvalidValue);
    void *p = nullptr;
    CHECK(cudaMalloc(&p, 64) == Success);
    char *inside = static_cast<char *>(p) + 40;
    auto a = of(inside);
    CHECK(a.type == Device && a.device == 0 && a.devicePointer == inside && a.hostPointer == nullptr);
    cudaFree(p);
    CHECK(cudaMallocManaged(&p, 64, 1) == Success);
    a = of(p);
    CHECK(a.type == Managed && a.device == 0 && a.devicePointer == p && a.hostPointer == p);
    cudaFree(p);
    a = of(&local);
    CHECK(a.type == Unregistered && a.devicePointer == nullptr);
    CHECK(cudaHostAlloc(&p, 100, 4) == Success);
    inside = static_cast<char *>(p) + 99;
    a = of(inside);
    CHECK(a.type == Host && a.device == 0 && a.devicePointer == inside && a.hostPointer == inside);
    CHECK(cudaFreeHost(p) == Success && of(p).type == Unregistered);
}

static void pageLocked() {
    std::vector<unsigned char> v(10000);
    unsigned char *p = v.data() + 100;
    unsigned flags = 99;
    void *d = nullptr;
    CHECK(cudaHostGetFlags(&flags, p) == InvalidValue && cudaHostGetDevicePointer(&d, p, 0) == InvalidValue);
    CHECK(cudaHostUnregister(p) == NotRegistered);
    CHECK(cudaHostRegister(p, 5000, 2) == Success);
    CHECK(cudaHostGetFlags(&flags, p + 4999) == Success && flags == 2);
    CHECK(cudaHostGetFlags(&flags, p + 5000) == InvalidValue);
    CHECK(cudaHostGetDevicePointer(&d, p + 10, 0) == Success && d == p + 10 && cudaHostGetDevicePointer(&d, p, 1) == InvalidValue);
    // a range registered in part is refused; its neighbours are not
    CHECK(cudaHostRegister(p, 5000, 0) == AlreadyRegistered && cudaHostRegister(p - 50, 51, 0) == AlreadyRegistered);
    CHECK(cudaHostRegister(p + 4999, 10, 0) == AlreadyRegistered && cudaHostRegister(p - 100, 9000, 0) == AlreadyRegistered);
    CHECK(cudaHostRegister(p - 50, 50, 0) == Success && cudaHostRegister(p + 5000, 10, 0) == Success);
    CHECK(cudaHostUnregister(p - 50) == Success && cudaHostUnregister(p + 5000) == Success);
    CHECK(cudaHostUnregister(p + 1) == NotRegistered && cudaFreeHost(p) == InvalidValue);

    // Every call that takes a device address takes it
    void *dev = nullptr;
    CHECK(cudaMalloc(&dev, 256) == Success && cudaMemset(dev, 7, 256) == Success);
    CHECK(cudaMemset(p + 4990, 3, 10) == Success && p[4990] == 3 && p[4999] == 3 && p[5000] == 0);
    CHECK(cudaMemset(p + 4990, 3, 11) == InvalidValue);
    CHECK(cudaMemcpy(p, dev, 256, OnDevice) == Success && p[0] == 7 && p[255] == 7 && p[256] == 0);
    p[1] = 9;
    CHECK(cudaMemcpy(dev, p, 256, OnDevice) == Success);
    unsigned char back[256] = {};
    CHECK(cudaMemcpy(back, dev, 256, ToHost) == Success && back[0] == 7 && back[1] == 9);
    CHECK(cudaMemcpy(back, p + 1, 1, ToHost) == Success && back[0] == 9 && cudaMemcpy(p + 2, back, 1, ToDevice) == Success && p[2] == 9);
    CHECK(cudaMemcpy(p + 4999, dev, 2, OnDevice) == InvalidValue);
    CHECK(cudaMemcpy2D(p + 1000, 64, dev, 16, 16, 4, OnDevice) == Success && p[1000] == 7 && p[1001] == 9 && p[1016] == 0 && p[1064] == 7);
    CHECK(cudaMemcpy2D(p + 4000, 500, dev, 16, 16, 4, OnDevice) == InvalidValue);    // past its end
    CHECK(cudaMemcpy(v.data() + 6000, dev, 8, OnDevice) == InvalidValue);            // never registered

    // a run of cudaMalloc's memory ends with it, wherever it starts
    CHECK(cudaMemset(static_cast<char *>(dev) + 200, 1, 56) == Success && cudaMemset(static_cast<char *>(dev) + 200, 1, 57) == InvalidValue);
    cudaFree(dev);
    CHECK(cudaHostUnregister(p) == Success && cudaHostUnregister(p) == NotRegistered && of(p).type == Unregistered);
}

int main() {
    attributes();
    pageLocked();
    printf("%s: pointer attributes and page-locked memory\n", failures ? "FAILED" : "[PASS]");
    return failures != 0;
}
