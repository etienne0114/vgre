// cuFFT Xt: multi-GPU plans and descriptors, general-type plans (cufftXtMakePlanMany),
// work-area policy, callbacks.
//
// A plan is spread over GPUs by cufftXtSetGPUs (2 to 16 distinct devices, before
// cufftMakePlan*). Its data lives in cudaLibXtDesc descriptors (cufftXtMalloc: one device
// allocation per GPU), laid out as cuFFT documents ("Multiple GPU Data Organization"):
//   batched transforms   the batches split over the GPUs, the first batch % nGPUs one more each
//   single 2-d / 3-d     natural order (CUFFT_XT_FORMAT_INPUT / _INPLACE): split along the
//                        outermost dim x, the first n[0] % nGPUs one more row / plane each;
//                        after a transform (CUFFT_XT_FORMAT_OUTPUT / _INPLACE_SHUFFLED): split
//                        along y, GPU g holding [n[0]][its y count][rest]; transforming that
//                        returns natural order
// Real-to-complex / complex-to-real descriptors hold the in-place layout (real rows padded to
// 2 (n/2 + 1)), host data in cufftXtMemcpy too. cufftXtMemcpy puts host data in the
// descriptor's format and copies a descriptor back to the host in natural order. A single
// 1-d transform over GPUs (cuFFT's string / substring order) is not implemented: such plans
// fail with CUFFT_NOT_SUPPORTED. A plan on one device may use descriptors too: one buffer.
//
// The cufftExec* calls on a multi-GPU plan take descriptors, as in cuFFT.

#include "vgre/core/device_residency.h"
#include "cufft_internal.h"
#include "vgre/api/cuda_interceptor.h"

#include <climits>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace vgre_cufft;

namespace {

// cudaDataType values (library_types.h)
enum : int {
    R_32F = 0, R_64F = 1, R_16F = 2, C_32F = 4, C_64F = 5, C_16F = 6, R_16BF = 14, C_16BF = 15
};

// cufftXtMakePlanMany's type triple as a cufftType.
bool xtType(int in, int out, int exec, cufftType_t &t) {
    struct Row { int in, out, exec; cufftType_t t; };
    static const Row rows[] = {
        {C_32F, C_32F, C_32F, CUFFT_C2C}, {R_32F, C_32F, C_32F, CUFFT_R2C}, {C_32F, R_32F, C_32F, CUFFT_C2R},
        {C_64F, C_64F, C_64F, CUFFT_Z2Z}, {R_64F, C_64F, C_64F, CUFFT_D2Z}, {C_64F, R_64F, C_64F, CUFFT_Z2D},
        {C_16F, C_16F, C_16F, CUFFT_C16C}, {R_16F, C_16F, C_16F, CUFFT_R16C}, {C_16F, R_16F, C_16F, CUFFT_C16R},
        {C_16BF, C_16BF, C_16BF, CUFFT_C16BFC}, {R_16BF, C_16BF, C_16BF, CUFFT_R16BFC},
        {C_16BF, R_16BF, C_16BF, CUFFT_C16BFR},
    };
    for (const Row &r : rows)
        if (r.in == in && r.out == out && r.exec == exec) { t = r.t; return true; }
    return false;
}

bool knownFormat(int f) {
    return f == CUFFT_XT_FORMAT_INPUT || f == CUFFT_XT_FORMAT_OUTPUT || f == CUFFT_XT_FORMAT_INPLACE ||
           f == CUFFT_XT_FORMAT_INPLACE_SHUFFLED || f == CUFFT_XT_FORMAT_1D_INPUT_SHUFFLED;
}
// split along y (the layout after a single multi-GPU 2-d / 3-d transform)
bool shuffled(int f) { return f == CUFFT_XT_FORMAT_OUTPUT || f == CUFFT_XT_FORMAT_INPLACE_SHUFFLED; }

// A plan's descriptor data: natural order, row-major dims d[0..rank-1] (the last one
// n/2 + 1 for real transforms: complex elements, or the same bytes of padded reals), of
// complex elements of `elem` bytes, `batch` of them.
struct Geom {
    int rank = 0, nG = 1;
    int64_t d[3] = {1, 1, 1};
    int64_t elem = 0, batch = 1;
    int64_t perBatch() const { return d[0] * d[1] * d[2] * elem; }
    int64_t total() const { return batch * perBatch(); }
    // first index and count of part g of `m` split over nG
    void part(int64_t m, int g, int64_t &start, int64_t &count) const {
        const int64_t q = m / nG, r = m % nG;
        count = q + (g < r ? 1 : 0);
        start = g * q + std::min<int64_t>(g, r);
    }
};

Geom geomOf(const CufftPlan &p) {
    Geom g;
    g.rank = p.rank;
    g.nG = p.gpus.empty() ? 1 : static_cast<int>(p.gpus.size());
    const int n[3] = {p.nx, p.ny, p.nz};
    for (int i = 0; i < p.rank; ++i) g.d[i] = n[i];
    if (isRealToComplex(p.type) || isComplexToReal(p.type)) g.d[p.rank - 1] = n[p.rank - 1] / 2 + 1;
    g.elem = static_cast<int64_t>(complexElementSize(p.type));
    g.batch = p.batch;
    return g;
}

// Bytes an advanced single-device plan's data spans (both sides; descriptors are used in place).
int64_t advancedBytes(const CufftPlan &p) {
    const int n[3] = {p.nx, p.ny, p.nz};
    auto span = [&](const int64_t *embed, int64_t stride, int64_t dist, bool complexSide, bool halved) {
        int64_t last = 0, mult = 1;
        for (int d = p.rank - 1; d >= 0; --d) {
            int64_t ext = n[d];
            if (d == p.rank - 1 && halved) ext = n[d] / 2 + 1;
            last += (ext - 1) * mult;
            mult *= d ? embed[d] : 1;
        }
        const int64_t elems = (p.batch - 1) * dist + last * stride + 1;
        const int64_t c = static_cast<int64_t>(complexElementSize(p.type));
        return elems * (complexSide ? c : c / 2);
    };
    const bool r2c = isRealToComplex(p.type), c2r = isComplexToReal(p.type);
    return std::max(span(p.inembed, p.istride, p.idist, !r2c, c2r),
                    span(p.onembed, p.ostride, p.odist, !c2r, r2c));
}

// Bytes of GPU g's buffer: room for either split.
int64_t partBytes(const Geom &G, int g) {
    if (G.nG == 1) return G.total();
    int64_t s, c;
    if (G.batch > 1) { G.part(G.batch, g, s, c); return c * G.perBatch(); }
    G.part(G.d[0], g, s, c);
    const int64_t xBytes = c * G.d[1] * G.d[2] * G.elem;
    G.part(G.d[1], g, s, c);
    const int64_t yBytes = G.d[0] * c * G.d[2] * G.elem;
    return std::max(xBytes, yBytes);
}

// Natural-order bytes <-> a descriptor in `format`; toDesc: natural -> descriptor.
void transfer(const Geom &G, char *natural, const cudaXtDesc &x, int format, bool toDesc) {
    auto mv = [&](char *nat, char *dev, int64_t bytes) {
        if (toDesc) std::memcpy(dev, nat, static_cast<size_t>(bytes));
        else std::memcpy(nat, dev, static_cast<size_t>(bytes));
    };
    if (G.nG == 1) { mv(natural, static_cast<char *>(x.data[0]), G.total()); return; }
    for (int g = 0; g < G.nG; ++g) {
        char *dev = static_cast<char *>(x.data[g]);
        int64_t s, c;
        if (G.batch > 1) {
            G.part(G.batch, g, s, c);
            mv(natural + s * G.perBatch(), dev, c * G.perBatch());
        } else if (!shuffled(format)) {
            G.part(G.d[0], g, s, c);
            const int64_t row = G.d[1] * G.d[2] * G.elem;
            mv(natural + s * row, dev, c * row);
        } else {
            G.part(G.d[1], g, s, c);
            const int64_t inner = G.d[2] * G.elem;
            for (int64_t i = 0; i < G.d[0]; ++i)
                mv(natural + (i * G.d[1] + s) * inner, dev + i * c * inner, c * inner);
        }
    }
}

bool descriptorOk(const cudaLibXtDesc *d, const Geom &G) {
    if (!d || !d->descriptor || d->library != LIB_FORMAT_CUFFT || !knownFormat(d->subFormat)) return false;
    if (d->descriptor->nGPUs != G.nG) return false;
    for (int g = 0; g < G.nG; ++g)
        if (!d->descriptor->data[g] || static_cast<int64_t>(d->descriptor->size[g]) < partBytes(G, g)) return false;
    return true;
}

bool descriptorOkFor(const cudaLibXtDesc *d, const CufftPlan &p) {
    if (p.advanced) {
        return d && d->descriptor && d->library == LIB_FORMAT_CUFFT && d->descriptor->nGPUs == 1 &&
               d->descriptor->data[0] && static_cast<int64_t>(d->descriptor->size[0]) >= advancedBytes(p);
    }
    return descriptorOk(d, geomOf(p));
}

cufftResult_t lookupMade(cufftHandle plan, CufftPlan &p) {
    if (!lookupPlan(plan, p) || p.rank == 0) return CUFFT_INVALID_PLAN;
    return CUFFT_SUCCESS;
}

cufftResult_t execDescriptorTyped(cufftHandle plan, cudaLibXtDesc *in, cudaLibXtDesc *out,
                                  int direction, cufftType_t want) {
    CufftPlan p;
    if (lookupMade(plan, p) != CUFFT_SUCCESS) return CUFFT_INVALID_PLAN;
    if (p.type != want) return CUFFT_INVALID_TYPE;
    return runDescriptors(p, in, out, direction);
}

}  // namespace

namespace vgre_cufft {

cufftResult_t runDescriptors(const CufftPlan &p, cudaLibXtDesc *in, cudaLibXtDesc *out, int direction) {
    if (p.type == CUFFT_DCT2 || p.type == CUFFT_DCT3) return CUFFT_INVALID_TYPE;
    if (!descriptorOkFor(in, p) || !descriptorOkFor(out, p)) return CUFFT_INVALID_VALUE;
    if (p.advanced)   // one device: the plan's own layout over the buffers
        return runPlan(p, in->descriptor->data[0], out->descriptor->data[0], direction);
    const Geom G = geomOf(p);
    std::vector<char> buf(static_cast<size_t>(G.total()));
    transfer(G, buf.data(), *in->descriptor, in->subFormat, false);
    // in place: the basic layout's padded real rows are the descriptor rows
    cufftResult_t st = runPlan(p, buf.data(), buf.data(), direction);
    if (st != CUFFT_SUCCESS) return st;
    int format = in->subFormat;
    if (G.nG > 1 && G.batch == 1) {
        // a single multi-GPU transform turns natural order into the y split and back
        const bool inPlace = in == out;
        format = shuffled(in->subFormat)
                     ? (inPlace ? CUFFT_XT_FORMAT_INPLACE : CUFFT_XT_FORMAT_INPUT)
                     : (inPlace ? CUFFT_XT_FORMAT_INPLACE_SHUFFLED : CUFFT_XT_FORMAT_OUTPUT);
    }
    out->subFormat = format;
    transfer(G, buf.data(), *out->descriptor, format, true);
    return CUFFT_SUCCESS;
}

}  // namespace vgre_cufft

extern "C" {

cufftResult_t cufftXtSetGPUs(cufftHandle handle, int nGPUs, int *whichGPUs) {
  VGRE_HOST_ARGS(whichGPUs);
    if (!whichGPUs || nGPUs < 2 || nGPUs > 16) return CUFFT_INVALID_VALUE;
    int count = 0;
    if (vgre::api::CUDAInterceptor::instance().getDeviceCount(&count) != vgre::api::cudaSuccess)
        return CUFFT_INTERNAL_ERROR;
    std::vector<int> gpus(whichGPUs, whichGPUs + nGPUs);
    for (int i = 0; i < nGPUs; ++i) {
        if (gpus[i] < 0 || gpus[i] >= count) return CUFFT_INVALID_DEVICE;
        for (int j = 0; j < i; ++j)
            if (gpus[j] == gpus[i]) return CUFFT_INVALID_DEVICE;
    }
    std::lock_guard<std::mutex> lk(g_planMutex);
    auto it = g_plans.find(handle);
    if (it == g_plans.end()) return CUFFT_INVALID_PLAN;
    if (it->second.rank != 0) return CUFFT_INVALID_PLAN;   // after cufftCreate, before cufftMakePlan*
    it->second.gpus = gpus;
    return CUFFT_SUCCESS;
}

// The data is device memory (cudaMalloc on each GPU of the plan), as in CUDA: kernels may use
// it, and on a GPU tier it stays resident like any other allocation. The descriptors
// themselves are host memory.
cufftResult_t cufftXtMalloc(cufftHandle plan, cudaLibXtDesc **descriptor, cufftXtSubFormat_t format) {
  VGRE_LIBRARY_CALL(vgre_fft::streamOf(plan), CUFFT_INTERNAL_ERROR, cufftXtMalloc, plan, descriptor, format);
  VGRE_HOST_ACCESS();
    if (!descriptor) return CUFFT_INVALID_VALUE;
    CufftPlan p;
    if (lookupMade(plan, p) != CUFFT_SUCCESS) return CUFFT_INVALID_PLAN;
    if (p.type == CUFFT_DCT2 || p.type == CUFFT_DCT3) return CUFFT_INVALID_TYPE;
    if (!knownFormat(format)) return CUFFT_INVALID_VALUE;
    const Geom G = geomOf(p);

    auto &cuda = vgre::api::CUDAInterceptor::instance();
    int current = 0;
    if (cuda.getDevice(&current) != vgre::api::cudaSuccess) return CUFFT_INTERNAL_ERROR;
    auto *lib = static_cast<cudaLibXtDesc *>(std::calloc(1, sizeof(cudaLibXtDesc)));
    auto *x = static_cast<cudaXtDesc *>(std::calloc(1, sizeof(cudaXtDesc)));
    if (!lib || !x) { std::free(lib); std::free(x); return CUFFT_ALLOC_FAILED; }
    x->version = CUDA_XT_DESCRIPTOR_VERSION;
    x->nGPUs = G.nG;
    cufftResult_t st = CUFFT_SUCCESS;
    for (int g = 0; g < G.nG && st == CUFFT_SUCCESS; ++g) {
        const int dev = p.gpus.empty() ? current : p.gpus[g];
        const int64_t bytes = p.advanced ? advancedBytes(p) : partBytes(G, g);
        void *buf = nullptr;
        if (cuda.setDevice(dev) != vgre::api::cudaSuccess ||
            cuda.malloc(&buf, static_cast<size_t>(bytes)) != vgre::api::cudaSuccess || !buf) {
            st = CUFFT_ALLOC_FAILED;
            break;
        }
        x->GPUs[g] = dev;
        x->data[g] = buf;
        x->size[g] = static_cast<size_t>(bytes);
    }
    cuda.setDevice(current);
    if (st != CUFFT_SUCCESS) {
        for (int g = 0; g < G.nG; ++g)
            if (x->data[g]) cuda.free(x->data[g]);
        std::free(x);
        std::free(lib);
        return st;
    }
    lib->version = CUDA_XT_DESCRIPTOR_VERSION;
    lib->descriptor = x;
    lib->library = LIB_FORMAT_CUFFT;
    lib->subFormat = format;
    lib->libDescriptor = nullptr;
    *descriptor = lib;
    return CUFFT_SUCCESS;
}

cufftResult_t cufftXtFree(cudaLibXtDesc *descriptor) {
  VGRE_XT_OPERANDS(vgre_xt::desc(descriptor));
    if (!descriptor || !descriptor->descriptor) return CUFFT_INVALID_VALUE;
    cudaXtDesc *x = descriptor->descriptor;
    const int n = std::min(std::max(x->nGPUs, 0), MAX_CUDA_DESCRIPTOR_GPUS);
    for (int g = 0; g < n; ++g)
        if (x->data[g]) vgre::api::CUDAInterceptor::instance().free(x->data[g]);
    std::free(x);
    std::free(descriptor);
    return CUFFT_SUCCESS;
}

cufftResult_t cufftXtMemcpy(cufftHandle plan, void *dstPointer, void *srcPointer, cufftXtCopyType_t type) {
  VGRE_LIBRARY_TURN(vgre_fft::streamOf(plan), CUFFT_INTERNAL_ERROR);
  VGRE_XT_OPERANDS(vgre_xt::copyDst(type, dstPointer), vgre_xt::copySrc(type, srcPointer));
    if (!dstPointer || !srcPointer) return CUFFT_INVALID_VALUE;
    CufftPlan p;
    if (lookupMade(plan, p) != CUFFT_SUCCESS) return CUFFT_INVALID_PLAN;
    const Geom G = geomOf(p);
    auto *dst = static_cast<cudaLibXtDesc *>(dstPointer);
    auto *src = static_cast<cudaLibXtDesc *>(srcPointer);
    if (p.advanced) {   // one buffer each, copied whole
        const int64_t bytes = advancedBytes(p);
        switch (type) {
        case CUFFT_COPY_HOST_TO_DEVICE:
            if (!descriptorOkFor(dst, p)) return CUFFT_INVALID_VALUE;
            std::memcpy(dst->descriptor->data[0], srcPointer, static_cast<size_t>(bytes));
            return CUFFT_SUCCESS;
        case CUFFT_COPY_DEVICE_TO_HOST:
            if (!descriptorOkFor(src, p)) return CUFFT_INVALID_VALUE;
            std::memcpy(dstPointer, src->descriptor->data[0], static_cast<size_t>(bytes));
            return CUFFT_SUCCESS;
        case CUFFT_COPY_DEVICE_TO_DEVICE:
            if (!descriptorOkFor(dst, p) || !descriptorOkFor(src, p)) return CUFFT_INVALID_VALUE;
            std::memmove(dst->descriptor->data[0], src->descriptor->data[0], static_cast<size_t>(bytes));
            return CUFFT_SUCCESS;
        default:
            return CUFFT_INVALID_VALUE;
        }
    }
    switch (type) {
    case CUFFT_COPY_HOST_TO_DEVICE:
        if (!descriptorOk(dst, G)) return CUFFT_INVALID_VALUE;
        transfer(G, static_cast<char *>(srcPointer), *dst->descriptor, dst->subFormat, true);
        return CUFFT_SUCCESS;
    case CUFFT_COPY_DEVICE_TO_HOST:
        if (!descriptorOk(src, G)) return CUFFT_INVALID_VALUE;
        transfer(G, static_cast<char *>(dstPointer), *src->descriptor, src->subFormat, false);
        return CUFFT_SUCCESS;
    case CUFFT_COPY_DEVICE_TO_DEVICE: {
        if (!descriptorOk(dst, G) || !descriptorOk(src, G)) return CUFFT_INVALID_VALUE;
        std::vector<char> buf(static_cast<size_t>(G.total()));
        transfer(G, buf.data(), *src->descriptor, src->subFormat, false);
        transfer(G, buf.data(), *dst->descriptor, dst->subFormat, true);
        return CUFFT_SUCCESS;
    }
    default:
        return CUFFT_INVALID_VALUE;
    }
}

cufftResult_t cufftXtSetWorkArea(cufftHandle plan, void **workArea) {
  VGRE_HOST_ACCESS();
    if (!workArea) return CUFFT_INVALID_VALUE;
    std::lock_guard<std::mutex> lk(g_planMutex);
    auto it = g_plans.find(plan);
    if (it == g_plans.end()) return CUFFT_INVALID_PLAN;
    const size_t n = it->second.gpus.empty() ? 1 : it->second.gpus.size();
    it->second.workAreas.assign(workArea, workArea + n);
    return CUFFT_SUCCESS;
}

// The transforms run in host temporaries, so every plan can do with no work area: MINIMAL
// sets the reported size to 0; PERFORMANCE keeps it. USER is reserved in cuFFT.
cufftResult_t cufftXtSetWorkAreaPolicy(cufftHandle plan, cufftXtWorkAreaPolicy policy, size_t *workSize) {
  VGRE_HOST_ARGS(workSize);
    std::lock_guard<std::mutex> lk(g_planMutex);
    auto it = g_plans.find(plan);
    if (it == g_plans.end()) return CUFFT_INVALID_PLAN;
    switch (policy) {
    case CUFFT_WORKAREA_MINIMAL:
        it->second.minimalWorkArea = true;
        it->second.workSize = 0;
        return CUFFT_SUCCESS;
    case CUFFT_WORKAREA_PERFORMANCE:
        return CUFFT_SUCCESS;
    case CUFFT_WORKAREA_USER:
        return CUFFT_NOT_SUPPORTED;
    default:
        return CUFFT_INVALID_VALUE;
    }
}

cufftResult_t cufftXtExecDescriptor(cufftHandle plan, cudaLibXtDesc *input, cudaLibXtDesc *output, int direction) {
  VGRE_LIBRARY_TURN(vgre_fft::streamOf(plan), CUFFT_INTERNAL_ERROR);
  VGRE_XT_OPERANDS(vgre_xt::desc(input), vgre_xt::desc(output));
    CufftPlan p;
    if (lookupMade(plan, p) != CUFFT_SUCCESS) return CUFFT_INVALID_PLAN;
    return runDescriptors(p, input, output, direction);
}

cufftResult_t cufftXtExecDescriptorC2C(cufftHandle plan, cudaLibXtDesc *input, cudaLibXtDesc *output, int direction) {
  VGRE_LIBRARY_TURN(vgre_fft::streamOf(plan), CUFFT_INTERNAL_ERROR);
  VGRE_XT_OPERANDS(vgre_xt::desc(input), vgre_xt::desc(output));
    return execDescriptorTyped(plan, input, output, direction, CUFFT_C2C);
}

cufftResult_t cufftXtExecDescriptorZ2Z(cufftHandle plan, cudaLibXtDesc *input, cudaLibXtDesc *output, int direction) {
  VGRE_LIBRARY_TURN(vgre_fft::streamOf(plan), CUFFT_INTERNAL_ERROR);
  VGRE_XT_OPERANDS(vgre_xt::desc(input), vgre_xt::desc(output));
    return execDescriptorTyped(plan, input, output, direction, CUFFT_Z2Z);
}

cufftResult_t cufftXtExecDescriptorR2C(cufftHandle plan, cudaLibXtDesc *input, cudaLibXtDesc *output) {
  VGRE_LIBRARY_TURN(vgre_fft::streamOf(plan), CUFFT_INTERNAL_ERROR);
  VGRE_XT_OPERANDS(vgre_xt::desc(input), vgre_xt::desc(output));
    return execDescriptorTyped(plan, input, output, CUFFT_FORWARD, CUFFT_R2C);
}

cufftResult_t cufftXtExecDescriptorC2R(cufftHandle plan, cudaLibXtDesc *input, cudaLibXtDesc *output) {
  VGRE_LIBRARY_TURN(vgre_fft::streamOf(plan), CUFFT_INTERNAL_ERROR);
  VGRE_XT_OPERANDS(vgre_xt::desc(input), vgre_xt::desc(output));
    return execDescriptorTyped(plan, input, output, CUFFT_INVERSE, CUFFT_C2R);
}

cufftResult_t cufftXtExecDescriptorD2Z(cufftHandle plan, cudaLibXtDesc *input, cudaLibXtDesc *output) {
  VGRE_LIBRARY_TURN(vgre_fft::streamOf(plan), CUFFT_INTERNAL_ERROR);
  VGRE_XT_OPERANDS(vgre_xt::desc(input), vgre_xt::desc(output));
    return execDescriptorTyped(plan, input, output, CUFFT_FORWARD, CUFFT_D2Z);
}

cufftResult_t cufftXtExecDescriptorZ2D(cufftHandle plan, cudaLibXtDesc *input, cudaLibXtDesc *output) {
  VGRE_LIBRARY_TURN(vgre_fft::streamOf(plan), CUFFT_INTERNAL_ERROR);
  VGRE_XT_OPERANDS(vgre_xt::desc(input), vgre_xt::desc(output));
    return execDescriptorTyped(plan, input, output, CUFFT_INVERSE, CUFFT_Z2D);
}

// CUFFT_QUERY_1D_FACTORS describes a single 1-d multi-GPU plan, which is not implemented
// (cufftMakePlan* refuses it), so no plan has factors to report.
cufftResult_t cufftXtQueryPlan(cufftHandle plan, void *queryStruct, cufftXtQueryType queryType) {
  VGRE_HOST_ACCESS();
    if (!queryStruct || queryType != CUFFT_QUERY_1D_FACTORS) return CUFFT_INVALID_VALUE;
    CufftPlan p;
    if (!lookupPlan(plan, p)) return CUFFT_INVALID_PLAN;
    return CUFFT_INVALID_PLAN;
}

cufftResult_t cufftXtMakePlanMany(cufftHandle plan, int rank, long long int *n,
                                  long long int *inembed, long long int istride,
                                  long long int idist, int inputtype,
                                  long long int *onembed, long long int ostride,
                                  long long int odist, int outputtype,
                                  long long int batch, size_t *workSize,
                                  int executiontype) {
  VGRE_HOST_ARGS(n, inembed, onembed, workSize);
    cufftType_t t;
    if (!xtType(inputtype, outputtype, executiontype, t)) return CUFFT_INVALID_TYPE;
    return cufftMakePlanMany64(plan, rank, n, inembed, istride, idist, onembed, ostride, odist,
                               t, batch, workSize);
}

cufftResult_t cufftXtGetSizeMany(cufftHandle plan, int rank, long long int *n,
                                 long long int *inembed, long long int istride,
                                 long long int idist, int inputtype,
                                 long long int *onembed, long long int ostride,
                                 long long int odist, int outputtype,
                                 long long int batch, size_t *workSize,
                                 int executiontype) {
  VGRE_HOST_ARGS(n, inembed, onembed, workSize);
    cufftType_t t;
    if (!xtType(inputtype, outputtype, executiontype, t)) return CUFFT_INVALID_TYPE;
    return cufftGetSizeMany64(plan, rank, n, inembed, istride, idist, onembed, ostride, odist,
                              t, batch, workSize);
}

// Callbacks are device functions (legacy callbacks: pointers taken with
// cudaMemcpyFromSymbol; LTO callbacks: fatbins linked by nvJitLink), which the CPU runtime has
// no code for: every set call fails with CUFFT_NOT_SUPPORTED and the plan runs as made.
cufftResult_t cufftXtSetCallback(cufftHandle plan, void **callbackRoutine,
                                 cufftXtCallbackType_t cbType, void **callerInfo) {
  VGRE_HOST_ACCESS();
    (void)callbackRoutine;
    (void)callerInfo;
    CufftPlan p;
    if (!lookupPlan(plan, p)) return CUFFT_INVALID_PLAN;
    if (cbType < CUFFT_CB_LD_COMPLEX || cbType >= CUFFT_CB_UNDEFINED) return CUFFT_INVALID_VALUE;
    return CUFFT_NOT_SUPPORTED;
}

cufftResult_t cufftXtClearCallback(cufftHandle plan, cufftXtCallbackType_t cbType) {
  VGRE_HOST_ARGS();
    CufftPlan p;
    if (!lookupPlan(plan, p)) return CUFFT_INVALID_PLAN;
    if (cbType < CUFFT_CB_LD_COMPLEX || cbType >= CUFFT_CB_UNDEFINED) return CUFFT_INVALID_VALUE;
    return CUFFT_SUCCESS;   // none can be set
}

cufftResult_t cufftXtSetCallbackSharedSize(cufftHandle plan, cufftXtCallbackType_t cbType, size_t sharedSize) {
  VGRE_HOST_ARGS();
    (void)sharedSize;
    CufftPlan p;
    if (!lookupPlan(plan, p)) return CUFFT_INVALID_PLAN;
    if (cbType < CUFFT_CB_LD_COMPLEX || cbType >= CUFFT_CB_UNDEFINED) return CUFFT_INVALID_VALUE;
    return CUFFT_NOT_SUPPORTED;
}

cufftResult_t cufftXtSetJITCallback(cufftHandle plan, const char *lto_callback_symbol_name,
                                    const void *lto_callback_fatbin, size_t lto_callback_fatbin_size,
                                    cufftXtCallbackType_t type, void **caller_info) {
  VGRE_HOST_ACCESS();
    (void)lto_callback_symbol_name;
    (void)lto_callback_fatbin;
    (void)lto_callback_fatbin_size;
    (void)caller_info;
    CufftPlan p;
    if (!lookupPlan(plan, p)) return CUFFT_INVALID_PLAN;
    if (type < CUFFT_CB_LD_COMPLEX || type >= CUFFT_CB_UNDEFINED) return CUFFT_INVALID_VALUE;
    return CUFFT_NOT_SUPPORTED;
}

} // extern "C"
