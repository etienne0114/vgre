// Fused HLO regions on the Vulkan compute tier (see include/vgre/xla/fusion_gpu.h).
#include "vgre/xla/fusion_gpu.h"

#include "vgre/compiler/frontend/vulkan_kernel.h"
#include "vgre/core/tier_chooser.h"

#include <atomic>
#include <chrono>
#include <climits>
#include <cstdlib>
#include <map>
#include <mutex>
#include <unordered_map>
#include <utility>

namespace vgre {
namespace xla {
namespace fusion_gpu {
namespace {

namespace fe = vgre::compiler::frontend;

// VGRE's own exp / tanh / erf / log and round-half-away-from-zero, line for line the
// evaluator's (hlo_evaluator.cpp detail::vexp, vtanh, verf, vlog; std::round): the same
// constants, the same operations in the same order. Exact-math SPIR-V keeps every
// operation an IEEE operation, so each thread computes the CPU's bits.
const char* kHelpers = R"CUDA(
__device__ float vgre_exp(float x) {
    float xc = x > -104.0f ? x : -104.0f;
    xc = xc < 88.8f ? xc : 88.8f;
    int ni = (int)rintf(1.44269504088896341f * xc);
    float n = (float)ni;
    float r = xc - 0.693359375f * n;
    r = r - -2.12194440e-4f * n;
    float p = 1.9875691500e-4f;
    p = p * r + 1.3981999507e-3f;
    p = p * r + 8.3334519073e-3f;
    p = p * r + 4.1665795894e-2f;
    p = p * r + 1.6666665459e-1f;
    p = p * r + 5.0000001201e-1f;
    float y = p * (r * r) + r + 1.0f;
    int n1 = ni >> 1;
    int n2 = ni - n1;
    y = y * __uint_as_float((unsigned int)(n1 + 127) << 23) * __uint_as_float((unsigned int)(n2 + 127) << 23);
    return x != x ? x + x : y;
}
__device__ float vgre_tanh(float x) {
    float z = x * x;
    float p = -5.70498872745e-3f;
    p = p * z + 2.06390887954e-2f;
    p = p * z + -5.37397155531e-2f;
    p = p * z + 1.33314422036e-1f;
    p = p * z + -3.33332819422e-1f;
    float small = x * z * p + x;
    float ax = __uint_as_float(__float_as_uint(x) & 0x7FFFFFFFu);
    float e = vgre_exp(ax + ax);
    float big = 1.0f - 2.0f / (e + 1.0f);
    return __uint_as_float(__float_as_uint(ax < 0.625f ? small : big) | (__float_as_uint(x) & 0x80000000u));
}
__device__ float vgre_erf(float x) {
    float t = x * x;
    float s = 7.853861353153693e-5f;
    s = s * t + -8.010193625184903e-4f;
    s = s * t + 5.188327685732524e-3f;
    s = s * t + -2.685381193529856e-2f;
    s = s * t + 1.128358514861418e-1f;
    s = s * t + -3.761262582423300e-1f;
    s = s * t + 1.283791657267100e-1f;
    float small = s * x + x;
    float ax = __uint_as_float(__float_as_uint(x) & 0x7FFFFFFFu);
    float u = ax - 1.375f;
    float m = -2.894669306e-04f;
    m = m * u + 3.477964201e-04f;
    m = m * u + 1.554397400e-03f;
    m = m * u + -4.270379432e-03f;
    m = m * u + -1.413675956e-03f;
    m = m * u + 2.216300555e-02f;
    m = m * u + -3.060657717e-02f;
    m = m * u + -3.050076589e-02f;
    m = m * u + 1.579377353e-01f;
    m = m * u + -2.342446893e-01f;
    m = m * u + 1.703597754e-01f;
    m = m * u + 9.481700659e-01f;
    float c = 4.0f < ax ? 4.0f : ax;
    c = 2.0f > c ? 2.0f : c;
    float q = 1.0f / c;
    float z = vgre_exp(-(c * c));
    float y = q * q;
    float r = -1.047766399936249e1f;
    r = r * y + 1.297719955372516e1f;
    r = r * y + -7.495518717768503e0f;
    r = r * y + 2.921019019210786e0f;
    r = r * y + -1.015265279202700e0f;
    r = r * y + 4.218463358204948e-1f;
    r = r * y + -2.820767439740514e-1f;
    r = r * y + 5.641895067754075e-1f;
    float big = 1.0f - z * q * r;
    float v = ax < 2.0f ? m : big;
    float w = __uint_as_float(__float_as_uint(ax < 0.75f ? small : v) | (__float_as_uint(x) & 0x80000000u));
    return x != x ? x + x : w;
}
__device__ float vgre_log(float x) {
    int sub = x < 1.17549435e-38f ? 1 : 0;
    float xs = sub != 0 ? 8388608.0f * x : x;
    unsigned int b = __float_as_uint(xs);
    int e = (int)(b >> 23) - (sub != 0 ? 126 + 23 : 126);
    float m = __uint_as_float((b & 0x007FFFFFu) | 0x3F000000u);
    int lo = m < 0.707106781186547524f ? 1 : 0;
    e = lo != 0 ? e - 1 : e;
    m = lo != 0 ? m + m - 1.0f : m + 0.0f - 1.0f;
    float z = m * m;
    float y = 7.0376836292e-2f;
    y = y * m + -1.1514610310e-1f;
    y = y * m + 1.1676998740e-1f;
    y = y * m + -1.2420140846e-1f;
    y = y * m + 1.4249322787e-1f;
    y = y * m + -1.6668057665e-1f;
    y = y * m + 2.0000714765e-1f;
    y = y * m + -2.4999993993e-1f;
    y = y * m + 3.3333331174e-1f;
    y = y * m * z;
    float fe = (float)e;
    y = y + -2.12194440e-4f * fe;
    y = y - 0.5f * z;
    float r = m + y;
    r = r + 0.693359375f * fe;
    if (x != x || !(x >= 0.0f)) return __uint_as_float(0x7FC00000u);
    if (x == 0.0f) return __uint_as_float(0xFF800000u);
    if (x == __uint_as_float(0x7F800000u)) return x;
    return r;
}
// sign as the CPU's (float)((a > 0) - (a < 0)): ±1 with a's sign, +0 for ±0 and NaN. Built
// from a's own bits and an integer mask, never a select between float constants: Mesa
// (ANV, lavapipe) matches selects of -1.0 / 0.0 by value and rewrites them to -(float)c,
// which is -0 where +0 is due, signed-zero-preserving execution mode or not.
__device__ float vgre_sign(float a) {
    unsigned int one = (__float_as_uint(a) & 0x80000000u) | 0x3F800000u;
    unsigned int m = (a > 0.0f || a < 0.0f) ? 0xFFFFFFFFu : 0u;
    return __uint_as_float(one & m);
}
__device__ float vgre_round(float a) {
    float t = truncf(a);
    float d = a - t;
    return d >= 0.5f ? t + 1.0f : (d <= -0.5f ? t - 1.0f : t);
}
)CUDA";

std::string v(int j) { return "v" + std::to_string(j); }

std::atomic<uint64_t> gRegionsRun{0};

// One launch at a time: VulkanKernel launches share the device's queue.
std::mutex& launchMutex() { static std::mutex m; return m; }

int bucketOf(int64_t elements) {
    int b = 0;
    while ((int64_t(1) << b) < elements && b < 62) ++b;
    return b;
}

}  // namespace

std::string kernelSource(const std::vector<fusion_jit::Node>& nodes, int numInputs,
                         const std::vector<InputMap>* maps, std::string* why) {
    auto fail = [&](const std::string& m) { if (why) *why = m; return std::string(); };
    if (nodes.empty() || nodes.back().isInput) return fail("the result is not a computed value");
    std::vector<int> scalar((size_t)numInputs, -1);
    for (const auto& n : nodes)
        if (n.isInput) {
            if (n.input < 0 || n.input >= numInputs) return fail("input index out of range");
            scalar[(size_t)n.input] = n.scalar ? 1 : 0;
        }
    if (maps && (int)maps->size() != numInputs) return fail("one map per input");
    std::string params, body;
    for (int k = 0; k < numInputs; ++k) {
        const std::string ks = std::to_string(k);
        if (scalar[(size_t)k] < 0) return fail("an input is never read");
        if (scalar[(size_t)k]) { params += "float s" + ks + ", "; continue; }
        params += "const float* a" + ks + ", ";
        const InputMap* m = maps ? &(*maps)[(size_t)k] : nullptr;
        if (!m || m->dims.empty()) continue;
        // a mapped input: its index from the element's coordinates (row-major odometer
        // digits of i, innermost first), every product and sum within 32 bits (run()
        // checks the sizes)
        if (m->coef.size() != m->dims.size()) return fail("a map needs one coefficient per dimension");
        params += "int o" + ks + ", ";
        body += "        int x" + ks + " = o" + ks + ";\n        int r" + ks + " = i;\n";
        for (size_t d = m->dims.size(); d-- > 0;) {
            const int64_t dim = m->dims[d], coef = m->coef[d];
            if (dim <= 0 || dim > INT32_MAX || coef < INT32_MIN || coef > INT32_MAX) return fail("a map dimension exceeds 32 bits");
            if (d == 0) {   // (the outermost coordinate is what remains)
                if (coef != 0) body += "        x" + ks + " += r" + ks + " * " + std::to_string(coef) + ";\n";
                break;
            }
            if (coef != 0)
                body += "        x" + ks + " += (r" + ks + " % " + std::to_string(dim) + ") * " + std::to_string(coef) + ";\n";
            body += "        r" + ks + " = r" + ks + " / " + std::to_string(dim) + ";\n";
        }
    }
    for (size_t j = 0; j < nodes.size(); ++j) {
        const fusion_jit::Node& n = nodes[j];
        std::string e;
        if (n.isInput) {
            const std::string ks = std::to_string(n.input);
            const bool mapped = maps && !(*maps)[(size_t)n.input].dims.empty();
            e = n.scalar ? "s" + ks : "a" + ks + (mapped ? "[x" + ks + "]" : "[i]");
        } else {
            for (int k = 0; k < n.numOperands; ++k)
                if (n.operands[k] < 0 || n.operands[k] >= (int)j) return fail("operands must precede their node");
            const std::string a = n.numOperands > 0 ? v(n.operands[0]) : "";
            const std::string b = n.numOperands > 1 ? v(n.operands[1]) : "";
            const std::string c = n.numOperands > 2 ? v(n.operands[2]) : "";
            switch (n.op) {
                case HloOp::Add: e = a + " + " + b; break;
                case HloOp::Subtract: e = a + " - " + b; break;
                case HloOp::Multiply: e = a + " * " + b; break;
                case HloOp::Divide: e = a + " / " + b; break;
                case HloOp::Maximum: e = a + " > " + b + " ? " + a + " : " + b; break;
                case HloOp::Minimum: e = a + " < " + b + " ? " + a + " : " + b; break;
                case HloOp::And: e = "(" + a + " != 0.0f && " + b + " != 0.0f) ? 1.0f : 0.0f"; break;
                case HloOp::Or: e = "(" + a + " != 0.0f || " + b + " != 0.0f) ? 1.0f : 0.0f"; break;
                case HloOp::Xor: e = "((" + a + " != 0.0f) != (" + b + " != 0.0f)) ? 1.0f : 0.0f"; break;
                case HloOp::Compare: {
                    static const char* ops[] = {"==", "!=", "<", "<=", ">", ">="};
                    e = "(" + a + " " + ops[(int)n.dir] + " " + b + ") ? 1.0f : 0.0f";
                    break;
                }
                case HloOp::Select: e = a + " != 0.0f ? " + b + " : " + c; break;
                case HloOp::Negate: e = "-" + a; break;
                case HloOp::Exp: e = "vgre_exp(" + a + ")"; break;
                case HloOp::Log: e = "vgre_log(" + a + ")"; break;
                case HloOp::Tanh: e = "vgre_tanh(" + a + ")"; break;
                case HloOp::Erf: e = "vgre_erf(" + a + ")"; break;
                case HloOp::Logistic: e = "1.0f / (1.0f + vgre_exp(-" + a + "))"; break;
                case HloOp::Abs: e = "fabsf(" + a + ")"; break;
                case HloOp::Sqrt: e = "sqrtf(" + a + ")"; break;
                case HloOp::Rsqrt: e = "1.0f / sqrtf(" + a + ")"; break;
                case HloOp::Sign:   // vgre_sign: integer masks (see there)
                    e = "vgre_sign(" + a + ")";
                    break;
                case HloOp::Floor: e = "floorf(" + a + ")"; break;
                case HloOp::Ceil: e = "ceilf(" + a + ")"; break;
                case HloOp::RoundNearestEven: e = "rintf(" + a + ")"; break;
                case HloOp::RoundNearestAfz: e = "vgre_round(" + a + ")"; break;
                case HloOp::Not: e = a + " != 0.0f ? 0.0f : 1.0f"; break;
                case HloOp::IsFinite:
                    e = "(__float_as_uint(" + a + ") & 0x7F800000u) != 0x7F800000u ? 1.0f : 0.0f";
                    break;
                default:
                    return fail("an operation Vulkan does not compute exactly (pow, fmod, erfc, erfinv, sin, cos)");
            }
        }
        body += "        float " + v((int)j) + " = " + e + ";\n";
    }
    return std::string(kHelpers) +
           "__global__ void vgre_region(" + params + "float* out, int n) {\n"
           "    int stride = gridDim.x * blockDim.x;\n"
           "    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {\n" +
           body +
           "        out[i] = " + v((int)nodes.size() - 1) + ";\n"
           "    }\n"
           "}\n";
}

namespace {

Mode vulkanMode() {
    const char* env = std::getenv("VGRE_EXEC_BACKEND");
    const std::string m = env ? env : "";
    if (m == "vulkan") return fe::VulkanKernel::deviceAvailable() ? Mode::Always : Mode::Off;
    if (m == "auto") return fe::VulkanKernel::deviceAvailable() ? Mode::Measured : Mode::Off;
    if (!m.empty()) return Mode::Off;   // an explicit CPU tier
    static const bool hardware = fe::VulkanKernel::deviceIsHardware();
    return hardware ? Mode::Measured : Mode::Off;
}

class VulkanRegion final : public Region {
public:
    VulkanRegion(std::string source, std::vector<char> scalar, std::vector<char> mapped)
        : source_(std::move(source)), scalar_(std::move(scalar)), mapped_(std::move(mapped)) {}

    bool chooseGpu(int64_t elements) override {
        const Mode m = vulkanMode();
        if (m == Mode::Off) return false;
        std::lock_guard<std::mutex> lock(mu_);
        if (compiled_ && !kernel_) return false;   // did not lower to exact SPIR-V
        if (m == Mode::Always) return true;
        return stats_[bucketOf(elements)].choose() == vgre::core::TierChooser::Gpu;
    }

    void recordCpu(int64_t elements, double ns) override {
        std::lock_guard<std::mutex> lock(mu_);
        stats_[bucketOf(elements)].record(vgre::core::TierChooser::Cpu, ns);
    }

    bool run(const float* const* inputs, const int64_t* inputElems, const int64_t* offsets, float* out,
             int64_t n, std::string* why) override {
        const auto t0 = std::chrono::steady_clock::now();
        auto finish = [&](bool ran) {
            const double ns = (double)std::chrono::duration_cast<std::chrono::nanoseconds>(
                                  std::chrono::steady_clock::now() - t0).count();
            std::lock_guard<std::mutex> lock(mu_);
            stats_[bucketOf(n)].record(vgre::core::TierChooser::Gpu, ns, !ran);
            if (ran) ++gRegionsRun;
            return ran;
        };
        if (n <= 0 || n > INT32_MAX) {
            if (why) *why = "the element count does not fit the kernel's 32-bit index";
            return finish(false);
        }
        bool lowered;
        {
            std::lock_guard<std::mutex> lock(mu_);
            if (!compiled_) {
                compiled_ = true;
                kernel_ = fe::VulkanKernel::compileSource(source_, "vgre_region", compileError_, /*exactMath=*/true);
            }
            lowered = kernel_ != nullptr;
            if (!lowered && why) *why = "the region did not lower to exact-math SPIR-V: " + compileError_;
        }
        if (!lowered) return finish(false);   // (finish takes mu_ itself)
        const size_t K = scalar_.size();
        std::vector<const float*> ptrs(K);
        std::vector<float> scalars(K);
        std::vector<int> offs(K);
        std::vector<void*> args;
        std::vector<std::pair<const void*, size_t>> ranges;
        for (size_t k = 0; k < K; ++k) {
            if (scalar_[k]) { scalars[k] = inputs[k][0]; args.push_back(&scalars[k]); continue; }
            if (inputElems[k] > INT32_MAX || (mapped_[k] && (offsets[k] < 0 || offsets[k] > INT32_MAX))) {
                if (why) *why = "an input does not fit the kernel's 32-bit index";
                return finish(false);
            }
            ptrs[k] = inputs[k];
            args.push_back(&ptrs[k]);
            if (mapped_[k]) { offs[k] = (int)offsets[k]; args.push_back(&offs[k]); }
            ranges.emplace_back(inputs[k], (size_t)inputElems[k] * sizeof(float));
        }
        float* outp = out;
        int count = (int)n;
        args.push_back(&outp);
        args.push_back(&count);
        ranges.emplace_back(out, (size_t)n * sizeof(float));
        // (an output written in place shares its input's allocation: both resolve to it)
        auto resolve = [&](const void* p, const void*& base, size_t& bytes) {
            const uintptr_t a = reinterpret_cast<uintptr_t>(p);
            for (const auto& r : ranges) {
                const uintptr_t lo = reinterpret_cast<uintptr_t>(r.first);
                if (a >= lo && a - lo < r.second) { base = r.first; bytes = r.second; return true; }
            }
            return false;
        };
        const unsigned TB = 256;
        const int64_t blocks = (n + TB - 1) / TB;
        const unsigned grid = (unsigned)(blocks < 65535 ? blocks : 65535);   // grid-stride beyond
        bool ran;
        {
            std::lock_guard<std::mutex> lock(launchMutex());
            ran = kernel_->launch(fe::Extent{grid, 1, 1}, fe::Extent{TB, 1, 1}, args.data(), (int)args.size(),
                                  resolve, why);
        }
        return finish(ran);
    }

private:
    const std::string source_;
    const std::vector<char> scalar_;   // per input
    const std::vector<char> mapped_;   // per input: read through an affine map (has an offset)
    std::mutex mu_;                    // compilation and the choosers
    bool compiled_ = false;
    std::unique_ptr<fe::VulkanKernel> kernel_;
    std::string compileError_;
    std::map<int, vgre::core::TierChooser> stats_;   // per size bucket
};

std::shared_ptr<Region> vulkanRegionFor(const std::vector<fusion_jit::Node>& nodes, int numInputs,
                                        const std::vector<InputMap>& maps) {
    if (vulkanMode() == Mode::Off) return nullptr;
    std::string source = kernelSource(nodes, numInputs, &maps);
    if (source.empty()) return nullptr;
    static std::mutex mu;
    static std::unordered_map<std::string, std::shared_ptr<Region>> cache;
    std::lock_guard<std::mutex> lock(mu);
    auto it = cache.find(source);
    if (it != cache.end()) return it->second;
    if (cache.size() >= 256) cache.clear();   // (a bounded cache: graphs built on the fly)
    std::vector<char> scalar((size_t)numInputs, 0);
    for (const auto& n : nodes)
        if (n.isInput) scalar[(size_t)n.input] = n.scalar ? 1 : 0;
    std::vector<char> mapped((size_t)numInputs, 0);
    for (int k = 0; k < numInputs; ++k) mapped[(size_t)k] = !scalar[(size_t)k] && !maps[(size_t)k].dims.empty();
    auto region = std::make_shared<VulkanRegion>(source, std::move(scalar), std::move(mapped));
    cache.emplace(std::move(source), region);
    return region;
}

// Registered before main(): builds that link this file run fused regions on Vulkan.
[[maybe_unused]] const bool kRegistered = [] {
    Provider p;
    p.mode = &vulkanMode;
    p.regionFor = &vulkanRegionFor;
    registerProvider(p);
    return true;
}();

}  // namespace

uint64_t regionsRun() { return gRegionsRun.load(); }

}  // namespace fusion_gpu
}  // namespace xla
}  // namespace vgre
