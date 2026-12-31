// PTX interpreter — see include/vgre/debug/ptx_interpreter.h.

#include "vgre/debug/ptx_interpreter.h"

#include "ptx_program.h"
#include "vgre/common/atomic_rmw.h"
#include "vgre/common/device_printf.h"
#include "vgre/compiler/cpu_cuda_intrinsics.h"   // __mul64hi / __umul64hi
#include "vgre/core/memory_manager.h"
#include "vgre/core/texture_manager.h"
#include "vgre/xla/half.h"                       // f16 / bf16 codecs

#include <algorithm>
#include <atomic>
#include <cfenv>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <thread>

#if defined(__linux__) || defined(__APPLE__)
#include <unistd.h>
#include <sys/mman.h>
#if defined(__APPLE__)
#include <mach/mach.h>
#include <mach/mach_vm.h>
#endif
#elif defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace vgre {
namespace debug {

namespace {

// Portable population count / count-leading-zeros over the low `bits` of v (no
// compiler builtins, so this stays correct on every toolchain the engine builds
// with). clz of 0 is the full width (matches PTX clz.b{32,64}).
int popcountBits(uint64_t v, int bits) {
    if (bits < 64) v &= (uint64_t(1) << bits) - 1;
    int c = 0; while (v) { v &= v - 1; ++c; } return c;
}
int clzBits(uint64_t v, int bits) {
    if (bits < 64) v &= (uint64_t(1) << bits) - 1;
    if (v == 0) return bits;
    int n = 0; uint64_t m = uint64_t(1) << (bits - 1);
    while (!(v & m)) { ++n; m >>= 1; } return n;
}
// Reverse the low `bits` bits of v (PTX brev.b{32,64}).
uint64_t brevBits(uint64_t v, int bits) {
    uint64_t r = 0;
    for (int i = 0; i < bits; ++i) { r = (r << 1) | (v & 1); v >>= 1; }
    return r;
}


float  asF32(uint64_t v) { float f; const uint32_t u = (uint32_t)v; std::memcpy(&f, &u, 4); return f; }
double asF64(uint64_t v) { double d; std::memcpy(&d, &v, 8); return d; }
uint64_t fromF32(float f)  { uint32_t u; std::memcpy(&u, &f, 4); return u; }
uint64_t fromF64(double d) { uint64_t u; std::memcpy(&u, &d, 8); return u; }

int64_t signExtend(uint64_t v, int bytes) {
    switch (bytes) {
        case 1: return (int8_t)v;
        case 2: return (int16_t)v;
        case 4: return (int32_t)v;
        default: return (int64_t)v;
    }
}
uint64_t zeroExtend(uint64_t v, int bytes) { return bytes >= 8 ? v : v & (((uint64_t)1 << (bytes * 8)) - 1); }
// An integer operand of type ty, widened to 64 bits the way its signedness says.
int64_t widened(uint64_t v, Ty ty) { return tySigned(ty) ? signExtend(v, tyBytes(ty)) : (int64_t)zeroExtend(v, tyBytes(ty)); }
// What a register holds after a write of type ty. A narrow signed value fills a 32-bit
// register, since a register can be wider than the instruction's type.
uint64_t registerValue(uint64_t v, Ty ty) {
    switch (ty) {
        case Ty::Pred: return v != 0;
        case Ty::S8: case Ty::S16: return (uint32_t)signExtend(v, tyBytes(ty));
        default: return zeroExtend(v, tyBytes(ty));
    }
}

double toDouble(uint64_t v, Ty ty) {
    switch (ty) {
        case Ty::F64: return asF64(v);
        case Ty::F16: return vgre::xla::f16_to_f32((uint16_t)v);
        case Ty::BF16: return vgre::xla::bf16_to_f32((uint16_t)v);
        default: return asF32(v);
    }
}
uint64_t fromDouble(double d, Ty ty) {
    switch (ty) {
        case Ty::F64: return fromF64(d);
        case Ty::F16: return vgre::xla::f32_to_f16((float)d);
        case Ty::BF16: return vgre::xla::f32_to_bf16((float)d);
        default: { volatile float f = (float)d; return fromF32(f); }   // in the rounding mode in force
    }
}

// The host's rounding mode, for the lifetime of the object: .rz / .rm / .rp operations.
class Rounding {
public:
    explicit Rounding(Rnd r) : old_(r == Rnd::None || r == Rnd::N ? -1 : std::fegetround()) {
        if (old_ != -1) std::fesetround(r == Rnd::Z ? FE_TOWARDZERO : r == Rnd::M ? FE_DOWNWARD : FE_UPWARD);
    }
    ~Rounding() { if (old_ != -1) std::fesetround(old_); }
private:
    int old_;
};

double flushed(double x, Ty ty) { return ty == Ty::F32 && x != 0 && std::fabs(x) < (double)FLT_MIN ? std::copysign(0.0, x) : x; }
double saturated(double x) { return x > 0 ? (x < 1 ? x : 1.0) : 0.0; }          // NaN → 0

// min / max as PTX has them: a NaN loses (or wins, with .NaN), and -0 is below +0.
double minMax(double a, double b, bool isMax, bool nanWins) {
    if (std::isnan(a) || std::isnan(b)) return nanWins || (std::isnan(a) && std::isnan(b)) ? NAN : std::isnan(a) ? b : a;
    if (a == b) return std::signbit(a) == isMax ? b : a;
    return (a < b) == isMax ? b : a;
}

bool compareFloats(Cmp c, double a, double b) {
    const bool nan = std::isnan(a) || std::isnan(b);
    switch (c) {
        case Cmp::Eq: return a == b;
        case Cmp::Ne: return !nan && a != b;
        case Cmp::Lt: return a < b;
        case Cmp::Le: return a <= b;
        case Cmp::Gt: return a > b;
        case Cmp::Ge: return a >= b;
        case Cmp::Equ: return nan || a == b;
        case Cmp::Neu: return nan || a != b;
        case Cmp::Ltu: return nan || a < b;
        case Cmp::Leu: return nan || a <= b;
        case Cmp::Gtu: return nan || a > b;
        case Cmp::Geu: return nan || a >= b;
        case Cmp::Num: return !nan;
        case Cmp::Nan: return nan;
    }
    return false;
}
template <typename T> bool compareInts(Cmp c, T a, T b) {
    switch (c) {
        case Cmp::Eq: case Cmp::Equ: return a == b;
        case Cmp::Ne: case Cmp::Neu: return a != b;
        case Cmp::Lt: case Cmp::Ltu: return a < b;
        case Cmp::Le: case Cmp::Leu: return a <= b;
        case Cmp::Gt: case Cmp::Gtu: return a > b;
        default: return a >= b;
    }
}
bool combined(Bool op, bool a, bool b) { return op == Bool::And ? a && b : op == Bool::Or ? a || b : op == Bool::Xor ? a != b : a; }

// One read-modify-write on memory other threads may be changing; returns the old bits.
uint64_t readModifyWrite(void* p, const PtxOp& op, uint64_t v, uint64_t swap) {
    namespace at = vgre::common;
    const bool w8 = tyBytes(op.ty) == 8;
    if (tyFloat(op.ty) && op.rmw == Rmw::Add) return w8 ? fromF64(at::atomicAddF64(p, asF64(v))) : fromF32(at::atomicAddF32(p, asF32(v)));
    if ((op.rmw == Rmw::Min || op.rmw == Rmw::Max) && !tyFloat(op.ty)) {
        const bool lo = op.rmw == Rmw::Min;
        if (tySigned(op.ty))
            return w8 ? (uint64_t)(lo ? at::atomicMinS64(p, (int64_t)v) : at::atomicMaxS64(p, (int64_t)v))
                      : (uint64_t)(uint32_t)(lo ? at::atomicMinS32(p, (int32_t)v) : at::atomicMaxS32(p, (int32_t)v));
        return w8 ? (lo ? at::atomicMinU64(p, v) : at::atomicMaxU64(p, v))
                  : (lo ? at::atomicMinU32(p, (uint32_t)v) : at::atomicMaxU32(p, (uint32_t)v));
    }
    switch (op.rmw) {
        case Rmw::Add:  return w8 ? at::atomicAddU64(p, v) : at::atomicAddU32(p, (uint32_t)v);
        case Rmw::Exch: return w8 ? at::atomicExchU64(p, v) : at::atomicExchU32(p, (uint32_t)v);
        case Rmw::Cas:  return w8 ? at::atomicCasU64(p, v, swap) : at::atomicCasU32(p, (uint32_t)v, (uint32_t)swap);
        case Rmw::And:  return w8 ? at::atomicAndU64(p, v) : at::atomicAndU32(p, (uint32_t)v);
        case Rmw::Or:   return w8 ? at::atomicOrU64(p, v) : at::atomicOrU32(p, (uint32_t)v);
        case Rmw::Xor:  return w8 ? at::atomicXorU64(p, v) : at::atomicXorU32(p, (uint32_t)v);
        default: break;
    }
    // inc, dec (they wrap at v) and floating-point min / max: a compare-and-swap loop.
    uint64_t old = w8 ? at::atomicOrU64(p, 0) : at::atomicOrU32(p, 0);
    v = zeroExtend(v, w8 ? 8 : 4);
    while (true) {
        uint64_t now;
        if (op.rmw == Rmw::Inc) now = old >= v ? 0 : old + 1;
        else if (op.rmw == Rmw::Dec) now = old == 0 || old > v ? v : old - 1;
        else now = fromDouble(minMax(toDouble(old, op.ty), toDouble(v, op.ty), op.rmw == Rmw::Max, false), op.ty);
        const uint64_t seen = w8 ? at::atomicCasU64(p, old, now) : at::atomicCasU32(p, (uint32_t)old, (uint32_t)now);
        if (seen == old) return old;
        old = seen;
    }
}

// What multimem.ld_reduce makes of two devices' values, and multimem.red of a device's and the operand.
uint64_t reduced(uint64_t a, uint64_t b, const PtxOp& op) {
    const auto floats = [&op](uint64_t u, uint64_t v, Ty ty) {
        const double x = toDouble(u, ty), y = toDouble(v, ty);
        return fromDouble(op.rmw == Rmw::Add ? x + y : minMax(x, y, op.rmw == Rmw::Max, false), ty);
    };
    if (tyFloat(op.ty)) return floats(a, b, op.ty);
    if (const Ty half = tyHalf(op.ty); half != Ty::None)
        return floats((a >> 16) & 0xffff, (b >> 16) & 0xffff, half) << 16 | (floats(a & 0xffff, b & 0xffff, half) & 0xffff);
    switch (op.rmw) {
        case Rmw::And: return a & b;
        case Rmw::Or:  return a | b;
        case Rmw::Xor: return a ^ b;
        case Rmw::Add: return a + b;
        default: break;
    }
    const int size = tyBytes(op.ty);
    const bool less = tySigned(op.ty) ? (int64_t)signExtend(a, size) < (int64_t)signExtend(b, size) : zeroExtend(a, size) < zeroExtend(b, size);
    return less == (op.rmw == Rmw::Min) ? a : b;
}
// A 16-bit value is changed within its aligned word, a pair of them at once.
void reduceInPlace(void* p, const PtxOp& op, uint64_t v) {
    if (tyBytes(op.ty) != 2 && tyHalf(op.ty) == Ty::None) { (void)readModifyWrite(p, op, v, 0); return; }
    const uintptr_t at = (uintptr_t)p;
    void* const word = (void*)(at & ~(uintptr_t)3);
    const int shift = (int)(at & 3) * 8;
    const uint32_t mask = tyBytes(op.ty) == 2 ? 0xffffu : ~0u;
    uint32_t old = vgre::common::atomicOrU32(word, 0);
    while (true) {
        const uint32_t now = (uint32_t)reduced((old >> shift) & mask, v & mask, op) & mask;
        const uint32_t seen = vgre::common::atomicCasU32(word, old, (old & ~(mask << shift)) | (now << shift));
        if (seen == old) return;
        old = seen;
    }
}

// The fields of the packed 2 × 16-bit types.
uint64_t eachHalf(uint64_t a, uint64_t b, uint64_t c, uint64_t (*f)(uint64_t, uint64_t, uint64_t, const PtxOp&, Ty), const PtxOp& op, Ty half) {
    const uint64_t lo = f(a & 0xffff, b & 0xffff, c & 0xffff, op, half) & 0xffff;
    return lo | (f((a >> 16) & 0xffff, (b >> 16) & 0xffff, (c >> 16) & 0xffff, op, half) & 0xffff) << 16;
}

uint64_t floatArithmetic(uint64_t ua, uint64_t ub, uint64_t uc, const PtxOp& op, Ty ty) {
    double a = toDouble(ua, ty), b = toDouble(ub, ty), c = toDouble(uc, ty);
    if (op.flags & kFtz) { a = flushed(a, ty); b = flushed(b, ty); c = flushed(c, ty); }
    double r = 0;
    {
        const Rounding mode(op.rnd);
        // volatile: neither computed ahead of the change of mode nor folded
        volatile double x = a, y = b, z = c, w = 0;
        switch (op.op) {
            case Op::Add: w = x + y; break;
            case Op::Sub: w = x - y; break;
            case Op::Mul: w = x * y; break;
            case Op::Div: w = x / y; break;
            case Op::Mad:
                if (ty == Ty::F32 && (op.rnd == Rnd::None || op.rnd == Rnd::N)) w = std::fmaf((float)a, (float)b, (float)c);
                else w = std::fma(x, y, z);
                break;
            case Op::Sqrt: w = std::sqrt(x); break;
            case Op::Rcp: w = 1.0 / x; break;
            case Op::Rsqrt: w = 1.0 / std::sqrt(x); break;
            case Op::Min: w = (op.flags & kAbsMode) ? minMax(std::fabs(a), std::fabs(b), false, op.flags & kNanMode) : minMax(a, b, false, op.flags & kNanMode); break;
            case Op::Max: w = (op.flags & kAbsMode) ? minMax(std::fabs(a), std::fabs(b), true, op.flags & kNanMode) : minMax(a, b, true, op.flags & kNanMode); break;
            case Op::Ex2: w = std::exp2(a); break;
            case Op::Lg2: w = std::log2(a); break;
            case Op::Sin: w = std::sin(a); break;
            case Op::Cos: w = std::cos(a); break;
            case Op::Tanh: w = std::tanh(a); break;
            case Op::Atan: w = std::atan(a); break;
            case Op::Asin: w = std::asin(a); break;
            case Op::Acos: w = std::acos(a); break;
            case Op::Cbrt: w = std::cbrt(a); break;
            case Op::Erf: w = std::erf(a); break;
            case Op::Atan2: w = std::atan2(a, b); break;
            default: break;
        }
        r = w;
        if (!(op.flags & (kSat | kFtz | kRelu))) {
            const uint64_t out = fromDouble(r, ty);
            // rcp / rsqrt.approx.ftz.f64 give the upper word only (their ftz is mandatory)
            return out;
        }
        r = toDouble(fromDouble(r, ty), ty);
    }
    if (op.flags & kSat) r = saturated(r);
    if ((op.flags & kRelu) && !(r > 0)) r = std::isnan(r) ? r : 0;
    if (op.flags & kFtz) r = flushed(r, ty);
    uint64_t out = fromDouble(r, ty);
    if (ty == Ty::F64 && (op.flags & kApprox) && (op.op == Op::Rcp || op.op == Op::Rsqrt)) out &= 0xffffffff00000000ull;
    return out;
}
uint64_t halfInt(uint64_t a, uint64_t b, uint64_t, const PtxOp& op, Ty ty) {
    const int64_t x = widened(a, ty), y = widened(b, ty);
    switch (op.op) {
        case Op::Add: return (uint64_t)(x + y);
        case Op::Sub: return (uint64_t)(x - y);
        case Op::Mul: return (uint64_t)(x * y);
        case Op::Min: return (uint64_t)std::min(x, y);
        case Op::Max: return (uint64_t)std::max(x, y);
        case Op::Neg: return (uint64_t)-x;
        case Op::Abs: return (uint64_t)(x < 0 ? -x : x);
        default: return 0;
    }
}

// The integer add / sub / mul / mad family, with the carry the .cc forms chain.
uint64_t integerArithmetic(uint64_t ua, uint64_t ub, uint64_t uc, const PtxOp& op, bool& carry) {
    const int size = tyBytes(op.ty), bits = size * 8;
    const bool sgn = tySigned(op.ty);
    const int64_t a = widened(ua, op.ty), b = widened(ub, op.ty);
    auto sum = [&](uint64_t x, uint64_t y) {                     // x + y [+ carry], leaving the carry
        x = zeroExtend(x, size); y = zeroExtend(y, size);
        const uint64_t in = (op.flags & kCcIn) && carry, r = x + y + in;
        if (op.flags & kCcOut) carry = size == 8 ? r < x || (in && r == x) : (r >> bits) != 0;
        return r;
    };
    auto clamped = [&](int64_t r) { return (uint64_t)std::max<int64_t>(INT32_MIN, std::min<int64_t>(INT32_MAX, r)); };
    auto product = [&]() -> uint64_t {
        if (!(op.flags & kHi)) return (uint64_t)a * (uint64_t)b;
        if (size == 8) return sgn ? (uint64_t)vgre_cuda::__mul64hi(a, b) : vgre_cuda::__umul64hi((uint64_t)a, (uint64_t)b);
        return sgn ? (uint64_t)((a * b) >> bits) : ((uint64_t)a * (uint64_t)b) >> bits;
    };
    switch (op.op) {
        case Op::Add: return (op.flags & kSat) ? clamped(a + b) : sum(ua, ub);
        case Op::Sub: {
            if (op.flags & kSat) return clamped(a - b);
            const uint64_t x = zeroExtend(ua, size), y = zeroExtend(ub, size), in = (op.flags & kCcIn) && carry;
            if (op.flags & kCcOut) carry = x < y || (in && x == y);  // the borrow
            return x - y - in;
        }
        case Op::Mul: return (op.flags & kWide) ? (uint64_t)a * (uint64_t)b : product();
        case Op::Mad:
            if (op.flags & kWide) return (uint64_t)a * (uint64_t)b + uc;   // c is as wide as the result
            if (op.flags & kSat) return clamped((int64_t)product() + widened(uc, op.ty));
            return sum(product(), uc);
        case Op::Div:                                                // a zero divisor does not trap
            if (zeroExtend(ub, size) == 0) return ~0ull;
            if (sgn) return b == -1 ? (uint64_t)0 - (uint64_t)a : (uint64_t)(a / b);
            return (uint64_t)a / (uint64_t)b;
        case Op::Rem:
            if (zeroExtend(ub, size) == 0) return ua;
            if (sgn) return b == -1 ? 0 : (uint64_t)(a % b);
            return (uint64_t)a % (uint64_t)b;
        case Op::Min: case Op::Max: {
            const bool less = sgn ? a < b : (uint64_t)a < (uint64_t)b;
            const int64_t r = less == (op.op == Op::Min) ? a : b;
            return (op.flags & kRelu) && sgn && r < 0 ? 0 : (uint64_t)r;
        }
        case Op::Sad: return uc + (uint64_t)((sgn ? a < b : (uint64_t)a < (uint64_t)b) ? b - a : a - b);
        default: return 0;
    }
}

uint32_t videoResult(const PtxOp& op, uint32_t a, uint32_t b, uint32_t c) {
    const PtxVideo& v = op.video;
    const uint64_t both = (uint64_t)b << 32 | a;
    const auto part = [&](int from, int bits, bool sgn) {
        const int64_t raw = (int64_t)(both >> (8 * from)) & (((int64_t)1 << bits) - 1);
        return sgn && (raw >> (bits - 1)) ? raw - ((int64_t)1 << bits) : raw;
    };
    const int width = v.lanes == 1 ? v.dBits : 32 / v.lanes;
    const int64_t lo = v.dSigned ? -((int64_t)1 << (width - 1)) : 0, hi = ((int64_t)1 << (v.dSigned ? width - 1 : width)) - 1;
    uint32_t out = v.lanes == 1 ? 0 : c;
    int64_t sum = 0;
    for (int i = 0; i < v.lanes; ++i) {
        if (v.lanes > 1 && !(v.mask >> i & 1)) continue;
        const int64_t x = part(v.aFrom[i], v.aBits, v.aSigned), y = part(v.bFrom[i], v.bBits, v.bSigned);
        int64_t r = 0;
        switch (v.op) {
            case VideoOp::Add: r = x + y; break;
            case VideoOp::Sub: r = x - y; break;
            case VideoOp::AbsDiff: r = x > y ? x - y : y - x; break;
            case VideoOp::Avrg: r = (x + y + (x + y >= 0)) >> 1; break;
            case VideoOp::Min: r = std::min(x, y); break;
            case VideoOp::Max: r = std::max(x, y); break;
            case VideoOp::Shl: case VideoOp::Shr: {
                const uint32_t n = v.clamp ? (uint32_t)std::min<uint64_t>((uint64_t)y & 0xffffffffu, 32) : (uint32_t)y & 31;
                r = v.op == VideoOp::Shl ? (int64_t)((uint64_t)x << n) : x >> n;
                break;
            }
            case VideoOp::Mad: {
                const int64_t third = v.dSigned || v.aSigned || v.bSigned ? (int64_t)(int32_t)c : (int64_t)c;
                const int64_t product = (int64_t)((uint64_t)x * (uint64_t)y);
                r = (int64_t)((v.negA != v.negB ? 0 - (uint64_t)product : (uint64_t)product) + (uint64_t)(v.negC ? -third : third) + v.plusOne);
                r = v.dSigned || v.aSigned || v.bSigned ? r >> v.shift : (int64_t)((uint64_t)r >> v.shift);
                break;
            }
            case VideoOp::Set: {
                const Cmp k = op.cmp;
                r = k == Cmp::Eq ? x == y : k == Cmp::Ne ? x != y : k == Cmp::Lt ? x < y : k == Cmp::Le ? x <= y : k == Cmp::Gt ? x > y : x >= y;
                break;
            }
        }
        if (v.sat) r = std::min(hi, std::max(lo, r));
        if (v.lanes == 1) { out = (uint32_t)r; break; }
        const uint32_t keep = ((1u << width) - 1) << (i * width);
        out = (out & ~keep) | ((uint32_t)r << (i * width) & keep);
        sum += v.dSigned || v.op == VideoOp::Set ? r : (int64_t)((uint64_t)r & ((1ull << width) - 1));
    }
    if (v.lanes > 1) return v.second == PtxVideo::Sum ? c + (uint32_t)sum : out;
    if (v.mask) {                                                     // into a byte or a half of c
        const uint32_t at = 8u * (uint32_t)(v.mask - 1), keep = (uint32_t)((1ull << width) - 1) << at;
        return (c & ~keep) | (out << at & keep);
    }
    switch (v.second) {
        case PtxVideo::Sum: return out + c;
        case PtxVideo::Least: return v.dSigned ? (uint32_t)std::min((int32_t)out, (int32_t)c) : std::min(out, c);
        case PtxVideo::Greatest: return v.dSigned ? (uint32_t)std::max((int32_t)out, (int32_t)c) : std::max(out, c);
        default: return out;
    }
}

uint64_t convert(uint64_t raw, const PtxOp& op) {
    const Ty to = op.ty, from = op.ty2;
    if (tyFloat(from)) {
        double d = toDouble(raw, from);
        if (op.flags & kFtz) d = flushed(d, from);
        if (tyFloat(to)) {
            if (op.flags & kInt) d = op.rnd == Rnd::M ? std::floor(d) : op.rnd == Rnd::P ? std::ceil(d) : op.rnd == Rnd::Z ? std::trunc(d) : std::nearbyint(d);
            uint64_t out;
            {
                const Rounding mode((op.flags & kInt) ? Rnd::None : op.rnd);
                volatile double v = d;
                out = fromDouble(v, to);
            }
            if (op.flags & (kSat | kFtz | kRelu)) {
                double r = toDouble(out, to);
                if (op.flags & kSat) r = saturated(r);
                if ((op.flags & kRelu) && r <= 0) r = 0;
                if (op.flags & kFtz) r = flushed(r, to);
                out = fromDouble(r, to);
            }
            return out;
        }
        // To an integer: rounded as asked, then clamped to the type's range; NaN is 0.
        const double r = op.rnd == Rnd::N ? std::nearbyint(d) : op.rnd == Rnd::M ? std::floor(d) : op.rnd == Rnd::P ? std::ceil(d) : std::trunc(d);
        const int bits = tyBytes(to) * 8;
        if (std::isnan(r)) return 0;
        if (tySigned(to)) {
            const int64_t hi = bits >= 64 ? INT64_MAX : ((int64_t)1 << (bits - 1)) - 1, lo = -hi - 1;
            return (uint64_t)(r >= (double)hi ? hi : r <= (double)lo ? lo : (int64_t)r);
        }
        const uint64_t hi = bits >= 64 ? UINT64_MAX : ((uint64_t)1 << bits) - 1;
        return r <= 0 ? 0 : r >= (double)hi ? hi : (uint64_t)r;
    }
    const int64_t v = widened(raw, from);
    if (tyFloat(to)) {
        const Rounding mode(op.rnd);
        const bool sgn = tySigned(from);
        volatile int64_t s = v;
        volatile uint64_t u = (uint64_t)v;
        uint64_t out;
        if (to == Ty::F64) { volatile double d = sgn ? (double)s : (double)u; out = fromF64(d); }
        else { volatile float f = sgn ? (float)s : (float)u; out = to == Ty::F32 ? fromF32(f) : fromDouble(f, to); }
        return (op.flags & kSat) ? fromDouble(saturated(toDouble(out, to)), to) : out;
    }
    if (op.flags & kSat) {
        const int bits = tyBytes(to) * 8;
        if (tySigned(to)) {
            const int64_t hi = bits >= 64 ? INT64_MAX : ((int64_t)1 << (bits - 1)) - 1, lo = -hi - 1;
            if (!tySigned(from)) return (uint64_t)v > (uint64_t)hi ? (uint64_t)hi : (uint64_t)v;
            return (uint64_t)std::max(lo, std::min(hi, v));
        }
        const uint64_t hi = bits >= 64 ? UINT64_MAX : ((uint64_t)1 << bits) - 1;
        if (tySigned(from) && v < 0) return 0;
        return std::min((uint64_t)v, hi);
    }
    return (uint64_t)v;
}

// Permutes the 8 bytes of b:a.
uint64_t permuted(uint32_t a, uint32_t b, uint32_t c, int mode) {
    int pick[4];
    bool sign[4] = {false, false, false, false};
    const int k = (int)(c & 3);
    for (int i = 0; i < 4; ++i) {
        switch (mode) {
            case 1: pick[i] = i + k; break;                          // f4e
            case 2: pick[i] = 4 + i - k; break;                      // b4e
            case 3: pick[i] = k; break;                              // rc8
            case 4: pick[i] = std::max(i, k); break;                 // ecl
            case 5: pick[i] = std::min(i, k); break;                 // ecr
            case 6: pick[i] = (k & 2) + (i & 1); break;              // rc16
            default: pick[i] = (int)(c >> (4 * i)) & 7; sign[i] = (c >> (4 * i)) & 8; break;
        }
    }
    const uint64_t both = ((uint64_t)b << 32) | a;
    uint32_t r = 0;
    for (int i = 0; i < 4; ++i) {
        uint32_t byte = (uint32_t)(both >> (8 * pick[i])) & 0xff;
        if (sign[i]) byte = byte & 0x80 ? 0xff : 0;
        r |= byte << (8 * i);
    }
    return r;
}

uint64_t bitField(uint64_t a, uint32_t pos, uint32_t len, Ty ty) {
    const uint32_t msb = (uint32_t)tyBytes(ty) * 8 - 1;
    pos &= 0xff; len &= 0xff;
    a = zeroExtend(a, tyBytes(ty));
    const bool sign = tySigned(ty) && len != 0 && ((a >> std::min(pos + len - 1, msb)) & 1);
    uint64_t d = 0;
    for (uint32_t i = 0; i <= msb; ++i) d |= (uint64_t)(i < len && pos + i <= msb ? (a >> (pos + i)) & 1 : sign) << i;
    return d;
}

uint32_t nthSet(uint32_t mask, uint32_t base, int32_t offset) {      // fns
    int pos = (int)(base & 31), left = offset == 0 ? 0 : std::abs(offset) - 1;
    const int step = offset == 0 ? 0 : offset > 0 ? 1 : -1;
    for (; pos >= 0 && pos < 32; pos += step) {
        if ((mask >> pos) & 1) { if (left == 0) return (uint32_t)pos; --left; }
        if (step == 0) break;
    }
    return 0xffffffffu;
}

// Is [addr, addr+n) mapped (and writable when `write`)? Global loads and stores
// — and debugger memory packets, which carry arbitrary addresses — must fail
// cleanly rather than fault, like gdbserver's EFAULT. The ranges
// found good are remembered per thread (and per direction) until the next launch, so a
// kernel pays one probe per mapping, not per access.
struct KnownRanges {
    static constexpr int kCount = 8;
    uint64_t lo[kCount] = {}, hi[kCount] = {};
    int next = 0;
    bool has(uint64_t a, size_t n) const {
        for (int i = 0; i < kCount; ++i) if (a >= lo[i] && a + n <= hi[i]) return true;
        return false;
    }
    void add(uint64_t a, uint64_t b) { lo[next] = a; hi[next] = b; next = (next + 1) % kCount; }
};
thread_local KnownRanges knownRanges[2];
void forgetRanges() { knownRanges[0] = KnownRanges(); knownRanges[1] = KnownRanges(); }

bool hostRangeOk(uint64_t addr, size_t n, bool write) {
    if (!addr || n == 0 || addr + n < addr) return false;   // null or wraps the address space
    if (knownRanges[write].has(addr, n)) return true;
#if defined(__APPLE__)
    // macOS's mincore() reports unmapped pages as merely non-resident, so ask the
    // VM system for the regions and their protections instead.
    uint64_t cur = addr, end = addr + n, lo = 0, hi = 0;
    while (cur < end) {
        mach_vm_address_t a = cur;
        mach_vm_size_t size = 0;
        vm_region_basic_info_data_64_t info;
        mach_msg_type_number_t count = VM_REGION_BASIC_INFO_COUNT_64;
        mach_port_t object = MACH_PORT_NULL;
        if (mach_vm_region(mach_task_self(), &a, &size, VM_REGION_BASIC_INFO_64,
                           (vm_region_info_t)&info, &count, &object) != KERN_SUCCESS)
            return false;
        if (a > cur) return false;                                  // a hole before the next region
        if (!(info.protection & VM_PROT_READ)) return false;
        if (write && !(info.protection & VM_PROT_WRITE)) return false;
        if (!lo) lo = a;
        hi = a + size;
        cur = hi;
    }
    knownRanges[write].add(lo, hi);
    return true;
#elif defined(__linux__)
    static const uint64_t pg = (uint64_t)sysconf(_SC_PAGESIZE);
    const uint64_t first = addr / pg, last = (addr + n - 1) / pg;
    if (last - first > (1u << 20)) return false;              // > 4 GiB in one access: refuse
    std::vector<unsigned char> vec((size_t)(last - first + 1));
    if (mincore((void*)(first * pg), (size_t)((last - first + 1) * pg), vec.data()) != 0)
        return false;                                          // some page is unmapped
    uint64_t good0 = first * pg, good1 = (last + 1) * pg;
    if (write || vgre::core::MemoryManager::protectsPages.load(std::memory_order_relaxed)) {
        // mincore says nothing about protection: a store also needs every page writable, and
        // a mapping may be without access, which /proc/self/maps records (consulted once per range).
        std::FILE* maps = std::fopen("/proc/self/maps", "r");
        if (!maps) return false;
        uint64_t cur = first * pg;
        const uint64_t end = (last + 1) * pg;
        char line[512];
        while (cur < end && std::fgets(line, sizeof line, maps)) {
            unsigned long long lo = 0, hi = 0;
            char perms[8] = {0};
            if (std::sscanf(line, "%llx-%llx %7s", &lo, &hi, perms) != 3) continue;
            if (hi <= cur || lo > cur) continue;               // maps is sorted by address
            if (perms[write ? 1 : 0] != (write ? 'w' : 'r')) break;
            good0 = std::min<uint64_t>(good0, lo);             // the whole mapping will do
            good1 = std::max<uint64_t>(good1, hi);
            cur = hi;
        }
        std::fclose(maps);
        if (cur < end) return false;
    }
    knownRanges[write].add(good0, good1);
    return true;
#elif defined(_WIN32)
    uint64_t cur = addr, end = addr + n, lo = 0, hi = 0;
    while (cur < end) {
        MEMORY_BASIC_INFORMATION mbi;
        if (VirtualQuery((LPCVOID)(uintptr_t)cur, &mbi, sizeof(mbi)) == 0) return false;
        if (mbi.State != MEM_COMMIT || (mbi.Protect & (PAGE_NOACCESS | PAGE_GUARD))) return false;
        const DWORD writable = PAGE_READWRITE | PAGE_WRITECOPY | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY;
        if (write && !(mbi.Protect & writable)) return false;
        const uint64_t rBase = (uint64_t)(uintptr_t)mbi.BaseAddress, rEnd = rBase + mbi.RegionSize;
        if (!lo) lo = rBase;
        hi = rEnd;
        cur = rEnd;
    }
    knownRanges[write].add(lo, hi);
    return true;
#else
    (void)write;
    return true;
#endif
}
}  // namespace

bool PtxInterpreter::readGlobal(uint64_t addr, void* dst, size_t n) {
    if (!hostRangeOk(addr, n, false)) return false;
    std::memcpy(dst, (const void*)(uintptr_t)addr, n);
    return true;
}

bool PtxInterpreter::writeGlobal(uint64_t addr, const void* src, size_t n) {
    if (!hostRangeOk(addr, n, true)) return false;
    std::memcpy((void*)(uintptr_t)addr, src, n);
    return true;
}

// ── Preparing and launching ───────────────────────────────────────────────────

PtxInterpreter::PtxInterpreter(std::shared_ptr<const PtxKernel> kernel) : kernel_(std::move(kernel)), program_(kernel_->program.get()) {}

PtxInterpreter::PtxInterpreter(const std::string& ptx, const std::string& entry) {
    std::string err;
    kernel_ = prepare(ptx, entry, err);
    if (!kernel_) throw std::runtime_error(err);
    program_ = kernel_->program.get();
}

std::shared_ptr<const PtxKernel> PtxInterpreter::prepare(const std::string& ptx, const std::string& entry,
                                                         std::string& err) noexcept {
    try {
        const std::shared_ptr<PtxModule> module = PtxModule::load(ptx, &err);
        if (!module) return nullptr;
        auto kernel = std::make_shared<PtxKernel>();
        if (!decodePtx(module, entry, *kernel, err)) return nullptr;
        return kernel;
    } catch (...) {
        err = "PTX: out of memory";
        return nullptr;
    }
}

bool PtxInterpreter::describe(const std::string& ptx, const std::string& entry, PtxKernelFacts& facts) noexcept {
    try {
        std::string err;
        const std::shared_ptr<const PtxKernel> kernel = prepare(ptx, entry, err);
        if (!kernel) return false;
        const PtxProgram& program = *kernel->program;
        facts = PtxKernelFacts();
        facts.smVersion = program.module->smVersion();
        facts.sharedBytes = (size_t)program.sharedBytes;
        facts.localBytes = program.frameLocalBytes;
        for (const auto& v : program.module->variables()) if (v->constant) facts.constBytes += v->size;
        for (const PtxFunctionCode& f : program.functions)
            for (size_t i = 0; i < f.regNames.size(); ++i)
                if (!f.regPred[i]) facts.registers += f.regWide[i] ? 2 : 1;
        const std::string& d = program.module->function(entry)->directives;
        for (const char* word : {".maxntid", ".reqntid"}) {
            const size_t at = d.find(word);
            if (at == std::string::npos) continue;
            int n[3] = {1, 1, 1};
            const char* p = d.c_str() + at + 8;
            for (int k = 0; k < 3; ++k) {
                char* end = nullptr;
                n[k] = (int)std::strtol(p, &end, 10);
                while (*end == ' ' || *end == '\t') ++end;
                if (*end != ',') { for (int j = k + 1; j < 3; ++j) n[j] = 1; break; }
                p = end + 1;
            }
            facts.maxThreads = n[0] * n[1] * n[2];
        }
        return true;
    } catch (...) {
        return false;
    }
}

bool PtxInterpreter::runKernelRange(const std::shared_ptr<const PtxKernel>& kernel, const Dim3& grid, const Dim3& block,
                                    void* const* args, int numArgs, int ctaBegin, int ctaEnd,
                                    size_t dynSharedBytes, std::string& err) noexcept {
    try {
        PtxInterpreter in(kernel);
        in.setDynamicSharedBytes(dynSharedBytes);
        const bool ok = in.runCtaRange(grid, block, args, numArgs, ctaBegin, ctaEnd);
        if (!ok) err = in.error_;
        return ok;
    } catch (...) {
        err = "PTX: out of memory";
        return false;
    }
}

void PtxInterpreter::launch(int gridX, int blockX, void* const* args, int numArgs) {
    launch(Dim3{gridX, 1, 1}, Dim3{blockX, 1, 1}, args, numArgs);
}

bool PtxInterpreter::setupLaunch(const Dim3& grid, const Dim3& block, void* const* args, int numArgs) {
    faulted_ = false;
    error_.clear();
    forgetRanges();                                                  // memory can have been freed since
    if (grid.x <= 0 || grid.y <= 0 || grid.z <= 0 || block.x <= 0 || block.y <= 0 || block.z <= 0)
        error_ = "PTX: bad launch config";
    else if (numArgs != (int)kernel_->params.size())
        error_ = "PTX: kernel expects " + std::to_string(kernel_->params.size()) + " args";
    if (!error_.empty()) { faulted_ = true; return false; }
    gridDim_[0] = grid.x;   gridDim_[1] = grid.y;   gridDim_[2] = grid.z;
    blockDim_[0] = block.x; blockDim_[1] = block.y; blockDim_[2] = block.z;
    gridTotal_  = grid.total();
    blockTotal_ = block.total();
    paramBlock_.assign((size_t)program_->entryParamBytes, 0);
    for (int i = 0; i < numArgs; ++i)
        std::memcpy(paramBlock_.data() + kernel_->params[(size_t)i].offset, args[i], (size_t)kernel_->params[(size_t)i].sizeBytes);
    exited_ = false;
    return true;
}

void PtxInterpreter::launch(const Dim3& grid, const Dim3& block, void* const* args, int numArgs) {
    if (!setupLaunch(grid, block, args, numArgs)) throw std::runtime_error(error_);
    startCta(0);
}

bool PtxInterpreter::runCtaRange(const Dim3& grid, const Dim3& block, void* const* args, int numArgs, int ctaBegin, int ctaEnd) {
    if (!setupLaunch(grid, block, args, numArgs)) return false;
    for (int cta = std::max(ctaBegin, 0); cta < std::min(ctaEnd, gridTotal_); ++cta) {
        startCta(cta);
        for (Round r = Round::Moved; r != Round::Finished;) {
            r = round(false);
            if (r == Round::Fault) return false;
        }
    }
    exited_ = true;
    return true;
}

void PtxInterpreter::startCta(int cta) {
    cta_ = cta;
    // Decompose the linear CTA index into %ctaid.{x,y,z} (x fastest).
    ctaIdx_[0] = cta % gridDim_[0];
    ctaIdx_[1] = (cta / gridDim_[0]) % gridDim_[1];
    ctaIdx_[2] = cta / (gridDim_[0] * gridDim_[1]);
    // Static `.shared` memory plus the launch's `extern __shared__` bytes after it.
    shared_.assign((size_t)std::max(program_->sharedBytes + dynSharedBytes_, 1), 0);
    const PtxFunctionCode& f = program_->functions[0];
    const size_t stack = program_->frameParamBytes + program_->frameLocalBytes;
    threads_.resize((size_t)blockTotal_);
    for (Thread& t : threads_) {
        std::vector<uint64_t> regs = std::move(t.regs);              // keep the allocations
        std::vector<Frame> callers = std::move(t.callers);
        auto memory = std::move(t.memory);
        t = Thread{};
        t.regs = std::move(regs);
        t.regs.assign(f.regNames.size(), 0);
        t.callers = std::move(callers);
        t.callers.clear();
        t.memory = std::move(memory);
        t.localTop = (size_t)f.localBytes;
        if (stack && !t.memory) t.memory.reset(static_cast<uint8_t*>(std::calloc(stack, 1)));
        else if (stack) std::memset(t.memory.get() + program_->frameParamBytes, 0, (size_t)f.localBytes);
        if (stack && !t.memory) { fault(t, "out of memory for the threads' stacks"); return; }
    }
}

bool PtxInterpreter::ctaFinished() const {
    for (const auto& t : threads_)
        if (!t.done) return false;
    return true;
}

int PtxInterpreter::pcOf(int thread) const {
    return (thread >= 0 && thread < (int)threads_.size()) ? threads_[(size_t)thread].pc : 0;
}
bool PtxInterpreter::threadExited(int thread) const {
    return thread < 0 || thread >= (int)threads_.size() || threads_[(size_t)thread].done;
}

void PtxInterpreter::fault(const Thread& t, const std::string& why) {
    if (faulted_) return;                                            // the first one is what matters
    faulted_ = true;
    error_ = "PTX: " + why;
    if (t.pc >= 0 && t.pc < (int)kernel_->code.size() && !threads_.empty()) {
        const PtxInstr& i = kernel_->code[(size_t)t.pc];
        const std::ptrdiff_t tid = &t - threads_.data();
        error_ += " at '" + i.text + "' (line " + std::to_string(i.line) + ", block " + std::to_string(cta_) + ", thread " + std::to_string(tid) + ")";
    }
}

// ── Scheduling ────────────────────────────────────────────────────────────────

void PtxInterpreter::releaseBarrierIfReady() {
    for (const auto& t : threads_)
        if (!t.done && !t.atBarrier) return;
    for (auto& t : threads_) t.atBarrier = false;
}

void PtxInterpreter::releaseBarrierRedIfReady() {
    // Block-wide: ready only when every thread that has not exited has reached the bar.red.
    bool any = false;
    for (const auto& t : threads_) {
        if (!t.done && !t.atBarrierRed) return;
        any |= t.atBarrierRed;
    }
    if (!any) return;
    uint32_t count = 0;
    bool all = true;
    for (size_t i = 0; i < threads_.size(); ++i) {
        if (!threads_[i].atBarrierRed) continue;
        const PtxOp& op = program_->code[(size_t)threads_[i].pc];
        const bool p = value(threads_[i], (int)i, op.s.back()) != 0;
        count += p;
        all &= p;
    }
    for (auto& t : threads_) {
        if (!t.atBarrierRed) continue;
        const PtxOp& op = program_->code[(size_t)t.pc];
        t.regs[t.regBase + (size_t)op.d[0].slot] = op.boolOp == Bool::And ? all : op.boolOp == Bool::Or ? count != 0 : count;
        t.atBarrierRed = false;
        ++t.pc;
    }
}

void PtxInterpreter::releaseWarpIfReady(int anyTid) {
    // Warps are 32 consecutive threads by flattened thread id. Lanes are released in
    // member-mask groups, decided only when no lane of the warp can still run (a lane
    // not named in a mask may still join the call — the compiled and SSA tiers, which
    // settle every runnable lane first, agree).
    const int total = (int)threads_.size();
    const int warpBase = anyTid - (anyTid % 32);
    const int warpEnd = std::min(warpBase + 32, total);
    uint32_t live = 0, parked = 0;
    for (int L = warpBase; L < warpEnd; ++L) {
        const Thread& t = threads_[L];
        if (t.done) continue;
        live |= 1u << (L - warpBase);
        if (t.atShfl || t.atVote || t.atWarpSync) parked |= 1u << (L - warpBase);
        else if (runnable(t)) return;   // decide once every lane has run until it blocks
    }
    if (!parked) return;
    bool any = false;
    for (uint32_t todo = parked; todo;) {
        int l0 = 0;
        while (!((todo >> l0) & 1u)) ++l0;
        const uint32_t m = threads_[warpBase + l0].warpMask;
        uint32_t group = 0;
        for (int l = 0; l < warpEnd - warpBase; ++l)
            if ((parked & (1u << l)) && threads_[warpBase + l].warpMask == m) group |= 1u << l;
        todo &= ~group;
        if ((m & live & ~group) == 0) { releaseWarpGroup(warpBase, warpEnd, group); any = true; }
    }
    if (!any && parked == live) releaseWarpGroup(warpBase, warpEnd, parked);
}

void PtxInterpreter::releaseWarpGroup(int warpBase, int warpEnd, uint32_t group) {
    const int n = warpEnd - warpBase;
    auto in = [&](int lane) { return lane >= 0 && lane < n && (group & (1u << lane)) != 0; };
    auto at = [&](int lane) -> Thread& { return threads_[(size_t)(warpBase + lane)]; };
    auto opOf = [&](int lane) -> const PtxOp& { return program_->code[(size_t)at(lane).pc]; };
    auto operandOf = [&](int lane, size_t i) { return value(at(lane), warpBase + lane, opOf(lane).s[i]); };
    // Pass 1: every lane's result from the group's offered values (all read before any
    // lane's destination is written).
    struct Out { uint64_t d = 0; bool p = false; };
    Out out[32];
    for (int lane = 0; lane < n; ++lane) {
        if (!in(lane) || at(lane).atWarpSync) continue;
        const PtxOp& op = opOf(lane);
        if (op.op == Op::Shfl) {                                     // d[|p], a, b, c [, membermask]
            const uint32_t b = (uint32_t)operandOf(lane, 1) & 31, c = (uint32_t)operandOf(lane, 2);
            const uint32_t segment = (c >> 8) & 31, limit = c & 31, first = (uint32_t)lane & segment, last = first | (limit & ~segment);
            int from = lane;
            bool ok = true;
            switch (op.mode) {
                case 1: from = lane - (int)b; ok = from >= (int)first; break;          // up
                case 2: from = lane + (int)b; ok = from <= (int)last; break;           // down
                case 3: from = lane ^ (int)b; ok = from <= (int)last; break;           // bfly
                default: from = (int)(first | (b & ~segment)); ok = from <= (int)last; // idx
            }
            // a source outside the segment, or not taking part, leaves the lane its own value
            ok = ok && in(from);
            out[lane].d = (uint32_t)(ok ? at(from) : at(lane)).shflVal;
            out[lane].p = ok;
            continue;
        }
        const uint32_t part = group & (op.s.size() > 1 ? (uint32_t)operandOf(lane, 1) : 0xffffffffu);   // participating lanes
        if (op.op == Op::Match) {                                    // d[|p], a, membermask
            const int bytes = tyBytes(op.ty);
            const uint64_t mine = zeroExtend(operandOf(lane, 0), bytes);
            uint32_t same = 0;
            for (int m = 0; m < n; ++m)
                if ((part & (1u << m)) && zeroExtend(operandOf(m, 0), bytes) == mine) same |= 1u << m;
            out[lane].p = same == part;
            out[lane].d = op.mode ? (same == part ? part : 0u) : same;
        } else if (op.op == Op::Redux) {                             // d, a, membermask
            bool first = true;
            uint64_t acc = 0;
            for (int m = 0; m < n; ++m) {
                if (!(part & (1u << m))) continue;
                const uint64_t raw = operandOf(m, 0);
                if (first) { acc = raw; first = false; continue; }
                if (tyFloat(op.ty)) {
                    const double a = toDouble(acc, op.ty), b = toDouble(raw, op.ty);
                    acc = fromDouble(op.rmw == Rmw::Add ? a + b : minMax(a, b, op.rmw == Rmw::Max, op.flags & kNanMode), op.ty);
                    continue;
                }
                const int64_t a = widened(acc, op.ty), b = widened(raw, op.ty);
                switch (op.rmw) {
                    case Rmw::Min: acc = (uint64_t)std::min(a, b); break;
                    case Rmw::Max: acc = (uint64_t)std::max(a, b); break;
                    case Rmw::And: acc &= raw; break;
                    case Rmw::Or: acc |= raw; break;
                    case Rmw::Xor: acc ^= raw; break;
                    default: acc = (uint64_t)(a + b); break;
                }
            }
            out[lane].d = registerValue(acc, op.ty);
        } else {                                                     // vote d, p [, membermask]
            uint32_t ballot = 0;
            for (int m = 0; m < n; ++m) if (in(m) && operandOf(m, 0) != 0) ballot |= 1u << m;
            const uint32_t yes = ballot & part;
            out[lane].d = op.mode == 0 ? yes : op.mode == 1 ? yes == part : op.mode == 2 ? yes != 0 : yes == 0 || yes == part;
        }
    }
    // Pass 2: write the results, release the lanes, advance.
    for (int lane = 0; lane < n; ++lane) {
        if (!in(lane)) continue;
        Thread& t = at(lane);
        if (t.atWarpSync) { t.atWarpSync = false; continue; }        // its pc already advanced
        const PtxOp& op = opOf(lane);
        if (op.d[0].kind == Operand::Reg) t.regs[t.regBase + (size_t)op.d[0].slot] = out[lane].d;
        if (op.d.size() > 1 && op.d[1].kind == Operand::Reg) t.regs[t.regBase + (size_t)op.d[1].slot] = out[lane].p;
        t.atShfl = t.atVote = false;
        ++t.pc;
    }
}

PtxInterpreter::Round PtxInterpreter::round(bool breakpoints) {
    if (faulted_) return Round::Fault;
    releaseBarrierIfReady();
    releaseBarrierRedIfReady();
    bool moved = false;
    for (int tid = 0; tid < (int)threads_.size(); ++tid) {
        Thread& t = threads_[(size_t)tid];
        while (runnable(t)) {
            if (breakpoints && breakpoints_.count(t.pc)) { stoppedThread_ = tid; return Round::Breakpoint; }
            execOne(t, tid);
            if (faulted_) { stoppedThread_ = tid; return Round::Fault; }
            moved = true;
        }
    }
    if (ctaFinished()) return Round::Finished;
    if (moved) return Round::Moved;
    for (int w = 0; w < (int)threads_.size(); w += 32) releaseWarpIfReady(w);
    releaseBarrierIfReady();
    releaseBarrierRedIfReady();
    for (const auto& t : threads_) if (runnable(t)) return Round::Moved;
    for (const auto& t : threads_) if (!t.done) { fault(t, "deadlock: every thread waits, at a barrier or a warp operation"); break; }
    return Round::Fault;
}

StopReason PtxInterpreter::resume() {
    if (faulted_) return StopReason::Fault;
    if (exited_) return StopReason::Exited;
    // Step the previously-stopped thread over its breakpoint first (gdb also
    // does the z0/s/Z0 dance, but a plain 'c' at a bp must still make progress).
    if (stoppedThread_ < (int)threads_.size()) {
        Thread& st = threads_[(size_t)stoppedThread_];
        if (runnable(st) && breakpoints_.count(st.pc)) execOne(st, stoppedThread_);
    }
    while (true) {
        switch (round(true)) {
            case Round::Breakpoint: return StopReason::Breakpoint;
            case Round::Fault: return StopReason::Fault;
            case Round::Finished:
                if (cta_ + 1 < gridTotal_) { startCta(cta_ + 1); break; }
                exited_ = true;
                return StopReason::Exited;
            case Round::Moved: break;
        }
    }
}

StopReason PtxInterpreter::stepThread(int thread) {
    if (faulted_) return StopReason::Fault;
    if (exited_ || thread < 0 || thread >= (int)threads_.size()) return StopReason::Exited;
    Thread& t = threads_[(size_t)thread];
    stoppedThread_ = thread;
    if (t.done) return StopReason::Step;
    if (t.atBarrier) releaseBarrierIfReady();
    if (t.atBarrierRed) releaseBarrierRedIfReady();
    if (runnable(t)) execOne(t, thread);
    if (faulted_) return StopReason::Fault;
    if (ctaFinished() && cta_ + 1 >= gridTotal_) { exited_ = true; return StopReason::Exited; }
    return StopReason::Step;
}

// ── Registers and memory ──────────────────────────────────────────────────────

std::vector<std::string> PtxInterpreter::registerNames() const { return program_->functions[0].regNames; }

int PtxInterpreter::slotOf(const Thread& t, const std::string& name) const {
    const auto& regs = program_->functions[(size_t)t.function].regs;
    const auto it = regs.find(name);
    return it == regs.end() ? -1 : it->second;
}
bool PtxInterpreter::readRegister(int thread, const std::string& name, uint64_t& out) const {
    if (thread < 0 || thread >= (int)threads_.size()) return false;
    const Thread& t = threads_[(size_t)thread];
    const int slot = slotOf(t, name);
    out = slot < 0 ? 0 : t.regs[t.regBase + (size_t)slot];
    return true;
}
bool PtxInterpreter::writeRegister(int thread, const std::string& name, uint64_t v) {
    if (thread < 0 || thread >= (int)threads_.size()) return false;
    Thread& t = threads_[(size_t)thread];
    const int slot = slotOf(t, name);
    if (slot < 0) return false;
    t.regs[t.regBase + (size_t)slot] = program_->functions[(size_t)t.function].regPred[(size_t)slot] ? v != 0 : v;
    return true;
}

uint64_t PtxInterpreter::special(const Thread& t, int tid, const Operand& o) const {
    const int lane = tid & 31;
    (void)t;
    switch (o.slot) {
        // Thread index within the block, x fastest.
        case kTid: return (uint64_t)(o.axis == 0 ? tid % blockDim_[0] : o.axis == 1 ? (tid / blockDim_[0]) % blockDim_[1] : tid / (blockDim_[0] * blockDim_[1]));
        case kNtid: return (uint64_t)blockDim_[o.axis];
        case kCtaid: return (uint64_t)ctaIdx_[o.axis];
        case kNctaid: return (uint64_t)gridDim_[o.axis];
        case kLaneid: return (uint64_t)lane;
        case kWarpid: return (uint64_t)(tid >> 5);
        case kNwarpid: return (uint64_t)((blockTotal_ + 31) / 32);
        case kNsmid: case kOne: return 1;
        case kLanemaskEq: return 1u << lane;
        case kLanemaskLt: return (1u << lane) - 1u;
        case kLanemaskLe: return (2u << lane) - 1u;
        case kLanemaskGe: return (uint32_t)~((1u << lane) - 1u);
        case kLanemaskGt: return (uint32_t)~((2u << lane) - 1u);
        case kClock: case kClockHi: case kTimer: case kTimerHi: {
            const uint64_t ns = (uint64_t)(o.slot == kTimer || o.slot == kTimerHi
                ? std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::system_clock::now().time_since_epoch()).count()
                : std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());
            return o.slot == kClockHi || o.slot == kTimerHi ? ns >> 32 : ns;
        }
        default: return 0;                                           // %smid, %gridid, the only cluster member's index
    }
}

uint64_t PtxInterpreter::value(const Thread& t, int tid, const Operand& o) const {
    switch (o.kind) {
        case Operand::Reg: return t.regs[t.regBase + (size_t)o.slot];
        case Operand::NotReg: return !t.regs[t.regBase + (size_t)o.slot];
        case Operand::Imm: return o.imm;
        case Operand::Special: return special(t, tid, o);
        case Operand::Variable: return (uint64_t)(uintptr_t)program_->module->address(*o.var) + o.imm;
        case Operand::Local: return t.localBase + o.imm;
        case Operand::FrameParam: return (uint64_t)(uintptr_t)(t.memory.get() + t.paramBase) + o.imm;
        case Operand::EntryParam: return (uint64_t)(uintptr_t)paramBlock_.data() + o.imm;
        case Operand::None: break;
    }
    return 0;
}

uint8_t* PtxInterpreter::locate(Thread& t, int tid, const PtxOp& op, size_t bytes, bool write) {
    const uint64_t addr = value(t, tid, op.base) + (uint64_t)op.off;
    if (op.base.kind == Operand::EntryParam || op.base.kind == Operand::FrameParam) {
        const size_t limit = op.base.kind == Operand::EntryParam ? paramBlock_.size() : (size_t)program_->functions[(size_t)t.function].paramBytes;
        if (op.base.imm + (uint64_t)op.off + bytes <= limit && !(write && op.base.kind == Operand::EntryParam)) return (uint8_t*)(uintptr_t)addr;
        fault(t, write ? "store outside the parameters" : "load outside the parameters");
        return nullptr;
    }
    const char* what = write ? "store" : "load";
    if (op.space == Space::Shared) {
        if (addr + bytes >= addr && addr + bytes <= shared_.size()) return shared_.data() + addr;
        fault(t, std::string("shared memory ") + what + " out of bounds (" + std::to_string(addr) + " of " + std::to_string(shared_.size()) + ")");
        return nullptr;
    }
    if (op.space == Space::Local) {
        if (addr + bytes >= addr && addr + bytes <= program_->frameLocalBytes) return t.memory.get() + program_->frameParamBytes + addr;
        fault(t, std::string("local memory ") + what + " out of bounds (" + std::to_string(addr) + " of " + std::to_string(program_->frameLocalBytes) + ")");
        return nullptr;
    }
    if (hostRangeOk(addr, bytes, write)) return (uint8_t*)(uintptr_t)addr;
    char hex[32];
    std::snprintf(hex, sizeof(hex), "0x%llx", (unsigned long long)addr);
    fault(t, std::string("invalid ") + what + " address " + hex);
    return nullptr;
}

// ── Calls ─────────────────────────────────────────────────────────────────────

void PtxInterpreter::call(Thread& t, int tid, const PtxOp& op) {
    const PtxCallSite& site = program_->calls[(size_t)op.target];
    const PtxFunctionCode& caller = program_->functions[(size_t)t.function];
    uint8_t* const params = t.memory.get();
    auto arg = [&](size_t i, int bytes) -> uint64_t {
        if (!site.args[i].param) return value(t, tid, site.argValues[i]);
        uint64_t v = 0;
        std::memcpy(&v, params + t.paramBase + site.args[i].off, (size_t)std::min(bytes, site.args[i].size));
        return v;
    };
    auto give = [&](uint64_t v) {
        if (site.returns.empty()) return;
        const PtxFormal& r = site.returns[0];
        if (r.param) std::memcpy(params + t.paramBase + r.off, &v, (size_t)std::min(r.size, 8));
        else t.regs[t.regBase + (size_t)r.slot] = v;
    };
    int callee = site.callee;
    if (callee == PtxCallSite::Indirect) {
        const auto it = program_->byAddress.find(value(t, tid, site.through));
        if (it == program_->byAddress.end()) return fault(t, "call through a pointer that is no function's");
        callee = it->second;
    }
    if (callee < 0) {
        const size_t want = callee == PtxCallSite::Vprintf || callee == PtxCallSite::SetConditional ? 2 : callee == PtxCallSite::AssertFail ? 5 : 1;
        if (site.args.size() != want) return fault(t, "wrong number of arguments");
        if (callee == PtxCallSite::Vprintf) {
            const char* fmt = (const char*)(uintptr_t)arg(0, 8);
            if (!fmt) return fault(t, "vprintf with a null format");
            give((uint64_t)(uint32_t)::vgre::common::devicePrintfPacked(fmt, (const uint8_t*)(uintptr_t)arg(1, 8)));
        } else if (callee == PtxCallSite::Malloc) give((uint64_t)(uintptr_t)std::malloc((size_t)arg(0, 8)));
        else if (callee == PtxCallSite::Free) std::free((void*)(uintptr_t)arg(0, 8));
        else if (callee == PtxCallSite::SetConditional) {            // the handle is the address of the value
            auto* cell = (uint32_t*)(uintptr_t)arg(0, 8);
            if (!cell) return fault(t, "cudaGraphSetConditional of no condition");
            *cell = (uint32_t)arg(1, 4);
        }
        else {                                                       // assert(): message, file, line, function
            auto text = [&](size_t i) { const char* s = (const char*)(uintptr_t)arg(i, 8); return std::string(s ? s : ""); };
            std::fprintf(stderr, "%s:%u: %s: block: [%d,%d,%d], thread: [%d,%d,%d] Assertion `%s` failed.\n", text(1).c_str(), (unsigned)arg(2, 4),
                         text(3).c_str(), ctaIdx_[0], ctaIdx_[1], ctaIdx_[2], tid % blockDim_[0], (tid / blockDim_[0]) % blockDim_[1],
                         tid / (blockDim_[0] * blockDim_[1]), text(0).c_str());
            return fault(t, "assertion failed");
        }
        ++t.pc;
        return;
    }
    const PtxFunctionCode& f = program_->functions[(size_t)callee];
    if (site.args.size() != f.params.size() || site.returns.size() != f.returns.size()) return fault(t, "wrong number of arguments for '" + f.name + "'");
    const size_t paramBase = t.paramBase + (size_t)caller.paramBytes, localBase = t.localTop;
    if (paramBase + (size_t)f.paramBytes > program_->frameParamBytes || localBase + (size_t)f.localBytes > program_->frameLocalBytes)
        return fault(t, "stack overflow in '" + f.name + "'");
    const size_t regBase = t.regBase + caller.regNames.size();
    std::vector<uint64_t> in(site.args.size());
    for (size_t i = 0; i < in.size(); ++i) in[i] = arg(i, 8);
    if (t.regs.size() < regBase + f.regNames.size()) t.regs.resize(regBase + f.regNames.size());
    std::fill(t.regs.begin() + (std::ptrdiff_t)regBase, t.regs.begin() + (std::ptrdiff_t)(regBase + f.regNames.size()), 0);
    if (f.paramBytes) std::memset(params + paramBase, 0, (size_t)f.paramBytes);
    for (size_t i = 0; i < in.size(); ++i) {
        const PtxFormal& to = f.params[i];
        if (!to.param) t.regs[regBase + (size_t)to.slot] = in[i];
        else if (site.args[i].param) std::memcpy(params + paramBase + to.off, params + t.paramBase + site.args[i].off, (size_t)std::min(to.size, site.args[i].size));
        else std::memcpy(params + paramBase + to.off, &in[i], (size_t)std::min(to.size, 8));
    }
    Frame back;
    back.returnPc = t.pc + 1; back.function = t.function; back.site = op.target;
    back.regBase = t.regBase; back.paramBase = t.paramBase; back.localBase = t.localBase; back.localTop = t.localTop;
    t.callers.push_back(back);
    t.function = callee;
    t.regBase = regBase; t.paramBase = paramBase; t.localBase = localBase; t.localTop = localBase + (size_t)f.localBytes;
    t.pc = f.entry;
}

void PtxInterpreter::ret(Thread& t, int tid) {
    if (t.callers.empty()) {
        t.done = true;
        releaseWarpIfReady(tid);                                     // lanes parked on a mask that named this one may now go
        return;
    }
    const PtxFunctionCode& f = program_->functions[(size_t)t.function];
    const Frame back = t.callers.back();
    t.callers.pop_back();
    const PtxCallSite& site = program_->calls[(size_t)back.site];
    uint8_t* const params = t.memory.get();
    for (size_t i = 0; i < f.returns.size(); ++i) {
        const PtxFormal& from = f.returns[i];
        const PtxFormal& to = site.returns[i];
        uint64_t reg = from.param ? 0 : t.regs[t.regBase + (size_t)from.slot];
        const uint8_t* src = from.param ? params + t.paramBase + from.off : reinterpret_cast<const uint8_t*>(&reg);
        if (to.param) std::memcpy(params + back.paramBase + to.off, src, (size_t)std::min(to.size, from.param ? from.size : 8));
        else {
            uint64_t v = 0;
            std::memcpy(&v, src, (size_t)(from.param ? std::min(from.size, 8) : 8));
            t.regs[back.regBase + (size_t)to.slot] = v;
        }
    }
    t.pc = back.returnPc;
    t.function = back.function;
    t.regBase = back.regBase; t.paramBase = back.paramBase; t.localBase = back.localBase; t.localTop = back.localTop;
}

// ── Textures, surfaces, printf ────────────────────────────────────────────────

namespace {
// A sampled channel as the instruction's type wants it: numbers for an integer texture,
// the value for a floating-point one.
uint64_t texelBits(double v, Ty ty) { return tyFloat(ty) ? fromDouble(v, ty) : tySigned(ty) ? registerValue((uint64_t)(int64_t)v, ty) : (uint64_t)(uint32_t)(int64_t)v; }
}  // namespace

void PtxInterpreter::texture(Thread& t, int tid, const PtxOp& op) {
    auto& TM = ::vgre::core::TextureManager::instance();
    uint64_t handle = value(t, tid, op.base) + (uint64_t)op.off;
    if (op.base.kind == Operand::Variable) {   // a .texref or .surfref: what is bound to it
        std::memcpy(&handle, (const void*)(uintptr_t)handle, sizeof handle);
        if (!handle) return fault(t, "a texture or surface reference nothing is bound to");
    }
    auto set = [&](size_t i, uint64_t v) {
        if (i < op.d.size() && op.d[i].kind == Operand::Reg) t.regs[t.regBase + (size_t)op.d[i].slot] = v;
    };
    if (op.op == Op::Txq) {
        ::vgre::core::TextureManager::TextureInfo info;
        if (!TM.getTextureInfo(handle, info)) return fault(t, "query of an unknown texture");
        switch (op.mode) {
        case 0: return set(0, info.width);
        case 1: return set(0, info.height);
        case 2: return set(0, info.depth);
        case 5: return set(0, info.normalized);
        case 6: return set(0, info.layers);
        case 7: return set(0, info.levels);
        default: return fault(t, "unsupported texture query");
        }
    }
    if (op.op == Op::Suq || op.op == Op::Suld || op.op == Op::Sust) {
        ::vgre::core::SurfaceObject s;
        if (!TM.surfaceObject(handle, s) || !s.data) return fault(t, "unknown surface");
        if (op.op == Op::Suq) {
            if (op.mode > 2 && op.mode != 6) return fault(t, "unsupported surface query");
            return set(0, op.mode == 0 ? s.width : op.mode == 1 ? std::max<size_t>(s.height, 1) : op.mode == 2 ? s.depth : s.layers);
        }
        // x counts bytes
        const size_t bytes = (size_t)tyBytes(op.ty), n = op.op == Op::Suld ? op.d.size() : op.s.size() - op.coords;
        size_t c = 0;
        int64_t layer = (op.flags & kArray) ? (int32_t)value(t, tid, op.s[c++]) : 0;
        auto coordinate = [&](int dim) { return op.dims > dim ? (int64_t)(int32_t)value(t, tid, op.s[c + (size_t)dim]) : 0; };
        int64_t x = coordinate(0), y = coordinate(1), z = coordinate(2);
        const int64_t slices = (int64_t)std::max<size_t>(s.depth, 1), layers = (int64_t)std::max(s.layers, 1u);
        const int64_t row = (int64_t)(s.width * s.elementSize), rows = (int64_t)std::max<size_t>(s.height, 1), size = (int64_t)(bytes * n);
        const bool in = x >= 0 && x + size <= row && y >= 0 && y < rows && z >= 0 && z < slices && layer >= 0 && layer < layers;
        if (!in) {
            if (op.flags & kTrapMode) return fault(t, "surface access out of bounds");
            if (op.flags & kZeroMode) { for (size_t i = 0; i < op.d.size(); ++i) set(i, 0); return; }
            if (size > row) return fault(t, "surface access wider than the surface");
            x = std::max<int64_t>(0, std::min(x, row - size));
            y = std::max<int64_t>(0, std::min(y, rows - 1));
            z = std::max<int64_t>(0, std::min(z, slices - 1));
            layer = std::max<int64_t>(0, std::min(layer, layers - 1));
        }
        uint8_t* p = static_cast<uint8_t*>(s.data) + layer * (int64_t)(s.layerStride ? s.layerStride : (size_t)(row * rows * slices)) + (z * rows + y) * row + x;
        for (size_t i = 0; i < n; ++i, p += bytes) {
            uint64_t v = 0;
            if (op.op == Op::Suld) { std::memcpy(&v, p, bytes); set(i, registerValue(v, op.ty)); }
            else { v = value(t, tid, op.s[op.coords + i]); std::memcpy(p, &v, bytes); }
        }
        return;
    }
    // tex / tld4
    size_t c = 0;
    int layer = -1;
    if (op.flags & kArray) layer = (int)(int32_t)value(t, tid, op.s[c++]);
    float xyz[3] = {0, 0, 0};
    const bool integer = op.ty2 == Ty::S32;
    for (int i = 0; i < op.dims; ++i, ++c) {
        const uint64_t v = value(t, tid, op.s[c]);
        xyz[i] = integer ? (float)(int32_t)v : asF32(v);
    }
    const size_t extra = op.coords;                                  // operands after the coordinates
    double out[4] = {0, 0, 0, 0};
    if (op.op == Op::Tld4) {                                         // one channel of the 4 texels linear filtering would read
        if (!TM.gather(handle, (op.flags & kCube) != 0, xyz, layer, op.mode, out)) return fault(t, "unknown texture");
        for (size_t i = 0; i < 4; ++i) set(i, texelBits(out[i], op.ty));
        return;
    }
    float lod = 0;
    if (op.flags & kLevel) lod = op.s.size() > extra ? asF32(value(t, tid, op.s[extra])) : 0;
    else if (op.flags & kGrad) {                                     // the level whose texels the steps are as long as
        ::vgre::core::TextureManager::TextureInfo info;
        if (!TM.getTextureInfo(handle, info)) return fault(t, "unknown texture");
        const double size[3] = {(double)info.width, (double)info.height, (double)info.depth};
        double longest = 0, shortest = 0, along[2] = {0, 0};
        const size_t per = (op.s.size() - extra) / 2;
        for (size_t g = 0; g < 2; ++g) {
            double sum = 0, texels[3] = {0, 0, 0};
            for (size_t i = 0; i < per && i < (size_t)op.dims; ++i) {
                const double step = asF32(value(t, tid, op.s[extra + g * per + i])) * (info.normalized ? size[i] : 1.0);
                sum += step * step;
                texels[i] = step;
            }
            shortest = g ? std::min(longest, std::sqrt(sum)) : 0;
            if (std::sqrt(sum) >= longest) { longest = std::sqrt(sum); along[0] = texels[0]; along[1] = texels[1]; }
        }
        // anisotropic: the pixel's footprint is longer than wide, so fetches along it, each as
        // wide as the short side, are averaged
        if (info.maxAnisotropy > 1 && op.dims == 2 && !(op.flags & kCube) && longest > 1 && longest > shortest) {
            const double ratio = std::min(longest / std::max(shortest, 1.0), (double)info.maxAnisotropy);
            const int n = (int)std::ceil(ratio);
            const float level = (float)std::log2(std::max(longest / ratio, 1.0));
            double total[4] = {0, 0, 0, 0};
            for (int i = 0; i < n; ++i) {
                const double at = (i + 0.5) / n - 0.5;
                float p[3] = {xyz[0], xyz[1], 0};
                for (int d = 0; d < 2; ++d) p[d] += (float)(at * along[d] / (info.normalized ? size[d] : 1.0));
                if (!TM.sample(handle, 2, false, p, layer, level, false, out)) return fault(t, "unknown texture");
                for (int k = 0; k < 4; ++k) total[k] += out[k];
            }
            for (size_t i = 0; i < 4; ++i) set(i, texelBits(total[i] / n, op.ty));
            return;
        }
        lod = longest > 1 ? (float)std::log2(longest) : 0;
    }
    if (!TM.sample(handle, op.dims, (op.flags & kCube) != 0, xyz, layer, lod, integer, out)) return fault(t, "unknown texture");
    for (size_t i = 0; i < 4; ++i) set(i, texelBits(out[i], op.ty));
}

// In-house texture / surface fetches of the in-tree code generator (codegen emitTex):
// dest, handle(u64), coords… → an f32 sample from the shared TextureManager.
void PtxInterpreter::inTreeTexture(Thread& t, int tid, const PtxOp& op) {
    auto& TM = ::vgre::core::TextureManager::instance();
    const std::string& text = kernel_->code[(size_t)t.pc].op;
    const std::string m = text.substr(0, text.find('.'));
    auto f = [&](size_t i) { return asF32(value(t, tid, op.s[i])); };
    auto n = [&](size_t i) { return (int)value(t, tid, op.s[i]); };
    if (m == "vgresurf2dwrite") {                                    // value, surface, x, y
        TM.surf2Dwrite(value(t, tid, op.s[1]), f(0), n(2), n(3));
        return;
    }
    const uint64_t h = value(t, tid, op.s[0]);
    float r = 0;
    if (m == "vgretex1d") r = TM.tex1D(h, f(1));
    else if (m == "vgretex1dfetch") r = TM.tex1Dfetch(h, n(1));
    else if (m == "vgretex2d") r = TM.tex2D(h, f(1), f(2));
    else if (m == "vgretex3d") r = TM.tex3D(h, f(1), f(2), f(3));
    else if (m == "vgresurf2dread") TM.surf2Dread(h, r, n(1), n(2));
    else if (m == "vgretex1dlayered") r = TM.tex1DLayered(h, f(1), n(2));
    else if (m == "vgretex2dlayered") r = TM.tex2DLayered(h, f(1), f(2), n(3));
    else if (m == "vgretex2dlayeredlod") r = TM.tex2DLayeredLod(h, f(1), f(2), n(3), f(4));
    else if (m == "vgretexcubemap") r = TM.texCubemap(h, f(1), f(2), f(3));
    else if (m == "vgretexcubemaplayered") r = TM.texCubemapLayered(h, f(1), f(2), f(3), n(4));
    else if (m == "vgretex1dchan") r = TM.tex1DChan(h, f(1), (unsigned)n(2));
    else if (m == "vgretex2dchan") r = TM.tex2DChan(h, f(1), f(2), (unsigned)n(3));
    else if (m == "vgretex3dchan") r = TM.tex3DChan(h, f(1), f(2), f(3), (unsigned)n(4));
    else if (m == "vgretex2dlod") r = TM.tex2DLod(h, f(1), f(2), f(3));
    else return fault(t, "unsupported instruction");
    t.regs[t.regBase + (size_t)op.d[0].slot] = fromF32(r);
}

// In-house device printf (codegen emitPrintf): vgreprintf.<k1>.<k2>… x<fmt-hex>, a1, a2, …
// with k ∈ s32 u32 s64 u64 f64 p64 str (str operands are x<hex> literals).
void PtxInterpreter::inTreePrintf(Thread& t, int tid, const PtxOp& op) {
    using ::vgre::common::PrintfArg;
    const PtxInstr& ins = kernel_->code[(size_t)t.pc];
    std::string fmt;
    if (!::vgre::common::decodePtxString(ins.args[0], fmt)) return fault(t, "malformed printf format");
    std::vector<std::string> strs;                                   // keeps decoded %s literals alive for the call
    std::vector<PrintfArg> av;
    strs.reserve(op.s.size());
    size_t at = ins.op.find('.');
    for (size_t k = 0; at != std::string::npos; ++k) {
        const size_t end = ins.op.find('.', at + 1);
        const std::string kind = ins.op.substr(at + 1, end == std::string::npos ? end : end - at - 1);
        at = end;
        if (k >= op.s.size()) return fault(t, "printf operand count mismatch");
        const uint64_t v = value(t, tid, op.s[k]);
        if (kind == "s32") av.push_back(PrintfArg::i32((int32_t)v));
        else if (kind == "u32") av.push_back(PrintfArg::u32((uint32_t)v));
        else if (kind == "s64") av.push_back(PrintfArg::i64((int64_t)v));
        else if (kind == "u64") av.push_back(PrintfArg::u64(v));
        else if (kind == "f64") av.push_back(PrintfArg::f64(asF64(v)));
        else if (kind == "p64") av.push_back(PrintfArg::ptr(v));
        else if (kind == "str") {
            strs.emplace_back();
            if (!::vgre::common::decodePtxString(ins.args[k + 1], strs.back())) return fault(t, "malformed printf string");
            av.push_back(PrintfArg::ptr((uint64_t)(uintptr_t)strs.back().c_str()));
        } else return fault(t, "unknown printf argument kind ." + kind);
    }
    ::vgre::common::devicePrintf(fmt, av.data(), av.size());
}

// ── The instruction set ───────────────────────────────────────────────────────

void PtxInterpreter::execOne(Thread& t, int tid) {
    const PtxOp& op = program_->code[(size_t)t.pc];
    if (op.pred >= 0 && (t.regs[t.regBase + (size_t)op.pred] != 0) == op.predNeg) { ++t.pc; return; }

    auto val = [&](size_t i) { return value(t, tid, op.s[i]); };
    auto set = [&](size_t i, uint64_t v, Ty ty) {
        if (op.d[i].kind == Operand::Reg) t.regs[t.regBase + (size_t)op.d[i].slot] = registerValue(v, ty);
    };
    auto fill = [&](size_t i, uint64_t v) {                          // …of a register that may be wider than the type
        if ((op.flags & kWide) && op.d[i].kind == Operand::Reg) t.regs[t.regBase + (size_t)op.d[i].slot] = (uint64_t)signExtend(v, tyBytes(op.ty));
        else set(i, v, op.ty);
    };
    auto put = [&](uint64_t v) { set(0, v, op.ty); };
    const int bits = tyBytes(op.ty) * 8;

    switch (op.op) {
        case Op::Nop: break;
        case Op::Ret: return ret(t, tid);
        case Op::Exit: t.done = true; releaseWarpIfReady(tid); return;
        case Op::Trap: return fault(t, "trap");
        case Op::Bra: t.pc = op.target; return;
        case Op::BrxIdx: {
            const auto& table = program_->tables[(size_t)op.target];
            const uint32_t i = (uint32_t)val(0);
            if (i >= table.size()) return fault(t, "branch index out of range");
            t.pc = table[i];
            return;
        }
        case Op::Call: return call(t, tid, op);

        // ── Synchronization ──
        case Op::BarSync:                                            // __syncthreads
            t.atBarrier = true;
            ++t.pc;
            releaseBarrierIfReady();
            return;
        case Op::BarRed:                                             // the release reads this instruction, so pc stays
            t.atBarrierRed = true;
            releaseBarrierRedIfReady();
            return;
        case Op::BarWarp:                                            // __syncwarp
            t.warpMask = op.s.empty() ? 0xffffffffu : (uint32_t)val(0);
            t.atWarpSync = true;
            ++t.pc;
            releaseWarpIfReady(tid);
            return;
        case Op::Shfl:                                               // parks offering its value; so do vote, redux, match
            t.shflVal = (uint32_t)val(0);
            t.warpMask = op.s.size() > 3 ? (uint32_t)val(3) : 0xffffffffu;
            t.atShfl = true;
            releaseWarpIfReady(tid);
            return;
        case Op::Vote: case Op::Redux: case Op::Match:
            t.warpMask = op.s.size() > 1 ? (uint32_t)val(1) : 0xffffffffu;
            t.atVote = true;
            releaseWarpIfReady(tid);
            return;
        case Op::ActiveMask: {                                       // the warp's lanes that have not exited
            const int base = tid - tid % 32, end = std::min(base + 32, (int)threads_.size());
            uint32_t mask = 0;
            for (int l = base; l < end; ++l) if (!threads_[(size_t)l].done) mask |= 1u << (l - base);
            put(mask);
            break;
        }
        case Op::Fence:
            // Blocks run on parallel host threads, so a device- or system-wide fence is a
            // real one; within a block, threads already see each other's accesses in order.
            std::atomic_thread_fence((op.flags & kBlock) ? std::memory_order_acq_rel : std::memory_order_seq_cst);
            break;
        case Op::Nanosleep: std::this_thread::sleep_for(std::chrono::nanoseconds((uint32_t)val(0))); break;

        // ── Memory ──
        case Op::Mov: {
            if (op.d.size() <= 1 && op.s.size() <= 1) { put(val(0)); break; }
            // Packs `{lo, hi}` into one register, or takes one apart.
            const int total = tyBytes(op.ty), from = total / (int)op.s.size(), to = total / (int)op.d.size();
            uint64_t v = 0;
            for (size_t i = 0; i < op.s.size(); ++i) v |= zeroExtend(val(i), from) << (8 * from * (int)i);
            for (size_t i = 0; i < op.d.size(); ++i) set(i, v >> (8 * to * (int)i), to == 4 ? Ty::B32 : to == 2 ? Ty::B16 : to == 1 ? Ty::B8 : op.ty);
            break;
        }
        case Op::CvtaShared: {                                       // a generic address into shared memory is the host's
            const uint64_t base = (uint64_t)(uintptr_t)shared_.data(), v = val(0);
            put((op.flags & kTo) ? v - base : base + v);
            break;
        }
        case Op::CvtaLocal: {
            const uint64_t base = (uint64_t)(uintptr_t)t.memory.get() + program_->frameParamBytes, v = val(0);
            put((op.flags & kTo) ? v - base : base + v);
            break;
        }
        case Op::Isspacep: {
            const uint64_t a = val(0), sh = (uint64_t)(uintptr_t)shared_.data(), lo = (uint64_t)(uintptr_t)t.memory.get() + program_->frameParamBytes;
            const bool shared = a >= sh && a < sh + shared_.size(), local = t.memory && a >= lo && a < lo + program_->frameLocalBytes;
            put(op.space == Space::Shared ? shared : op.space == Space::Local ? local : !shared && !local);
            break;
        }
        case Op::Ld: {
            const size_t size = (size_t)tyBytes(op.ty);
            const uint8_t* p = locate(t, tid, op, size * op.d.size(), false);
            if (!p) return;
            uint64_t v[8] = {0};
            // One access per element: a value another block is storing is seen whole.
            for (size_t i = 0; i < op.d.size() && i < 8; ++i, p += size) {
                if (size == 4 && ((uintptr_t)p & 3) == 0) v[i] = *reinterpret_cast<const volatile uint32_t*>(p);
                else if (size == 8 && ((uintptr_t)p & 7) == 0) v[i] = *reinterpret_cast<const volatile uint64_t*>(p);
                else std::memcpy(&v[i], p, size);
            }
            for (size_t i = 0; i < op.d.size() && i < 8; ++i) fill(i, v[i]);
            if (op.flags & kAcquire) std::atomic_thread_fence(std::memory_order_acquire);
            break;
        }
        case Op::St: {
            const size_t size = (size_t)tyBytes(op.ty);
            uint8_t* p = locate(t, tid, op, size * op.s.size(), true);
            if (!p) return;
            if (op.flags & kRelease) std::atomic_thread_fence(std::memory_order_seq_cst);
            for (size_t i = 0; i < op.s.size(); ++i, p += size) {
                const uint64_t v = val(i);
                if (size == 4 && ((uintptr_t)p & 3) == 0) *reinterpret_cast<volatile uint32_t*>(p) = (uint32_t)v;
                else if (size == 8 && ((uintptr_t)p & 7) == 0) *reinterpret_cast<volatile uint64_t*>(p) = v;
                else std::memcpy(p, &v, size);
            }
            break;
        }
        case Op::Atom: {
            const size_t size = (size_t)tyBytes(op.ty);
            uint8_t* p = locate(t, tid, op, size, true);
            if (!p) return;
            if ((uintptr_t)p % size) return fault(t, "misaligned atomic access");
            const uint64_t old = readModifyWrite(p, op, val(0), op.s.size() > 1 ? val(1) : 0);
            if (!op.d.empty()) put(old);
            break;
        }
        case Op::Multimem: {
            const bool load = op.mode == 0;
            const size_t size = (size_t)tyBytes(op.ty), n = load ? op.d.size() : op.s.size();
            const uint64_t addr = value(t, tid, op.base) + (uint64_t)op.off;
            thread_local std::vector<void*> memory;                  // one device's each
            const auto lookup = vgre::core::MemoryManager::multicastLookup.load(std::memory_order_acquire);
            if (addr % size) return fault(t, "misaligned multimem access");
            if (!lookup || !lookup((const void*)(uintptr_t)addr, size * n, memory)) {
                char hex[32];
                std::snprintf(hex, sizeof(hex), "0x%llx", (unsigned long long)addr);
                return fault(t, std::string("no memory is bound to multicast address ") + hex);
            }
            const auto each = [&](size_t device, size_t i) { return static_cast<uint8_t*>(memory[device]) + i * size; };
            const auto read = [&](const uint8_t* p) -> uint64_t {
                return size == 4 ? *reinterpret_cast<const volatile uint32_t*>(p) : size == 8 ? *reinterpret_cast<const volatile uint64_t*>(p)
                                 : *reinterpret_cast<const volatile uint16_t*>(p);
            };
            if (op.flags & kRelease) std::atomic_thread_fence(std::memory_order_seq_cst);
            if (load) {
                uint64_t v[8] = {0};
                for (size_t i = 0; i < n && i < 8; ++i) {
                    v[i] = read(each(0, i));
                    for (size_t device = 1; device < memory.size(); ++device) v[i] = reduced(v[i], read(each(device, i)), op);
                }
                for (size_t i = 0; i < n && i < 8; ++i) fill(i, v[i]);
                if (op.flags & kAcquire) std::atomic_thread_fence(std::memory_order_acquire);
                break;
            }
            for (size_t device = 0; device < memory.size(); ++device)
                for (size_t i = 0; i < n; ++i) {
                    uint8_t* const p = each(device, i);
                    const uint64_t v = val(i);
                    if (op.mode == 2) reduceInPlace(p, op, v);
                    else if (size == 4) *reinterpret_cast<volatile uint32_t*>(p) = (uint32_t)v;
                    else if (size == 8) *reinterpret_cast<volatile uint64_t*>(p) = v;
                    else *reinterpret_cast<volatile uint16_t*>(p) = (uint16_t)v;
                }
            break;
        }
        case Op::Alloca: {
            const size_t align = std::max<size_t>(op.s.size() > 1 ? (size_t)val(1) : 8, 1), size = (size_t)zeroExtend(val(0), tyBytes(op.ty));
            const size_t at = (t.localTop + align - 1) / align * align;
            if (size > program_->frameLocalBytes || at + size > program_->frameLocalBytes) return fault(t, "stack overflow");
            t.localTop = at + size;
            put(at);
            break;
        }
        case Op::StackSave: put(t.localTop); break;
        case Op::StackRestore: t.localTop = std::min((size_t)zeroExtend(val(0), tyBytes(op.ty)), program_->frameLocalBytes); break;

        // ── Arithmetic ──
        case Op::Add: case Op::Sub: case Op::Mul: case Op::Mad: case Op::Div: case Op::Rem: case Op::Min: case Op::Max: case Op::Sad:
        case Op::Sqrt: case Op::Rsqrt: case Op::Rcp: case Op::Ex2: case Op::Lg2: case Op::Sin: case Op::Cos: case Op::Tanh: case Op::Atan:
        case Op::Asin: case Op::Acos: case Op::Cbrt: case Op::Erf: case Op::Atan2: {
            const uint64_t a = val(0), b = op.s.size() > 1 ? val(1) : 0, c = op.s.size() > 2 ? val(2) : 0;
            if (tyFloat(op.ty)) { put(floatArithmetic(a, b, c, op, op.ty)); break; }
            if (tyHalf(op.ty) != Ty::None) { put(eachHalf(a, b, c, floatArithmetic, op, tyHalf(op.ty))); break; }
            if (op.ty == Ty::U16x2 || op.ty == Ty::S16x2) { put(eachHalf(a, b, c, halfInt, op, op.ty == Ty::S16x2 ? Ty::S16 : Ty::U16)); break; }
            const uint64_t r = integerArithmetic(a, b, c, op, t.carry);
            if ((op.flags & kWide) && (op.op == Op::Mul || op.op == Op::Mad))   // twice as wide
                set(0, r, op.ty == Ty::U16 ? Ty::U32 : op.ty == Ty::S16 ? Ty::S32 : Ty::U64);
            else put(r);
            break;
        }
        case Op::Mul24: case Op::Mad24: {
            const bool sgn = tySigned(op.ty);
            auto low24 = [&](uint64_t v) { return sgn ? (int64_t)(int32_t)((uint32_t)v << 8) >> 8 : (int64_t)(v & 0xffffff); };
            const int64_t p = low24(val(0)) * low24(val(1));
            const uint64_t r = (op.flags & kHi) ? (uint64_t)(p >> 16) : (uint64_t)p;
            put(op.op == Op::Mad24 ? r + val(2) : r);
            break;
        }
        case Op::Neg: case Op::Abs: {
            const uint64_t a = val(0);
            // On floating point only the sign bit changes, a NaN's too.
            if (tyFloat(op.ty) || tyHalf(op.ty) != Ty::None) {
                const uint64_t sign = tyHalf(op.ty) != Ty::None ? 0x80008000ull : (uint64_t)1 << (bits - 1);
                uint64_t r = op.op == Op::Neg ? a ^ sign : a & ~sign;
                if ((op.flags & kFtz) && op.ty == Ty::F32) r = fromDouble(flushed(asF32(r), op.ty), op.ty);
                put(r);
            } else if (op.ty == Ty::U16x2 || op.ty == Ty::S16x2) put(eachHalf(a, 0, 0, halfInt, op, op.ty == Ty::S16x2 ? Ty::S16 : Ty::U16));
            else {
                const int64_t x = widened(a, op.ty);
                put(op.op == Op::Neg || x < 0 ? (uint64_t)0 - (uint64_t)x : (uint64_t)x);
            }
            break;
        }
        case Op::Copysign: {
            const uint64_t sign = (uint64_t)1 << (bits - 1);
            put((val(0) & sign) | (val(1) & ~sign));
            break;
        }
        case Op::Dp4a: case Op::Dp2a: {
            const uint64_t a = val(0), b = val(1);
            int64_t sum = 0;
            const bool sa = tySigned(op.ty2), sb = op.mode != 0;
            auto field = [](uint64_t v, int i, int w, bool s) { v >>= i * w; return s ? (w == 8 ? (int64_t)(int8_t)v : (int64_t)(int16_t)v) : (int64_t)(v & (w == 8 ? 0xff : 0xffff)); };
            if (op.op == Op::Dp4a) for (int i = 0; i < 4; ++i) sum += field(a, i, 8, sa) * field(b, i, 8, sb);
            else for (int i = 0; i < 2; ++i) sum += field(a, i, 16, sa) * field(b, i + ((op.flags & kHi) ? 2 : 0), 8, sb);
            sum += widened(val(2), op.ty);
            if (op.flags & kSat) sum = tySigned(op.ty) ? std::max<int64_t>(INT32_MIN, std::min<int64_t>(INT32_MAX, sum)) : std::max<int64_t>(0, std::min<int64_t>(UINT32_MAX, sum));
            put((uint64_t)sum);
            break;
        }

        // ── Bits ──
        case Op::And: put(val(0) & val(1)); break;
        case Op::Or:  put(val(0) | val(1)); break;
        case Op::Xor: put(val(0) ^ val(1)); break;
        case Op::Not: put(op.ty == Ty::Pred ? !val(0) : ~val(0)); break;
        case Op::Cnot: put(zeroExtend(val(0), tyBytes(op.ty)) == 0); break;
        case Op::Lop3: {
            const uint32_t a = (uint32_t)val(0), b = (uint32_t)val(1), c = (uint32_t)val(2), lut = (uint32_t)val(3);
            uint32_t r = 0;
            for (int i = 0; i < 8; ++i) if ((lut >> i) & 1) r |= ((i & 4) ? a : ~a) & ((i & 2) ? b : ~b) & ((i & 1) ? c : ~c);
            put(r);
            if (op.d.size() > 1) set(1, combined(op.boolOp, r != 0, op.s.size() > 4 && val(4)), Ty::Pred);
            break;
        }
        case Op::Shl: {                                              // amounts past the width leave nothing
            const uint32_t n = (uint32_t)val(1);
            put(n >= (uint32_t)bits ? 0 : val(0) << n);
            break;
        }
        case Op::Shr: {
            const uint32_t n = std::min((uint32_t)val(1), (uint32_t)bits);
            const int64_t a = widened(val(0), op.ty);
            put(n >= (uint32_t)bits ? (tySigned(op.ty) && a < 0 ? ~0ull : 0) : tySigned(op.ty) ? (uint64_t)(a >> n) : (uint64_t)a >> n);
            break;
        }
        case Op::Shf: {                                              // a: the low, b: the high word
            const uint64_t both = (uint64_t)(uint32_t)val(1) << 32 | (uint32_t)val(0);
            const uint32_t n = (op.flags & kWrap) ? (uint32_t)val(2) & 31 : std::min((uint32_t)val(2), 32u);
            put((op.flags & kLeft) ? (both << n) >> 32 : both >> n);
            break;
        }
        case Op::Popc: set(0, (uint64_t)popcountBits(val(0), bits), Ty::U32); break;
        case Op::Clz: set(0, (uint64_t)clzBits(val(0), bits), Ty::U32); break;
        case Op::Brev: put(brevBits(val(0), bits)); break;
        case Op::Bfind: {
            int64_t a = widened(val(0), op.ty);
            if (tySigned(op.ty) && a < 0) a = ~a;
            const int lead = clzBits((uint64_t)a, bits);
            set(0, lead == bits ? 0xffffffffu : (uint64_t)((op.flags & kShiftAmt) ? lead : bits - 1 - lead), Ty::U32);
            break;
        }
        case Op::Fns: put(nthSet((uint32_t)val(0), (uint32_t)val(1), (int32_t)val(2))); break;
        case Op::Bfe: put(bitField(val(0), (uint32_t)val(1), (uint32_t)val(2), op.ty)); break;
        case Op::Bfi: {
            const uint32_t pos = (uint32_t)val(2) & 0xff, len = (uint32_t)val(3) & 0xff;
            uint64_t mask = 0;
            for (uint32_t i = pos; i < pos + len && i < (uint32_t)bits; ++i) mask |= (uint64_t)1 << i;
            const uint64_t a = val(0), b = val(1);
            put(mask ? ((a << pos) & mask) | (b & ~mask) : b);
            break;
        }
        case Op::Bmsk: {                                             // len ones from pos on
            uint32_t pos = (uint32_t)val(0), len = (uint32_t)val(1);
            if (op.flags & kWrap) { pos &= 31; len &= 31; }
            const uint64_t ones = len >= 32 ? 0xffffffffull : ((uint64_t)1 << len) - 1;
            put(pos >= 32 ? 0 : ones << pos);
            break;
        }
        case Op::Szext: {                                            // the low n bits, extended
            uint32_t n = (uint32_t)val(1);
            n = (op.flags & kWrap) ? n & 31 : std::min(n, 32u);
            const uint32_t a = (uint32_t)val(0);
            put(n == 32 ? a : n == 0 ? 0 : tySigned(op.ty) ? (uint64_t)(int64_t)((int32_t)(a << (32 - n)) >> (32 - n)) : a & ((1u << n) - 1));
            break;
        }
        case Op::Prmt: {
            const bool two = op.s.size() > 2;
            put(permuted((uint32_t)val(0), two ? (uint32_t)val(1) : 0, (uint32_t)val(two ? 2 : 1), op.mode));
            break;
        }

        // ── Comparison and selection ──
        case Op::Set: case Op::Setp: {
            bool r;
            const uint64_t a = val(0), b = val(1);
            if (const Ty half = tyHalf(op.ty2); half != Ty::None) {   // p: of the lower half, q: of the upper one
                const bool c = op.boolOp != Bool::None && val(2);
                for (size_t i = 0; i < op.d.size() && i < 2; ++i)
                    set(i, combined(op.boolOp, compareFloats(op.cmp, toDouble((a >> (16 * i)) & 0xffff, half), toDouble((b >> (16 * i)) & 0xffff, half)), c), Ty::Pred);
                break;
            }
            if (tyFloat(op.ty2)) {
                double x = toDouble(a, op.ty2), y = toDouble(b, op.ty2);
                if (op.flags & kFtz) { x = flushed(x, op.ty2); y = flushed(y, op.ty2); }
                r = compareFloats(op.cmp, x, y);
            } else if (tySigned(op.ty2)) r = compareInts<int64_t>(op.cmp, widened(a, op.ty2), widened(b, op.ty2));
            else r = compareInts<uint64_t>(op.cmp, zeroExtend(a, tyBytes(op.ty2)), zeroExtend(b, tyBytes(op.ty2)));
            const bool other = op.boolOp != Bool::None && val(2);
            const bool d = combined(op.boolOp, r, other);
            if (op.op == Op::Setp) {
                set(0, d, Ty::Pred);
                if (op.d.size() > 1) set(1, combined(op.boolOp, !r, other), Ty::Pred);
            } else put(!d ? 0 : tyFloat(op.ty) ? fromDouble(1.0, op.ty) : ~0ull);
            break;
        }
        case Op::Selp: put(val(2) ? val(0) : val(1)); break;
        case Op::Slct: {
            bool first;
            if (tyFloat(op.ty2)) { double c = toDouble(val(2), op.ty2); if (op.flags & kFtz) c = flushed(c, op.ty2); first = c >= 0; }
            else first = widened(val(2), Ty::S32) >= 0;
            put(first ? val(0) : val(1));
            break;
        }
        case Op::Testp: {
            const double x = toDouble(val(0), op.ty);
            const bool normal = op.ty == Ty::F32 ? std::isnormal(asF32(val(0))) : std::isnormal(x);
            const bool r = op.mode == 0 ? std::isfinite(x) : op.mode == 1 ? std::isinf(x) : op.mode == 2 ? !std::isnan(x) : op.mode == 3 ? std::isnan(x)
                         : op.mode == 4 ? normal : x != 0 && std::isfinite(x) && !normal;
            set(0, r, Ty::Pred);
            break;
        }
        case Op::Cvt:
            if (const Ty half = tyHalf(op.ty); half != Ty::None) {   // two f32, the first into the upper half
                PtxOp one = op;
                one.ty = half;
                put(convert(val(0), one) << 16 | (convert(val(1), one) & 0xffff));
            } else fill(0, convert(val(0), op));
            break;
        case Op::Video: put(videoResult(op, (uint32_t)val(0), (uint32_t)val(1), op.s.size() > 2 ? (uint32_t)val(2) : 0)); break;
        case Op::Getctarank: put(0); break;

        case Op::Tex: case Op::Tld4: case Op::Txq: case Op::Suq: case Op::Suld: case Op::Sust: texture(t, tid, op); break;
        case Op::VgreTex: inTreeTexture(t, tid, op); break;
        case Op::VgrePrintf: inTreePrintf(t, tid, op); break;
    }
    if (!faulted_) ++t.pc;
}

}  // namespace debug
}  // namespace vgre
