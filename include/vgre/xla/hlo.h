// VGRE  execution engine.  docs/missingFeatures.md §4.2.
//
// The compute core of an XLA/PJRT backend: an explicit HLO computation graph and
// an interpreter that evaluates it. JAX / TensorFlow / PyTorch-XLA all lower to
// HLO (StableHLO), so this is the engine they ultimately dispatch into. This
// header defines the IR + evaluator; the PJRT C ABI shim and StableHLO→HLO
// translation are layered on top (subsequent steps).
//
// Compute tensors are row-major dense float32. I32/I64 payloads are retained
// exactly through value-preserving HLO transforms and index operands. Semantics
// follow XLA HLO: ops are
// explicit (no implicit broadcasting — use the Broadcast op).
#ifndef VGRE_XLA_HLO_H
#define VGRE_XLA_HLO_H

#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "vgre/xla/half.h"
#include "vgre/xla/quant.h"

namespace vgre {
namespace xla {

class HloModule;  // forward decl: While embeds cond/body sub-computations

struct Shape {
    std::vector<int64_t> dims;
    int64_t numel() const {
        int64_t n = 1;
        for (int64_t d : dims) n *= d;
        return dims.empty() ? 1 : n;
    }
    int64_t rank() const { return static_cast<int64_t>(dims.size()); }
    bool operator==(const Shape& o) const { return dims == o.dims; }
};

// Storage element type. Compute is always done in f32 (the evaluator reads
// every operand as f32); the narrow formats exist so large read-only tensors —
// model weights — stay at native width in RAM: bf16/f16 → 16 GB for an 8B model,
// int4 (Q4_0/Q4_1) → ~4.5 GB, vs 32 GB fp32. A narrow parameter is decompressed
// to f32 only transiently, when the op consuming it runs, then freed by the
// engine's liveness-based buffer reuse. Q*_* are ggml/GGUF block formats.
// U32: unsigned 32-bit integers, held as their values (0 .. 2^32 - 1) in the int64 payload;
// U64: unsigned 64-bit integers, held as their bit patterns in the int64 payload;
// I8 / U8 / I16 / U16: 8- and 16-bit integers, held as their values in the int64 payload.
// (New types are appended: serialized blobs store the ordinal.)
enum class DType { F32, F16, BF16, Q8_0, Q4_0, Q4_1, Q4_K, Q6_K, I32, I64, U32, U64, I8, U8, I16, U16 };
// Width in bits of an exact integer type; 0 for every other type.
inline int integerTypeBits(DType dtype) {
    switch (dtype) {
        case DType::I8: case DType::U8: return 8;
        case DType::I16: case DType::U16: return 16;
        case DType::I32: case DType::U32: return 32;
        case DType::I64: case DType::U64: return 64;
        default: return 0;
    }
}
inline bool isIndexIntegerType(DType dtype) { return integerTypeBits(dtype) != 0; }
inline bool isUnsignedIntegerType(DType dtype) {
    return dtype == DType::U8 || dtype == DType::U16 || dtype == DType::U32 || dtype == DType::U64;
}
// The payload range of an exact integer type narrower than 64 bits (its values);
// false for 64-bit and non-integer types (every int64 payload is valid there).
inline bool integerPayloadRange(DType dtype, int64_t& lo, int64_t& hi) {
    const int bits = integerTypeBits(dtype);
    if (bits == 0 || bits == 64) return false;
    if (isUnsignedIntegerType(dtype)) { lo = 0; hi = (int64_t)((1ULL << bits) - 1); }
    else { lo = -(int64_t)(1ULL << (bits - 1)); hi = (int64_t)((1ULL << (bits - 1)) - 1); }
    return true;
}
// The value an exact integer payload entry stands for, as a float.
inline float exactIntegerToFloat(int64_t v, DType t) {
    return t == DType::U64 ? static_cast<float>(static_cast<uint64_t>(v)) : static_cast<float>(v);
}

inline int ggmlTypeOf(DType d) {
    switch (d) { case DType::Q8_0: return 8; case DType::Q4_0: return 2;
                 case DType::Q4_1: return 3; case DType::Q4_K: return 12;
                 case DType::Q6_K: return 14; default: return -1; }
}
inline bool isQuant(DType d) { return ggmlTypeOf(d) >= 0; }

// Dense row-major tensor. The primary payload is `data` (F32), `half`
// (F16/BF16 codes), `quant` (ggml blocks), or an exact I32/I64 vector. When
// exact integers are materialized as F32, their original-width payload remains
// as a sidecar for index-consuming operations.
struct Literal {
    Shape shape;
    std::vector<float> data;          // valid iff dtype == F32
    DType dtype = DType::F32;
    std::vector<uint16_t> half;       // valid iff dtype == F16 or BF16
    std::vector<uint8_t> quant;       // valid iff dtype is a Q*_* block format
    std::vector<int32_t> integer32Data; // exact I32 payload; retained as F32 sidecar when needed
    std::vector<int64_t> integerData;   // exact I64 payload or F32 sidecar when needed
    DType exactIntegerDtype = DType::F32; // source type of exact integer sidecar; F32 means absent

    static Literal scalar(float v) { return Literal{Shape{{}}, {v}}; }
    static Literal r1(std::vector<float> v) { Shape s{{(int64_t)v.size()}}; return Literal{s, std::move(v)}; }
    static Literal make(Shape s, std::vector<float> d) { return Literal{std::move(s), std::move(d)}; }
    static Literal makeI32(Shape s, std::vector<int32_t> d) {
        Literal out; out.shape = std::move(s); out.dtype = DType::I32;
        out.integer32Data = std::move(d);
        out.exactIntegerDtype = DType::I32;
        return out;
    }
    static Literal makeI64(Shape s, std::vector<int64_t> d) {
        Literal out; out.shape = std::move(s); out.dtype = DType::I64;
        out.integerData = std::move(d);
        out.exactIntegerDtype = DType::I64;
        return out;
    }
    static Literal makeU32(Shape s, const std::vector<uint32_t>& d) {
        Literal out; out.shape = std::move(s); out.dtype = DType::U32;
        out.integerData.assign(d.begin(), d.end());
        out.exactIntegerDtype = DType::U32;
        return out;
    }
    static Literal makeU64(Shape s, const std::vector<uint64_t>& d) {
        Literal out; out.shape = std::move(s); out.dtype = DType::U64;
        out.integerData.reserve(d.size());
        for (uint64_t v : d) out.integerData.push_back(static_cast<int64_t>(v));   // the bits
        out.exactIntegerDtype = DType::U64;
        return out;
    }

    // Any exact integer type from its payload values (range-checked).
    static Literal makeInteger(DType t, Shape s, std::vector<int64_t> values) {
        Literal out; out.shape = std::move(s); out.dtype = t;
        out.setExactIntegerValues(t, std::move(values));
        return out;
    }

    DType exactIntegerType() const {
        return isIndexIntegerType(dtype) ? dtype : exactIntegerDtype;
    }
    bool hasExactIntegerPayload() const {
        const DType exactType = exactIntegerType();
        return exactType == DType::I32
            ? integer32Data.size() == (size_t)shape.numel()
            : isIndexIntegerType(exactType) && integerData.size() == (size_t)shape.numel();
    }
    int64_t exactIntegerAt(size_t index) const {
        if (index >= (size_t)shape.numel() || !hasExactIntegerPayload())
            throw std::out_of_range("exact integer tensor index out of range");
        return exactIntegerType() == DType::I32
            ? static_cast<int64_t>(integer32Data[index]) : integerData[index];
    }
    void setExactIntegerValues(DType sourceType, std::vector<int64_t> values) {
        if (!isIndexIntegerType(sourceType) || values.size() != (size_t)shape.numel())
            throw std::invalid_argument("exact integer payload does not match tensor shape/type");
        exactIntegerDtype = sourceType;
        integer32Data.clear();
        integerData.clear();
        if (sourceType == DType::I32) {
            integer32Data.reserve(values.size());
            for (int64_t value : values) {
                if (value < std::numeric_limits<int32_t>::min() ||
                    value > std::numeric_limits<int32_t>::max())
                    throw std::overflow_error("exact I32 payload value is out of range");
                integer32Data.push_back(static_cast<int32_t>(value));
            }
        } else {
            int64_t lo = 0, hi = 0;
            if (integerPayloadRange(sourceType, lo, hi))
                for (int64_t value : values)
                    if (value < lo || value > hi)
                        throw std::overflow_error("exact integer payload value is out of its type's range");
            integerData = std::move(values);
        }
    }

    int64_t numel() const {
        switch (dtype) {
            case DType::F32:  return (int64_t)data.size();
            case DType::F16:
            case DType::BF16: return (int64_t)half.size();
            case DType::I32:  return (int64_t)integer32Data.size();
            case DType::I64: case DType::U32: case DType::U64:
            case DType::I8: case DType::U8: case DType::I16: case DType::U16:
                return (int64_t)integerData.size();
            default:          return shape.numel();  // quantized: count from shape
        }
    }
    bool isF32() const { return dtype == DType::F32; }

    // Dequantizing element accessor (works for any dtype).
    float at(int64_t i) const {
        switch (dtype) {
            case DType::F32:  return data[(size_t)i];
            case DType::BF16: return bf16_to_f32(half[(size_t)i]);
            case DType::F16:  return f16_to_f32(half[(size_t)i]);
            case DType::I32:  return static_cast<float>(integer32Data[(size_t)i]);
            case DType::I64: case DType::U32:
            case DType::I8: case DType::U8: case DType::I16: case DType::U16:
                return static_cast<float>(integerData[(size_t)i]);
            case DType::U64:  return static_cast<float>(static_cast<uint64_t>(integerData[(size_t)i]));
            default: {  // quantized: dequant the containing block, return element
                const int gt = ggmlTypeOf(dtype);
                const int be = quantBlockElems(gt);
                const int64_t b = i / be;
                float blk[kQK_K];  // large enough for both 32- and 256-weight blocks
                dequantBlock(gt, quant.data() + b * quantBlockBytes(gt), be, blk);
                return blk[i % be];
            }
        }
    }

    // Bytes of tensor payload actually held (the memory-footprint metric).
    size_t storageBytes() const {
        switch (dtype) {
            case DType::F32:  return data.size() * sizeof(float) +
                                     integer32Data.size() * sizeof(int32_t) +
                                     integerData.size() * sizeof(int64_t);
            case DType::F16:
            case DType::BF16: return half.size() * sizeof(uint16_t);
            case DType::I32:  return integer32Data.size() * sizeof(int32_t);
            case DType::I64:  return integerData.size() * sizeof(int64_t);
            case DType::U32:  return integerData.size() * sizeof(uint32_t);
            case DType::U64:  return integerData.size() * sizeof(uint64_t);
            case DType::I8: case DType::U8: case DType::I16: case DType::U16:
                return integerData.size() * (size_t)(integerTypeBits(dtype) / 8);
            default:          return quant.size();
        }
    }

    // Materialize an f32 copy (identity-copy when already f32). The evaluator
    // calls this so the compute path never has to know about narrow formats.
    Literal toF32() const {
        if (dtype == DType::F32) return *this;
        Literal o; o.shape = shape; o.dtype = DType::F32;
        const int64_t n = numel();
        o.data.resize((size_t)n);
        if (isIndexIntegerType(dtype)) {
            o.exactIntegerDtype = dtype;
            if (dtype == DType::I32) o.integer32Data = integer32Data;
            else o.integerData = integerData;
            for (int64_t i = 0; i < n; ++i) {
                const int64_t exact = dtype == DType::I32
                    ? static_cast<int64_t>(integer32Data[(size_t)i])
                    : integerData[(size_t)i];
                o.data[(size_t)i] = exactIntegerToFloat(exact, dtype);
            }
            // Keep the exact source alongside the compute view so Gather can
            // consume integer indices without a lossy float round-trip.
        } else if (dtype == DType::BF16 || dtype == DType::F16) {
            for (int64_t i = 0; i < n; ++i) o.data[(size_t)i] = at(i);
        } else {  // quantized — bulk dequant
            dequantBlock(ggmlTypeOf(dtype), quant.data(), n, o.data.data());
        }
        return o;
    }

    // Compress an f32 Literal to bf16/f16 storage (round-to-nearest-even).
    Literal toBF16() const {
        Literal src = toF32();
        Literal o; o.shape = src.shape; o.dtype = DType::BF16;
        o.half.resize(src.data.size());
        for (size_t i = 0; i < src.data.size(); ++i) o.half[i] = f32_to_bf16(src.data[i]);
        return o;
    }
    Literal toF16() const {
        Literal src = toF32();
        Literal o; o.shape = src.shape; o.dtype = DType::F16;
        o.half.resize(src.data.size());
        for (size_t i = 0; i < src.data.size(); ++i) o.half[i] = f32_to_f16(src.data[i]);
        return o;
    }
};

enum class HloOp {
    Parameter, Constant, Iota,
    Add, Subtract, Multiply, Divide, Maximum, Minimum, Power,
    Negate, Exp, Log, Tanh, Abs, Rsqrt, Sqrt, Sign, Floor, Ceil, Logistic,
    Compare, Select,
    Broadcast, Reshape, Transpose,
    Dot, Reduce,
    DotGeneral, Concatenate, Slice, Pad, Convolution, Gather, ReduceWindow,
    Erf, Erfc, Cos, Sin,  // appended (keep ordinals of earlier ops stable)
    While, Tuple, GetTupleElement, DynamicSlice, DynamicUpdateSlice,  // control flow
    Reverse,
    Sort, ReduceGeneral, And, Or, Xor, Not,  // sort/argmax + boolean ops
    Scatter, IsFinite, RoundNearestEven, RoundNearestAfz,
    Convert,   // element type conversion: target in param_dtype (F32 or any exact integer type)
    Remainder, // x - trunc(x / y) * y: fmod for floats (the dividend's sign), C % for integers
    // integer shifts (exact integer operands; a shift amount >= the bit width gives 0, or
    // the sign for an arithmetic right shift)
    ShiftLeft, ShiftRightArithmetic, ShiftRightLogical,
    BitcastConvert,   // same-width bit reinterpretation: F32 <-> I32 / U32, or between integer types of one width
    ErfInv,           // inverse error function (Giles' single-precision approximation, as XLA)
};

struct HloInstruction {
    HloOp op;
    Shape shape;                       // output shape
    std::vector<int> operands;         // indices into HloModule instruction list

    // op-specific attributes
    int         param_index = 0;       // Parameter
    DType       param_dtype = DType::F32; // Runtime input storage type
    Literal     literal;               // Constant
    int64_t     iota_dim = 0;          // Iota
    std::vector<int64_t> dimensions;   // Broadcast(broadcast_dims) / Reduce(dims) / Transpose(perm)
    std::string compare_dir;           // Compare: "GT","GE","LT","LE","EQ","NE"
    std::string reduce_kind;           // Reduce: "sum","max","min","prod"
    float       init_value = 0.0f;     // Reduce init

    // DotGeneral: paired batch/contracting dimension lists for lhs & rhs.
    std::vector<int64_t> lhs_batch, rhs_batch, lhs_contract, rhs_contract;
    // Slice: per-dim [start, limit) with stride.
    std::vector<int64_t> slice_starts, slice_limits, slice_strides;
    // Pad: per-dim low/high edge padding + interior padding; pad_value fills.
    std::vector<int64_t> pad_low, pad_high, pad_interior;
    float       pad_value = 0.0f;
    int64_t     concat_dim = 0;        // Concatenate dimension (operands are the inputs)
    // Convolution dimension numbers (general layout) + window config.
    int64_t     conv_in_batch = 0, conv_in_feat = 0, conv_k_out = 0, conv_k_in = 0,
                conv_out_batch = 0, conv_out_feat = 0;
    std::vector<int64_t> conv_in_spatial, conv_k_spatial, conv_out_spatial;
    std::vector<int64_t> conv_strides, conv_pad_low, conv_pad_high, conv_lhs_dil, conv_rhs_dil;
    int64_t     conv_groups = 1;
    // Gather: operands = {operand, start_indices}; dimension numbers follow XLA.
    std::vector<int64_t> gather_offset_dims, gather_collapsed, gather_start_map, gather_slice_sizes;
    // StableHLO Gather batching pairs dimensions in the operand and indices.
    std::vector<int64_t> gather_operand_batching_dims, gather_start_indices_batching_dims;
    int64_t     gather_index_vector_dim = 0;
    // ReduceWindow: operands = {input, init}; reduce_kind is the combiner.
    std::vector<int64_t> rw_window_dims, rw_window_strides, rw_pad_low, rw_pad_high,
                         rw_base_dil, rw_window_dil;
    // Control flow: While embeds subs[0]=cond, subs[1]=body (each a self-contained
    // module whose parameters are the loop-carried values). Tuple/GetTupleElement
    // carry multiple values; DynamicSlice/Update take scalar start operands.
    std::vector<std::shared_ptr<HloModule>> subs;
    int64_t     gte_index = 0;          // GetTupleElement
    std::vector<int64_t> dyn_slice_sizes;  // DynamicSlice
    int64_t     sort_dim = 0;           // Sort dimension; ReduceGeneral n-ary via operands
    // Scatter (inverse of Gather; operands = {operand, indices, updates}, subs[0]=combiner)
    std::vector<int64_t> scatter_update_window_dims, scatter_inserted_window_dims, scatter_dims_to_operand;
    int64_t     scatter_index_vector_dim = 0;
};

class HloModule {
public:
    // Append an instruction; returns its index. Operands must already be added.
    int add(HloInstruction inst);
    void setRoot(int idx) { root_ = idx; }
    int root() const { return root_; }
    size_t size() const { return instrs_.size(); }
    const HloInstruction& instr(int i) const { return instrs_[i]; }
    HloInstruction& instr(int i) { return instrs_[i]; }

    // Evaluate the module given parameter literals (indexed by Parameter.param_index).
    // Returns the root instruction's literal.
    Literal evaluate(const std::vector<Literal>& params) const;
    // Like evaluate() but returns all root values (the root may be a Tuple, e.g. a
    // while-body that yields several loop-carried tensors).
    std::vector<Literal> evaluateMulti(const std::vector<Literal>& params) const;
    // Scalar materializing evaluator used for differential checks and debugging.
    // Production evaluation fuses safe single-use elementwise regions by default.
    Literal evaluateUnfused(const std::vector<Literal>& params) const;
    // The same, taking the parameters over: an f32 parameter's buffer becomes the
    // Parameter value instead of being copied (inputs that are large or many — model
    // weights, activations, a While loop's carried state — then cost no copy per call).
    Literal evaluate(std::vector<Literal>&& params) const;
    std::vector<Literal> evaluateMulti(std::vector<Literal>&& params) const;

    // Structural validation: operands reference earlier instructions (the graph is
    // a topologically-ordered DAG), parameter/root indices are in range, and all
    // sub-computations validate. Returns false with a message on the first problem.
    bool validate(std::string& err) const;
    // The exact integer type (I32 / I64, or F32 for none) of every instruction's value,
    // as validation infers it; false with a message on an inconsistent module.
    bool exactTypes(std::vector<DType>& types, std::string& err) const;

    // ── builder conveniences (return the new instruction index) ──
    int parameter(int index, Shape shape, DType dtype = DType::F32);
    int constant(Literal lit);
    int binary(HloOp op, int lhs, int rhs);                 // shape from lhs
    int unary(HloOp op, int x);
    int broadcast(int x, Shape out, std::vector<int64_t> bdims);
    int reshape(int x, Shape out);
    int transpose(int x, std::vector<int64_t> perm);
    int dot(int lhs, int rhs);                              // 2D matmul [M,K]·[K,N]
    int reduce(int x, std::vector<int64_t> dims, const std::string& kind, float init);
    int compare(int lhs, int rhs, const std::string& dir);
    int select(int pred, int on_true, int on_false);
    // General batched contraction; `out` is the result shape (computed by caller).
    int dotGeneral(int lhs, int rhs, std::vector<int64_t> lb, std::vector<int64_t> rb,
                   std::vector<int64_t> lc, std::vector<int64_t> rc, Shape out);
    int concatenate(const std::vector<int>& xs, int64_t dim, Shape out);
    int slice(int x, std::vector<int64_t> starts, std::vector<int64_t> limits,
              std::vector<int64_t> strides, Shape out);
    int pad(int x, int pad_val, std::vector<int64_t> low, std::vector<int64_t> high,
            std::vector<int64_t> interior, Shape out);
    int convolution(int lhs, int rhs, Shape out);  // attributes set on returned instr
    HloInstruction& last() { return instrs_.back(); }  // tweak attrs after a builder call
    int gather(int operand, int indices, Shape out);
    int reduceWindow(int x, int init, const std::string& kind, Shape out);  // attrs on returned instr
    // control flow
    int whileOp(const std::vector<int>& inits, std::shared_ptr<HloModule> cond,
                std::shared_ptr<HloModule> body, Shape primary);
    int tuple(const std::vector<int>& elems);
    int getTupleElement(int src, int index, Shape out);
    int dynamicSlice(int operand, const std::vector<int>& starts,
                     std::vector<int64_t> sizes, Shape out);
    int dynamicUpdateSlice(int operand, int update, const std::vector<int>& starts, Shape out);
    int reverse(int x, std::vector<int64_t> dims);
    // Convert to `to` (F32, I32, I64): integer → float is the value; integer → integer
    // wraps / sign-extends to the target width; float → integer truncates toward zero
    // and saturates at the target's range, NaN → 0 (XLA's saturating conversion).
    int convert(int x, DType to);
    // Reinterpret the bit pattern of x as `to`: F32 <-> I32 / U32, or between two
    // integer types of the same width (I8 <-> U8, ..., I64 <-> U64).
    int bitcastConvert(int x, DType to);
    int iota(Shape out, int64_t dim);
    // Sort `operands` together along `dim` using comparator `cmp` (2*n scalar
    // params -> bool "a precedes b"). Produces n sorted arrays (a tuple).
    int sort(const std::vector<int>& operands, int64_t dim, std::shared_ptr<HloModule> cmp);
    // Variadic reduce: operands = [inputs(n)..., inits(n)...], body folds them
    // (2n params -> n outputs). Produces n reduced arrays (a tuple).
    int reduceGeneral(const std::vector<int>& operands, std::vector<int64_t> dims,
                      std::shared_ptr<HloModule> body, Shape primary);
    int scatter(int operand, int indices, int updates, std::shared_ptr<HloModule> combiner);

private:
    // owned: the caller's parameter vector (== &params) when it may be taken over
    std::vector<Literal> evaluateMultiImpl(const std::vector<Literal>& params,
                                          bool enableElementwiseFusion,
                                          std::vector<Literal>* owned = nullptr) const;
    std::vector<HloInstruction> instrs_;
    int root_ = -1;
};

} // namespace xla
} // namespace vgre

#endif // VGRE_XLA_HLO_H
