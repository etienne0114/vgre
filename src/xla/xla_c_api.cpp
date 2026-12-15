// VGRE XLA backend — serialization + executable C ABI (impl).
// See include/vgre/xla/{hlo_serialize,xla_c_api}.h.

#include "vgre/xla/xla_c_api.h"
#include "vgre/xla/hlo_serialize.h"

#include <atomic>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <mutex>

namespace vgre {
namespace xla {

namespace {
void putU8(std::string& b, uint8_t v) { b.push_back((char)v); }
void putU32(std::string& b, uint32_t v) { for (int i = 0; i < 4; ++i) b.push_back((char)((v >> (8 * i)) & 0xFF)); }
void putU64(std::string& b, uint64_t v) { for (int i = 0; i < 8; ++i) b.push_back((char)((v >> (8 * i)) & 0xFF)); }
void putI64(std::string& b, int64_t v) { putU64(b, (uint64_t)v); }
void putF32(std::string& b, float f) { uint32_t u; std::memcpy(&u, &f, 4); putU32(b, u); }
void putStr(std::string& b, const std::string& s) { putU32(b, (uint32_t)s.size()); b += s; }

struct Reader {
    const char* p; const char* e; bool ok = true;
    Reader(const std::string& s) : p(s.data()), e(s.data() + s.size()) {}
    uint8_t u8() { if (p + 1 > e) { ok = false; return 0; } return (uint8_t)*p++; }
    uint32_t u32() { if (p + 4 > e) { ok = false; return 0; } uint32_t v = 0; for (int i = 0; i < 4; ++i) v |= (uint32_t)(uint8_t)p[i] << (8 * i); p += 4; return v; }
    uint64_t u64() { if (p + 8 > e) { ok = false; return 0; } uint64_t v = 0; for (int i = 0; i < 8; ++i) v |= (uint64_t)(uint8_t)p[i] << (8 * i); p += 8; return v; }
    int64_t i64() { return (int64_t)u64(); }
    float f32() { uint32_t u = u32(); float f; std::memcpy(&f, &u, 4); return f; }
    std::string str() { uint32_t n = u32(); if (!ok || p + n > e) { ok = false; return {}; } std::string s(p, p + n); p += n; return s; }
};

void putShape(std::string& b, const Shape& s) {
    putU32(b, (uint32_t)s.dims.size());
    for (int64_t d : s.dims) putI64(b, d);
}
Shape getShape(Reader& r) {
    Shape s; uint32_t n = r.u32();
    for (uint32_t i = 0; i < n && r.ok; ++i) s.dims.push_back(r.i64());
    return s;
}
void putVec(std::string& b, const std::vector<int64_t>& v) {
    putU32(b, (uint32_t)v.size());
    for (int64_t x : v) putI64(b, x);
}
std::vector<int64_t> getVec(Reader& r) {
    std::vector<int64_t> v; uint32_t n = r.u32();
    for (uint32_t i = 0; i < n && r.ok; ++i) v.push_back(r.i64());
    return v;
}

constexpr char kMagic[6] = {'V','X','L','A','1','\0'};
// Optional trailing extension: old VXLA1 readers stop after the root index,
// while updated readers restore the batched Gather dimension pairs.
constexpr uint32_t kGatherBatchExtensionMagic = 0x31414247; // bytes "GBA1"
constexpr uint32_t kIntegerTypeExtensionMagic = 0x31505449; // bytes "ITP1"
constexpr uint32_t kConvertTypeExtensionMagic = 0x31545643;  // bytes "CVT1": Convert targets

bool decodeIndexIntegerType(uint8_t encoded, DType& dtype) {
    if (encoded > (uint8_t)DType::U16 || !isIndexIntegerType((DType)encoded)) return false;
    dtype = (DType)encoded;
    return true;
}

// vgre_xla_dtype <-> DType (F32 and the exact integer types)
bool fromCDtype(int c, DType& t) {
    switch (c) {
        case VGRE_XLA_F32: t = DType::F32; return true;
        case VGRE_XLA_I32: t = DType::I32; return true;
        case VGRE_XLA_I64: t = DType::I64; return true;
        case VGRE_XLA_U32: t = DType::U32; return true;
        case VGRE_XLA_U64: t = DType::U64; return true;
        case VGRE_XLA_I8: t = DType::I8; return true;
        case VGRE_XLA_U8: t = DType::U8; return true;
        case VGRE_XLA_I16: t = DType::I16; return true;
        case VGRE_XLA_U16: t = DType::U16; return true;
        default: return false;
    }
}
int toCDtype(DType t) {
    switch (t) {
        case DType::I32: return VGRE_XLA_I32;
        case DType::I64: return VGRE_XLA_I64;
        case DType::U32: return VGRE_XLA_U32;
        case DType::U64: return VGRE_XLA_U64;
        case DType::I8: return VGRE_XLA_I8;
        case DType::U8: return VGRE_XLA_U8;
        case DType::I16: return VGRE_XLA_I16;
        case DType::U16: return VGRE_XLA_U16;
        default: return VGRE_XLA_F32;
    }
}
} // namespace

std::string serialize(const HloModule& m) {
    std::string b(kMagic, 6);
    putU32(b, (uint32_t)m.size());
    for (size_t i = 0; i < m.size(); ++i) {
        const HloInstruction& I = m.instr((int)i);
        putU8(b, (uint8_t)I.op);
        putShape(b, I.shape);
        putU32(b, (uint32_t)I.operands.size());
        for (int o : I.operands) putU32(b, (uint32_t)o);
        putI64(b, I.param_index);
        // literal (only meaningful for Constant)
        putShape(b, I.literal.shape);
        putU32(b, (uint32_t)I.literal.data.size());
        for (float f : I.literal.data) putF32(b, f);
        putI64(b, I.iota_dim);
        putU32(b, (uint32_t)I.dimensions.size());
        for (int64_t d : I.dimensions) putI64(b, d);
        putStr(b, I.compare_dir);
        putStr(b, I.reduce_kind);
        putF32(b, I.init_value);
        // extended-op attributes
        putVec(b, I.lhs_batch); putVec(b, I.rhs_batch);
        putVec(b, I.lhs_contract); putVec(b, I.rhs_contract);
        putVec(b, I.slice_starts); putVec(b, I.slice_limits); putVec(b, I.slice_strides);
        putVec(b, I.pad_low); putVec(b, I.pad_high); putVec(b, I.pad_interior);
        putF32(b, I.pad_value);
        putI64(b, I.concat_dim);
        putI64(b, I.conv_in_batch); putI64(b, I.conv_in_feat);
        putI64(b, I.conv_k_out); putI64(b, I.conv_k_in);
        putI64(b, I.conv_out_batch); putI64(b, I.conv_out_feat);
        putVec(b, I.conv_in_spatial); putVec(b, I.conv_k_spatial); putVec(b, I.conv_out_spatial);
        putVec(b, I.conv_strides); putVec(b, I.conv_pad_low); putVec(b, I.conv_pad_high);
        putVec(b, I.conv_lhs_dil); putVec(b, I.conv_rhs_dil);
        putI64(b, I.conv_groups);
        putVec(b, I.gather_offset_dims); putVec(b, I.gather_collapsed);
        putVec(b, I.gather_start_map); putVec(b, I.gather_slice_sizes);
        putI64(b, I.gather_index_vector_dim);
        putVec(b, I.rw_window_dims); putVec(b, I.rw_window_strides);
        putVec(b, I.rw_pad_low); putVec(b, I.rw_pad_high);
        putVec(b, I.rw_base_dil); putVec(b, I.rw_window_dil);
        putI64(b, I.gte_index);
        putVec(b, I.dyn_slice_sizes);
        putI64(b, I.sort_dim);
        putVec(b, I.scatter_update_window_dims); putVec(b, I.scatter_inserted_window_dims);
        putVec(b, I.scatter_dims_to_operand); putI64(b, I.scatter_index_vector_dim);
        putU32(b, (uint32_t)I.subs.size());            // control-flow sub-computations
        for (const auto& s : I.subs) putStr(b, s ? serialize(*s) : std::string());
    }
    putU32(b, (uint32_t)m.root());
    uint32_t batchedGatherCount = 0;
    for (size_t i = 0; i < m.size(); ++i) {
        const HloInstruction& I = m.instr((int)i);
        if (!I.gather_operand_batching_dims.empty() ||
            !I.gather_start_indices_batching_dims.empty())
            ++batchedGatherCount;
    }
    if (batchedGatherCount) {
        putU32(b, kGatherBatchExtensionMagic);
        putU32(b, batchedGatherCount);
        for (size_t i = 0; i < m.size(); ++i) {
            const HloInstruction& I = m.instr((int)i);
            if (I.gather_operand_batching_dims.empty() &&
                I.gather_start_indices_batching_dims.empty())
                continue;
            putU32(b, (uint32_t)i);
            putVec(b, I.gather_operand_batching_dims);
            putVec(b, I.gather_start_indices_batching_dims);
        }
    }
    uint32_t typedParameterCount = 0;
    uint32_t integerConstantCount = 0;
    for (size_t i = 0; i < m.size(); ++i) {
        const HloInstruction& I = m.instr((int)i);
        if (I.op == HloOp::Parameter && isIndexIntegerType(I.param_dtype))
            ++typedParameterCount;
        if (I.op == HloOp::Constant && isIndexIntegerType(I.literal.dtype))
            ++integerConstantCount;
    }
    if (typedParameterCount || integerConstantCount) {
        putU32(b, kIntegerTypeExtensionMagic);
        putU32(b, typedParameterCount);
        for (size_t i = 0; i < m.size(); ++i) {
            const HloInstruction& I = m.instr((int)i);
            if (I.op != HloOp::Parameter || !isIndexIntegerType(I.param_dtype)) continue;
            putU32(b, (uint32_t)i);
            putU8(b, (uint8_t)I.param_dtype);
        }
        putU32(b, integerConstantCount);
        for (size_t i = 0; i < m.size(); ++i) {
            const HloInstruction& I = m.instr((int)i);
            if (I.op != HloOp::Constant || !isIndexIntegerType(I.literal.dtype)) continue;
            putU32(b, (uint32_t)i);
            putU8(b, (uint8_t)I.literal.dtype);
            putU32(b, (uint32_t)I.literal.numel());
            if (I.literal.dtype == DType::I32) {
                for (int32_t value : I.literal.integer32Data) putI64(b, value);
            } else {
                for (int64_t value : I.literal.integerData) putI64(b, value);
            }
        }
    }
    uint32_t integerConvertCount = 0;   // Convert to an integer type (a float target is the default)
    for (size_t i = 0; i < m.size(); ++i)
        if ((m.instr((int)i).op == HloOp::Convert || m.instr((int)i).op == HloOp::BitcastConvert) &&
            isIndexIntegerType(m.instr((int)i).param_dtype)) ++integerConvertCount;
    if (integerConvertCount) {
        putU32(b, kConvertTypeExtensionMagic);
        putU32(b, integerConvertCount);
        for (size_t i = 0; i < m.size(); ++i) {
            const HloInstruction& I = m.instr((int)i);
            if ((I.op != HloOp::Convert && I.op != HloOp::BitcastConvert) || !isIndexIntegerType(I.param_dtype)) continue;
            putU32(b, (uint32_t)i);
            putU8(b, (uint8_t)I.param_dtype);
        }
    }
    return b;
}

bool deserialize(const std::string& blob, HloModule& out) {
    if (blob.size() < 6 || std::memcmp(blob.data(), kMagic, 6) != 0) return false;
    std::string body(blob.begin() + 6, blob.end());
    Reader r(body);
    uint32_t n = r.u32();
    for (uint32_t i = 0; i < n && r.ok; ++i) {
        HloInstruction I;
        I.op = (HloOp)r.u8();
        I.shape = getShape(r);
        uint32_t no = r.u32();
        for (uint32_t k = 0; k < no && r.ok; ++k) I.operands.push_back((int)r.u32());
        I.param_index = (int)r.i64();
        I.literal.shape = getShape(r);
        uint32_t nd = r.u32();
        for (uint32_t k = 0; k < nd && r.ok; ++k) I.literal.data.push_back(r.f32());
        I.iota_dim = r.i64();
        uint32_t ndim = r.u32();
        for (uint32_t k = 0; k < ndim && r.ok; ++k) I.dimensions.push_back(r.i64());
        I.compare_dir = r.str();
        I.reduce_kind = r.str();
        I.init_value = r.f32();
        I.lhs_batch = getVec(r); I.rhs_batch = getVec(r);
        I.lhs_contract = getVec(r); I.rhs_contract = getVec(r);
        I.slice_starts = getVec(r); I.slice_limits = getVec(r); I.slice_strides = getVec(r);
        I.pad_low = getVec(r); I.pad_high = getVec(r); I.pad_interior = getVec(r);
        I.pad_value = r.f32();
        I.concat_dim = r.i64();
        I.conv_in_batch = r.i64(); I.conv_in_feat = r.i64();
        I.conv_k_out = r.i64(); I.conv_k_in = r.i64();
        I.conv_out_batch = r.i64(); I.conv_out_feat = r.i64();
        I.conv_in_spatial = getVec(r); I.conv_k_spatial = getVec(r); I.conv_out_spatial = getVec(r);
        I.conv_strides = getVec(r); I.conv_pad_low = getVec(r); I.conv_pad_high = getVec(r);
        I.conv_lhs_dil = getVec(r); I.conv_rhs_dil = getVec(r);
        I.conv_groups = r.i64();
        I.gather_offset_dims = getVec(r); I.gather_collapsed = getVec(r);
        I.gather_start_map = getVec(r); I.gather_slice_sizes = getVec(r);
        I.gather_index_vector_dim = r.i64();
        I.rw_window_dims = getVec(r); I.rw_window_strides = getVec(r);
        I.rw_pad_low = getVec(r); I.rw_pad_high = getVec(r);
        I.rw_base_dil = getVec(r); I.rw_window_dil = getVec(r);
        I.gte_index = r.i64();
        I.dyn_slice_sizes = getVec(r);
        I.sort_dim = r.i64();
        I.scatter_update_window_dims = getVec(r); I.scatter_inserted_window_dims = getVec(r);
        I.scatter_dims_to_operand = getVec(r); I.scatter_index_vector_dim = r.i64();
        uint32_t nsub = r.u32();
        for (uint32_t s = 0; s < nsub && r.ok; ++s) {
            std::string sb = r.str();
            auto sm = std::make_shared<HloModule>();
            if (!sb.empty() && deserialize(sb, *sm)) I.subs.push_back(sm);
            else I.subs.push_back(nullptr);
        }
        out.add(std::move(I));
    }
    int root = (int)r.u32();
    if (!r.ok) return false;
    bool sawGatherBatchExtension = false;
    bool sawIntegerTypeExtension = false;
    while (r.p != r.e && r.ok) {
        const uint32_t extension = r.u32();
        if (extension == kGatherBatchExtensionMagic) {
            if (sawGatherBatchExtension) return false;
            sawGatherBatchExtension = true;
            const uint32_t count = r.u32();
            if (!r.ok || count > n) return false;
            std::vector<uint8_t> seen(n, 0);
            for (uint32_t entry = 0; entry < count && r.ok; ++entry) {
                const uint32_t index = r.u32();
                if (!r.ok || index >= n || seen[index] ||
                    out.instr((int)index).op != HloOp::Gather) return false;
                seen[index] = 1;
                out.instr((int)index).gather_operand_batching_dims = getVec(r);
                out.instr((int)index).gather_start_indices_batching_dims = getVec(r);
            }
        } else if (extension == kIntegerTypeExtensionMagic) {
            if (sawIntegerTypeExtension) return false;
            sawIntegerTypeExtension = true;
            const uint32_t parameterCount = r.u32();
            if (!r.ok || parameterCount > n) return false;
            std::vector<uint8_t> seenParameters(n, 0);
            for (uint32_t entry = 0; entry < parameterCount && r.ok; ++entry) {
                const uint32_t index = r.u32();
                const uint8_t encoded = r.u8();
                DType dtype;
                if (!r.ok || index >= n || seenParameters[index] ||
                    out.instr((int)index).op != HloOp::Parameter ||
                    !decodeIndexIntegerType(encoded, dtype)) return false;
                seenParameters[index] = 1;
                out.instr((int)index).param_dtype = dtype;
            }
            const uint32_t constantCount = r.u32();
            if (!r.ok || constantCount > n) return false;
            std::vector<uint8_t> seenConstants(n, 0);
            for (uint32_t entry = 0; entry < constantCount && r.ok; ++entry) {
                const uint32_t index = r.u32();
                const uint8_t encoded = r.u8();
                DType dtype;
                if (!r.ok || index >= n || seenConstants[index] ||
                    out.instr((int)index).op != HloOp::Constant ||
                    !decodeIndexIntegerType(encoded, dtype)) return false;
                seenConstants[index] = 1;
                HloInstruction& instruction = out.instr((int)index);
                instruction.literal.dtype = dtype;
                instruction.literal.exactIntegerDtype = dtype;
                const uint32_t valueCount = r.u32();
                const int64_t expectedValues = instruction.literal.shape.numel();
                if (!r.ok || expectedValues < 0 ||
                    (uint64_t)valueCount != (uint64_t)expectedValues) return false;
                if (dtype == DType::I32) instruction.literal.integer32Data.reserve(valueCount);
                else instruction.literal.integerData.reserve(valueCount);
                for (uint32_t value = 0; value < valueCount && r.ok; ++value) {
                    const int64_t decoded = r.i64();
                    if (dtype == DType::I32) {
                        if (decoded < std::numeric_limits<int32_t>::min() ||
                            decoded > std::numeric_limits<int32_t>::max()) return false;
                        instruction.literal.integer32Data.push_back((int32_t)decoded);
                    } else {
                        int64_t lo = 0, hi = 0;   // 8 / 16-bit / U32 values in range
                        if (integerPayloadRange(dtype, lo, hi) && (decoded < lo || decoded > hi)) return false;
                        instruction.literal.integerData.push_back(decoded);
                    }
                }
                if (!r.ok || instruction.literal.numel() != instruction.literal.shape.numel())
                    return false;
            }
        } else if (extension == kConvertTypeExtensionMagic) {
            const uint32_t count = r.u32();
            if (!r.ok || count > n) return false;
            std::vector<uint8_t> seen(n, 0);
            for (uint32_t entry = 0; entry < count && r.ok; ++entry) {
                const uint32_t index = r.u32();
                const uint8_t encoded = r.u8();
                DType dtype;
                if (!r.ok || index >= n || seen[index] ||
                    (out.instr((int)index).op != HloOp::Convert && out.instr((int)index).op != HloOp::BitcastConvert) ||
                    !decodeIndexIntegerType(encoded, dtype)) return false;
                seen[index] = 1;
                out.instr((int)index).param_dtype = dtype;
            }
        } else {
            return false;
        }
    }
    if (!r.ok || r.p != r.e) return false;
    out.setRoot(root);
    return true;
}

// ── executable registry + C ABI ─────────────────────────────────────────────
// Executables are stored as shared_ptr<const HloModule>: compile installs an
// immutable module; execute grabs the shared_ptr under a brief lock and then
// evaluates WITHOUT holding the lock and WITHOUT copying the module. Because
// HloModule::evaluate is const and keeps all state in locals, many threads can
// execute the same (or different) executables concurrently.
namespace {
std::mutex& exeMu() { static std::mutex m; return m; }
std::map<uint64_t, std::shared_ptr<const HloModule>>& exes() {
    static std::map<uint64_t, std::shared_ptr<const HloModule>> e; return e;
}
uint64_t& nextHandle() { static uint64_t h = 1; return h; }

// Process-wide telemetry counters (lock-free), exposed via vgre_xla_stats() for
// enterprise observability of the engine.
std::atomic<uint64_t>& compileCount() { static std::atomic<uint64_t> c{0}; return c; }
std::atomic<uint64_t>& executeCount() { static std::atomic<uint64_t> c{0}; return c; }
std::atomic<uint64_t>& errorCount()   { static std::atomic<uint64_t> c{0}; return c; }

// Thread-local last error, surfaced to callers via vgre_xla_last_error().
std::string& lastError() { thread_local std::string e; return e; }
void setError(const std::string& m) { lastError() = m; errorCount().fetch_add(1, std::memory_order_relaxed); }

std::shared_ptr<const HloModule> lookup(uint64_t exe) {
    std::lock_guard<std::mutex> lk(exeMu());
    auto it = exes().find(exe);
    return it == exes().end() ? nullptr : it->second;
}

// Bind C input buffers to the module's Parameter literals (by param_index).
bool bindParams(const HloModule& mod, const float* const* in_data, const int64_t* in_numel,
                int n_in, std::vector<Literal>& params) {
    if (n_in < 0 || (n_in && (!in_data || !in_numel))) {
        setError("invalid parameter arrays"); return false;
    }
    params.assign(n_in, Literal{});
    for (size_t i = 0; i < mod.size(); ++i) {
        const HloInstruction& I = mod.instr((int)i);
        if (I.op != HloOp::Parameter) continue;
        int pi = I.param_index;
        if (pi < 0 || pi >= n_in) { setError("parameter index out of range"); return false; }
        if (I.param_dtype != DType::F32) {
            setError("non-F32 parameters require the typed execute API"); return false;
        }
        if (in_numel[pi] != I.shape.numel()) {
            setError("input " + std::to_string(pi) + " size mismatch (got " +
                     std::to_string(in_numel[pi]) + ", expected " + std::to_string(I.shape.numel()) + ")");
            return false;
        }
        if (in_numel[pi] && !in_data[pi]) {
            setError("null input buffer for parameter " + std::to_string(pi)); return false;
        }
        Literal lit; lit.shape = I.shape;
        if (in_numel[pi]) lit.data.assign(in_data[pi], in_data[pi] + in_numel[pi]);
        params[pi] = std::move(lit);
    }
    return true;
}

bool bindTypedParams(const HloModule& mod, const void* const* in_data,
                     const int64_t* in_numel, const int* in_dtype, int n_in,
                     std::vector<Literal>& params) {
    if (n_in < 0 || (n_in && (!in_data || !in_numel || !in_dtype))) {
        setError("invalid typed parameter arrays"); return false;
    }
    params.assign((size_t)n_in, Literal{});
    for (size_t i = 0; i < mod.size(); ++i) {
        const HloInstruction& I = mod.instr((int)i);
        if (I.op != HloOp::Parameter) continue;
        const int pi = I.param_index;
        if (pi < 0 || pi >= n_in) { setError("parameter index out of range"); return false; }
        if (in_numel[pi] != I.shape.numel()) {
            setError("input " + std::to_string(pi) + " size mismatch (got " +
                     std::to_string(in_numel[pi]) + ", expected " +
                     std::to_string(I.shape.numel()) + ")");
            return false;
        }
        DType supplied;
        if (!fromCDtype(in_dtype[pi], supplied)) { setError("unsupported runtime parameter dtype"); return false; }
        if (supplied != I.param_dtype) {
            setError("input " + std::to_string(pi) + " dtype mismatch"); return false;
        }
        if (in_numel[pi] && !in_data[pi]) {
            setError("null input buffer for parameter " + std::to_string(pi)); return false;
        }
        Literal lit;
        lit.shape = I.shape;
        if (supplied == DType::F32) {
            const float* values = static_cast<const float*>(in_data[pi]);
            if (in_numel[pi]) lit.data.assign(values, values + in_numel[pi]);
        } else if (supplied == DType::I32) {
            const int32_t* values = static_cast<const int32_t*>(in_data[pi]);
            std::vector<int32_t> copy;
            if (in_numel[pi]) copy.assign(values, values + in_numel[pi]);
            lit = Literal::makeI32(I.shape, std::move(copy));
        } else if (supplied == DType::U32) {
            const uint32_t* values = static_cast<const uint32_t*>(in_data[pi]);
            std::vector<uint32_t> copy;
            if (in_numel[pi]) copy.assign(values, values + in_numel[pi]);
            lit = Literal::makeU32(I.shape, copy);
        } else if (supplied == DType::U64) {
            const uint64_t* values = static_cast<const uint64_t*>(in_data[pi]);
            std::vector<uint64_t> copy;
            if (in_numel[pi]) copy.assign(values, values + in_numel[pi]);
            lit = Literal::makeU64(I.shape, copy);
        } else if (integerTypeBits(supplied) < 32) {   // 8 / 16-bit buffers of the C type
            auto widen = [&](auto* typed) {
                return std::vector<int64_t>(typed, typed + in_numel[pi]);
            };
            std::vector<int64_t> v;
            if (in_numel[pi]) {
                if (supplied == DType::I8) v = widen(static_cast<const int8_t*>(in_data[pi]));
                else if (supplied == DType::U8) v = widen(static_cast<const uint8_t*>(in_data[pi]));
                else if (supplied == DType::I16) v = widen(static_cast<const int16_t*>(in_data[pi]));
                else v = widen(static_cast<const uint16_t*>(in_data[pi]));
            }
            lit = Literal::makeInteger(supplied, I.shape, std::move(v));
        } else {
            const int64_t* values = static_cast<const int64_t*>(in_data[pi]);
            std::vector<int64_t> copy;
            if (in_numel[pi]) copy.assign(values, values + in_numel[pi]);
            lit = Literal::makeI64(I.shape, std::move(copy));
        }
        params[(size_t)pi] = std::move(lit);
    }
    return true;
}

uint64_t installModule(std::shared_ptr<const HloModule> m) {
    std::lock_guard<std::mutex> lk(exeMu());
    uint64_t h = nextHandle()++;
    exes()[h] = std::move(m);
    compileCount().fetch_add(1, std::memory_order_relaxed);
    return h;
}
} // namespace

} // namespace xla
} // namespace vgre

using namespace vgre::xla;

extern "C" const char* vgre_xla_last_error(void) { return lastError().c_str(); }

extern "C" void vgre_xla_stats(uint64_t* compiles, uint64_t* executes, uint64_t* errors) {
    if (compiles) *compiles = compileCount().load(std::memory_order_relaxed);
    if (executes) *executes = executeCount().load(std::memory_order_relaxed);
    if (errors) *errors = errorCount().load(std::memory_order_relaxed);
}

extern "C" uint64_t vgre_xla_compile(const void* blob, size_t len) {
    if (!blob || !len) { setError("null/empty blob"); return 0; }
    auto m = std::make_shared<HloModule>();
    if (!deserialize(std::string((const char*)blob, len), *m)) { setError("malformed HLO blob"); return 0; }
    std::string verr;
    if (!m->validate(verr)) { setError("invalid module: " + verr); return 0; }
    return installModule(std::move(m));
}

extern "C" int64_t vgre_xla_output_numel(uint64_t exe) {
    auto mod = lookup(exe);
    if (!mod) { setError("invalid executable handle"); return -1; }
    return mod->instr(mod->root()).shape.numel();
}

extern "C" int64_t vgre_xla_execute(uint64_t exe, const float* const* in_data,
                                    const int64_t* in_numel, int n_in,
                                    float* out_data, int64_t out_capacity) {
    auto mod = lookup(exe);
    if (!mod) { setError("invalid executable handle"); return -1; }
    std::vector<Literal> params;
    if (!bindParams(*mod, in_data, in_numel, n_in, params)) return -1;
    Literal res;
    try {
        res = mod->evaluate(std::move(params));
    } catch (const std::exception& e) {
        setError(std::string("evaluation failed: ") + e.what());
        return -1;
    } catch (...) {
        setError("evaluation failed: unknown error");
        return -1;
    }
    if ((int64_t)res.data.size() > out_capacity) { setError("output capacity too small"); return -1; }
    std::memcpy(out_data, res.data.data(), res.data.size() * sizeof(float));
    executeCount().fetch_add(1, std::memory_order_relaxed);
    return (int64_t)res.data.size();
}

extern "C" int64_t vgre_xla_execute_typed(uint64_t exe, const void* const* in_data,
                                           const int64_t* in_numel, const int* in_dtype,
                                           int n_in, float* out_data,
                                           int64_t out_capacity) {
    auto mod = lookup(exe);
    if (!mod) { setError("invalid executable handle"); return -1; }
    std::vector<Literal> params;
    if (!bindTypedParams(*mod, in_data, in_numel, in_dtype, n_in, params)) return -1;
    Literal res;
    try {
        res = mod->evaluate(std::move(params));
    } catch (const std::exception& e) {
        setError(std::string("evaluation failed: ") + e.what()); return -1;
    } catch (...) {
        setError("evaluation failed: unknown error"); return -1;
    }
    if ((int64_t)res.data.size() > out_capacity || (!out_data && !res.data.empty())) {
        setError("output capacity too small or null"); return -1;
    }
    if (!res.data.empty()) std::memcpy(out_data, res.data.data(), res.data.size() * sizeof(float));
    executeCount().fetch_add(1, std::memory_order_relaxed);
    return (int64_t)res.data.size();
}

// Multi-output execute: when the root is a Tuple (a function returning several
// arrays / a pytree), write every output flattened+concatenated into out_data
// and return the total element count. The caller splits by known per-output sizes.
extern "C" int64_t vgre_xla_execute_multi(uint64_t exe, const float* const* in_data,
                                          const int64_t* in_numel, int n_in,
                                          float* out_data, int64_t out_capacity) {
    auto mod = lookup(exe);
    if (!mod) { setError("invalid executable handle"); return -1; }
    std::vector<Literal> params;
    if (!bindParams(*mod, in_data, in_numel, n_in, params)) return -1;
    std::vector<Literal> res;
    try {
        res = mod->evaluateMulti(std::move(params));
    } catch (const std::exception& e) {
        setError(std::string("evaluation failed: ") + e.what());
        return -1;
    } catch (...) {
        setError("evaluation failed: unknown error");
        return -1;
    }
    int64_t total = 0;
    for (const auto& r : res) total += (int64_t)r.data.size();
    if (total > out_capacity) return -1;
    int64_t off = 0;
    for (const auto& r : res) {
        std::memcpy(out_data + off, r.data.data(), r.data.size() * sizeof(float));
        off += (int64_t)r.data.size();
    }
    executeCount().fetch_add(1, std::memory_order_relaxed);
    return total;
}

extern "C" int64_t vgre_xla_execute_multi_typed(uint64_t exe,
                                                 const void* const* in_data,
                                                 const int64_t* in_numel,
                                                 const int* in_dtype, int n_in,
                                                 float* out_data,
                                                 int64_t out_capacity) {
    auto mod = lookup(exe);
    if (!mod) { setError("invalid executable handle"); return -1; }
    std::vector<Literal> params;
    if (!bindTypedParams(*mod, in_data, in_numel, in_dtype, n_in, params)) return -1;
    std::vector<Literal> results;
    try {
        results = mod->evaluateMulti(std::move(params));
    } catch (const std::exception& e) {
        setError(std::string("evaluation failed: ") + e.what()); return -1;
    } catch (...) {
        setError("evaluation failed: unknown error"); return -1;
    }
    int64_t total = 0;
    for (const Literal& result : results) total += (int64_t)result.data.size();
    if (total > out_capacity || (total && !out_data)) {
        setError("output capacity too small or null"); return -1;
    }
    int64_t offset = 0;
    for (const Literal& result : results) {
        if (!result.data.empty())
            std::memcpy(out_data + offset, result.data.data(), result.data.size() * sizeof(float));
        offset += (int64_t)result.data.size();
    }
    executeCount().fetch_add(1, std::memory_order_relaxed);
    return total;
}

extern "C" int64_t vgre_xla_execute_multi_exact(uint64_t exe, const void* const* in_data,
                                                 const int64_t* in_numel, const int* in_dtype, int n_in,
                                                 float* out_data, int64_t* out_exact, int64_t out_capacity,
                                                 int* out_dtype, int max_outputs) {
    auto mod = lookup(exe);
    if (!mod) { setError("invalid executable handle"); return -1; }
    std::vector<Literal> params;
    if (!bindTypedParams(*mod, in_data, in_numel, in_dtype, n_in, params)) return -1;
    std::vector<Literal> results;
    try {
        results = mod->evaluateMulti(std::move(params));
    } catch (const std::exception& e) {
        setError(std::string("evaluation failed: ") + e.what()); return -1;
    } catch (...) {
        setError("evaluation failed: unknown error"); return -1;
    }
    int64_t total = 0;
    for (const Literal& result : results) total += (int64_t)result.data.size();
    if (total > out_capacity || (total && (!out_data || !out_exact))) {
        setError("output capacity too small or null"); return -1;
    }
    if ((int)results.size() > max_outputs || (!results.empty() && !out_dtype)) {
        setError("more outputs than out_dtype entries"); return -1;
    }
    int64_t offset = 0;
    for (size_t k = 0; k < results.size(); ++k) {
        const Literal& result = results[k];
        const int64_t n = (int64_t)result.data.size();
        if (n) std::memcpy(out_data + offset, result.data.data(), (size_t)n * sizeof(float));
        if (result.hasExactIntegerPayload() && result.numel() == n) {
            const DType et = result.exactIntegerType();
            out_dtype[k] = toCDtype(et);
            for (int64_t i = 0; i < n; ++i) out_exact[offset + i] = result.exactIntegerAt((size_t)i);
        } else {
            out_dtype[k] = VGRE_XLA_F32;
        }
        offset += n;
    }
    executeCount().fetch_add(1, std::memory_order_relaxed);
    return total;
}

extern "C" void vgre_xla_free(uint64_t exe) {
    std::lock_guard<std::mutex> lk(exeMu());
    exes().erase(exe);
}

// ── builder C ABI ────────────────────────────────────────────────────────────
namespace vgre { namespace xla { namespace {
std::mutex& bldMu() { static std::mutex m; return m; }
std::map<uint64_t, HloModule>& blds() { static std::map<uint64_t, HloModule> b; return b; }

// Run `fn(module)` under the builder lock; return its result or -1 if no builder.
template <class Fn>
int withBuilder(uint64_t b, Fn fn) {
    std::lock_guard<std::mutex> lk(bldMu());
    auto it = blds().find(b);
    if (it == blds().end()) return -1;
    return fn(it->second);
}
}}} // namespace vgre::xla::(anon)

extern "C" uint64_t vgre_xla_builder_new(void) {
    std::lock_guard<std::mutex> lk(bldMu());
    uint64_t h = nextHandle()++;
    blds()[h];  // default-construct
    return h;
}

extern "C" int vgre_xla_b_parameter(uint64_t b, int index, const int64_t* dims, int ndim) {
    return withBuilder(b, [&](HloModule& m) {
        return m.parameter(index, Shape{std::vector<int64_t>(dims, dims + ndim)});
    });
}

extern "C" int vgre_xla_b_parameter_typed(uint64_t b, int index,
                                            const int64_t* dims, int ndim, int dtype) {
    DType internalType;
    if (!fromCDtype(dtype, internalType)) return -1;
    if (ndim < 0 || (ndim && !dims)) return -1;
    return withBuilder(b, [&](HloModule& m) {
        std::vector<int64_t> shapeDims;
        if (ndim) shapeDims.assign(dims, dims + ndim);
        return m.parameter(index, Shape{std::move(shapeDims)}, internalType);
    });
}

extern "C" int vgre_xla_b_constant(uint64_t b, const int64_t* dims, int ndim,
                                   const float* data, int n) {
    return withBuilder(b, [&](HloModule& m) {
        Shape s{std::vector<int64_t>(dims, dims + ndim)};
        return m.constant(Literal::make(s, std::vector<float>(data, data + n)));
    });
}

extern "C" int vgre_xla_b_constant_i32(uint64_t b, const int64_t* dims, int ndim,
                                        const int32_t* data, int n) {
    if (ndim < 0 || n < 0 || (ndim && !dims) || (n && !data)) return -1;
    return withBuilder(b, [&](HloModule& m) {
        std::vector<int64_t> shapeDims;
        if (ndim) shapeDims.assign(dims, dims + ndim);
        std::vector<int32_t> values;
        if (n) values.assign(data, data + n);
        return m.constant(Literal::makeI32(Shape{std::move(shapeDims)}, std::move(values)));
    });
}

extern "C" int vgre_xla_b_constant_i64(uint64_t b, const int64_t* dims, int ndim,
                                        const int64_t* data, int n) {
    if (ndim < 0 || n < 0 || (ndim && !dims) || (n && !data)) return -1;
    return withBuilder(b, [&](HloModule& m) {
        std::vector<int64_t> shapeDims;
        if (ndim) shapeDims.assign(dims, dims + ndim);
        std::vector<int64_t> values;
        if (n) values.assign(data, data + n);
        return m.constant(Literal::makeI64(Shape{std::move(shapeDims)}, std::move(values)));
    });
}

extern "C" int vgre_xla_b_constant_u32(uint64_t b, const int64_t* dims, int ndim,
                                        const uint32_t* data, int n) {
    if (ndim < 0 || n < 0 || (ndim && !dims) || (n && !data)) return -1;
    return withBuilder(b, [&](HloModule& m) {
        std::vector<int64_t> shapeDims;
        if (ndim) shapeDims.assign(dims, dims + ndim);
        std::vector<uint32_t> values;
        if (n) values.assign(data, data + n);
        return m.constant(Literal::makeU32(Shape{std::move(shapeDims)}, values));
    });
}

extern "C" int vgre_xla_b_constant_u64(uint64_t b, const int64_t* dims, int ndim,
                                        const uint64_t* data, int n) {
    if (ndim < 0 || n < 0 || (ndim && !dims) || (n && !data)) return -1;
    return withBuilder(b, [&](HloModule& m) {
        std::vector<int64_t> shapeDims;
        if (ndim) shapeDims.assign(dims, dims + ndim);
        std::vector<uint64_t> values;
        if (n) values.assign(data, data + n);
        return m.constant(Literal::makeU64(Shape{std::move(shapeDims)}, values));
    });
}

extern "C" int vgre_xla_b_constant_int(uint64_t b, const int64_t* dims, int ndim,
                                        const int64_t* data, int n, int dtype) {
    DType t;
    if (!fromCDtype(dtype, t) || !isIndexIntegerType(t)) return -1;
    if (ndim < 0 || n < 0 || (ndim && !dims) || (n && !data)) return -1;
    return withBuilder(b, [&](HloModule& m) {
        std::vector<int64_t> shapeDims;
        if (ndim) shapeDims.assign(dims, dims + ndim);
        std::vector<int64_t> values;
        if (n) values.assign(data, data + n);
        try {
            return m.constant(Literal::makeInteger(t, Shape{std::move(shapeDims)}, std::move(values)));
        } catch (const std::exception& e) { setError(e.what()); return -1; }
    });
}

extern "C" int vgre_xla_b_binary(uint64_t b, int op, int lhs, int rhs) {
    return withBuilder(b, [&](HloModule& m) { return m.binary((HloOp)op, lhs, rhs); });
}

extern "C" int vgre_xla_b_convert(uint64_t b, int x, int dtype) {
    DType to;
    if (!fromCDtype(dtype, to)) return -1;
    return withBuilder(b, [&](HloModule& m) { return m.convert(x, to); });
}

extern "C" int vgre_xla_b_bitcast_convert(uint64_t b, int x, int dtype) {
    DType to;
    if (!fromCDtype(dtype, to)) return -1;
    return withBuilder(b, [&](HloModule& m) { return m.bitcastConvert(x, to); });
}

extern "C" int vgre_xla_b_unary(uint64_t b, int op, int x) {
    return withBuilder(b, [&](HloModule& m) { return m.unary((HloOp)op, x); });
}

extern "C" int vgre_xla_b_broadcast(uint64_t b, int x, const int64_t* out_dims, int n_out,
                                    const int64_t* bcast_dims, int n_bd) {
    return withBuilder(b, [&](HloModule& m) {
        return m.broadcast(x, Shape{std::vector<int64_t>(out_dims, out_dims + n_out)},
                           std::vector<int64_t>(bcast_dims, bcast_dims + n_bd));
    });
}

extern "C" int vgre_xla_b_reshape(uint64_t b, int x, const int64_t* out_dims, int n_out) {
    return withBuilder(b, [&](HloModule& m) {
        return m.reshape(x, Shape{std::vector<int64_t>(out_dims, out_dims + n_out)});
    });
}

extern "C" int vgre_xla_b_transpose(uint64_t b, int x, const int64_t* perm, int n_perm) {
    return withBuilder(b, [&](HloModule& m) {
        return m.transpose(x, std::vector<int64_t>(perm, perm + n_perm));
    });
}

extern "C" int vgre_xla_b_dot(uint64_t b, int lhs, int rhs) {
    return withBuilder(b, [&](HloModule& m) { return m.dot(lhs, rhs); });
}

extern "C" int vgre_xla_b_reduce(uint64_t b, int x, const int64_t* dims, int n_dims,
                                 const char* kind, float init) {
    return withBuilder(b, [&](HloModule& m) {
        return m.reduce(x, std::vector<int64_t>(dims, dims + n_dims), kind ? kind : "sum", init);
    });
}

extern "C" int vgre_xla_b_compare(uint64_t b, int lhs, int rhs, const char* dir) {
    return withBuilder(b, [&](HloModule& m) { return m.compare(lhs, rhs, dir ? dir : "GT"); });
}

extern "C" int vgre_xla_b_select(uint64_t b, int pred, int on_true, int on_false) {
    return withBuilder(b, [&](HloModule& m) { return m.select(pred, on_true, on_false); });
}

extern "C" void vgre_xla_b_set_root(uint64_t b, int id) {
    withBuilder(b, [&](HloModule& m) { m.setRoot(id); return 0; });
}

namespace {
std::vector<int64_t> vec(const int64_t* p, int n) {
    if (n <= 0 || p == nullptr) return {};
    return std::vector<int64_t>(p, p + n);
}
}

extern "C" int vgre_xla_b_dot_general(uint64_t b, int lhs, int rhs,
                                      const int64_t* lb, int nlb, const int64_t* rb, int nrb,
                                      const int64_t* lc, int nlc, const int64_t* rc, int nrc,
                                      const int64_t* out_dims, int n_out) {
    return withBuilder(b, [&](HloModule& m) {
        return m.dotGeneral(lhs, rhs, vec(lb, nlb), vec(rb, nrb), vec(lc, nlc), vec(rc, nrc),
                            Shape{vec(out_dims, n_out)});
    });
}

extern "C" int vgre_xla_b_concatenate(uint64_t b, const int* xs, int n_xs, int64_t dim,
                                      const int64_t* out_dims, int n_out) {
    return withBuilder(b, [&](HloModule& m) {
        return m.concatenate(std::vector<int>(xs, xs + n_xs), dim, Shape{vec(out_dims, n_out)});
    });
}

extern "C" int vgre_xla_b_slice(uint64_t b, int x, const int64_t* starts, const int64_t* limits,
                                const int64_t* strides, int n, const int64_t* out_dims, int n_out) {
    return withBuilder(b, [&](HloModule& m) {
        return m.slice(x, vec(starts, n), vec(limits, n), vec(strides, n), Shape{vec(out_dims, n_out)});
    });
}

extern "C" int vgre_xla_b_pad(uint64_t b, int x, int pad_val, const int64_t* low, const int64_t* high,
                              const int64_t* interior, int n, const int64_t* out_dims, int n_out) {
    return withBuilder(b, [&](HloModule& m) {
        return m.pad(x, pad_val, vec(low, n), vec(high, n), vec(interior, n), Shape{vec(out_dims, n_out)});
    });
}

extern "C" int vgre_xla_b_convolution(uint64_t b, int lhs, int rhs, const int64_t* out_dims, int n_out,
                                      int in_batch, int in_feat, int k_out, int k_in,
                                      int out_batch, int out_feat,
                                      const int64_t* in_sp, const int64_t* k_sp, const int64_t* out_sp, int n_sp,
                                      const int64_t* strides, const int64_t* pad_lo, const int64_t* pad_hi,
                                      const int64_t* rhs_dil, int groups) {
    return withBuilder(b, [&](HloModule& m) {
        int id = m.convolution(lhs, rhs, Shape{vec(out_dims, n_out)});
        HloInstruction& I = m.last();
        I.conv_in_batch = in_batch; I.conv_in_feat = in_feat;
        I.conv_k_out = k_out; I.conv_k_in = k_in;
        I.conv_out_batch = out_batch; I.conv_out_feat = out_feat;
        I.conv_in_spatial = vec(in_sp, n_sp); I.conv_k_spatial = vec(k_sp, n_sp);
        I.conv_out_spatial = vec(out_sp, n_sp);
        I.conv_strides = vec(strides, n_sp);
        I.conv_pad_low = vec(pad_lo, n_sp); I.conv_pad_high = vec(pad_hi, n_sp);
        I.conv_rhs_dil = vec(rhs_dil, n_sp);
        I.conv_lhs_dil.assign(n_sp, 1);
        I.conv_groups = groups < 1 ? 1 : groups;
        return id;
    });
}

extern "C" int vgre_xla_b_gather(uint64_t b, int operand, int indices, const int64_t* out_dims, int n_out,
                                 const int64_t* offset_dims, int n_off, const int64_t* collapsed, int n_col,
                                 const int64_t* start_map, int n_sm, const int64_t* slice_sizes, int n_ss,
                                 int index_vector_dim) {
    return withBuilder(b, [&](HloModule& m) {
        int id = m.gather(operand, indices, Shape{vec(out_dims, n_out)});
        HloInstruction& I = m.last();
        I.gather_offset_dims = vec(offset_dims, n_off);
        I.gather_collapsed = vec(collapsed, n_col);
        I.gather_start_map = vec(start_map, n_sm);
        I.gather_slice_sizes = vec(slice_sizes, n_ss);
        I.gather_index_vector_dim = index_vector_dim;
        return id;
    });
}

extern "C" int vgre_xla_b_gather_with_batching(
    uint64_t b, int operand, int indices, const int64_t* out_dims, int n_out,
    const int64_t* offset_dims, int n_off, const int64_t* collapsed, int n_col,
    const int64_t* start_map, int n_sm, const int64_t* slice_sizes, int n_ss,
    int index_vector_dim, const int64_t* operand_batching_dims, int n_operand_batching,
    const int64_t* start_indices_batching_dims, int n_start_indices_batching) {
    return withBuilder(b, [&](HloModule& m) {
        int id = m.gather(operand, indices, Shape{vec(out_dims, n_out)});
        HloInstruction& I = m.last();
        I.gather_offset_dims = vec(offset_dims, n_off);
        I.gather_collapsed = vec(collapsed, n_col);
        I.gather_start_map = vec(start_map, n_sm);
        I.gather_slice_sizes = vec(slice_sizes, n_ss);
        I.gather_index_vector_dim = index_vector_dim;
        I.gather_operand_batching_dims = vec(operand_batching_dims, n_operand_batching);
        I.gather_start_indices_batching_dims =
            vec(start_indices_batching_dims, n_start_indices_batching);
        return id;
    });
}

extern "C" int vgre_xla_b_reduce_window(uint64_t b, int x, int init, const char* kind,
                                        const int64_t* out_dims, int n_out,
                                        const int64_t* win_dims, const int64_t* win_strides,
                                        const int64_t* pad_lo, const int64_t* pad_hi,
                                        const int64_t* base_dil, const int64_t* win_dil, int n) {
    return withBuilder(b, [&](HloModule& m) {
        int id = m.reduceWindow(x, init, kind ? kind : "max", Shape{vec(out_dims, n_out)});
        HloInstruction& I = m.last();
        I.rw_window_dims = vec(win_dims, n); I.rw_window_strides = vec(win_strides, n);
        I.rw_pad_low = vec(pad_lo, n); I.rw_pad_high = vec(pad_hi, n);
        I.rw_base_dil = vec(base_dil, n); I.rw_window_dil = vec(win_dil, n);
        return id;
    });
}

// ── control flow builders ────────────────────────────────────────────────────
namespace {
// Move a builder's module out of the registry as a shared sub-computation.
std::shared_ptr<HloModule> takeBuilderModule(uint64_t h) {
    std::lock_guard<std::mutex> lk(bldMu());
    auto it = blds().find(h);
    if (it == blds().end()) return nullptr;
    auto m = std::make_shared<HloModule>(std::move(it->second));
    blds().erase(it);
    return m;
}
std::vector<int> ivec(const int* p, int n) { return std::vector<int>(p, p + n); }
}

extern "C" int vgre_xla_b_while(uint64_t b, const int* inits, int n_init, uint64_t cond, uint64_t body,
                                const int64_t* primary_dims, int n_primary) {
    auto condM = takeBuilderModule(cond);
    auto bodyM = takeBuilderModule(body);
    if (!condM || !bodyM) return -1;
    return withBuilder(b, [&](HloModule& m) {
        return m.whileOp(ivec(inits, n_init), condM, bodyM, Shape{vec(primary_dims, n_primary)});
    });
}

extern "C" int vgre_xla_b_tuple(uint64_t b, const int* elems, int n) {
    return withBuilder(b, [&](HloModule& m) { return m.tuple(ivec(elems, n)); });
}

extern "C" int vgre_xla_b_get_tuple_element(uint64_t b, int src, int index,
                                            const int64_t* out_dims, int n_out) {
    return withBuilder(b, [&](HloModule& m) {
        return m.getTupleElement(src, index, Shape{vec(out_dims, n_out)});
    });
}

extern "C" int vgre_xla_b_dynamic_slice(uint64_t b, int operand, const int* starts, int n_starts,
                                        const int64_t* sizes, int n_sizes,
                                        const int64_t* out_dims, int n_out) {
    return withBuilder(b, [&](HloModule& m) {
        return m.dynamicSlice(operand, ivec(starts, n_starts), vec(sizes, n_sizes),
                              Shape{vec(out_dims, n_out)});
    });
}

extern "C" int vgre_xla_b_dynamic_update_slice(uint64_t b, int operand, int update,
                                               const int* starts, int n_starts,
                                               const int64_t* out_dims, int n_out) {
    return withBuilder(b, [&](HloModule& m) {
        return m.dynamicUpdateSlice(operand, update, ivec(starts, n_starts), Shape{vec(out_dims, n_out)});
    });
}

extern "C" int vgre_xla_b_reverse(uint64_t b, int x, const int64_t* dims, int n) {
    return withBuilder(b, [&](HloModule& m) { return m.reverse(x, vec(dims, n)); });
}

extern "C" int vgre_xla_b_iota(uint64_t b, const int64_t* out_dims, int n_out, int64_t dim) {
    return withBuilder(b, [&](HloModule& m) { return m.iota(Shape{vec(out_dims, n_out)}, dim); });
}

extern "C" int vgre_xla_b_sort(uint64_t b, const int* operands, int n_ops, int64_t dim, uint64_t cmp) {
    auto cmpM = takeBuilderModule(cmp);
    if (!cmpM) return -1;
    return withBuilder(b, [&](HloModule& m) {
        return m.sort(ivec(operands, n_ops), dim, cmpM);
    });
}

extern "C" int vgre_xla_b_reduce_general(uint64_t b, const int* operands, int n_ops,
                                         const int64_t* dims, int n_dims, uint64_t body,
                                         const int64_t* primary_dims, int n_primary) {
    auto bodyM = takeBuilderModule(body);
    if (!bodyM) return -1;
    return withBuilder(b, [&](HloModule& m) {
        return m.reduceGeneral(ivec(operands, n_ops), vec(dims, n_dims), bodyM,
                               Shape{vec(primary_dims, n_primary)});
    });
}

extern "C" int vgre_xla_b_scatter(uint64_t b, int operand, int indices, int updates, uint64_t combiner,
                                  const int64_t* update_window_dims, int n_uwd,
                                  const int64_t* inserted_window_dims, int n_iwd,
                                  const int64_t* dims_to_operand, int n_dto, int64_t index_vector_dim) {
    auto cm = takeBuilderModule(combiner);
    if (!cm) return -1;
    return withBuilder(b, [&](HloModule& m) {
        int id = m.scatter(operand, indices, updates, cm);
        HloInstruction& I = m.last();
        I.scatter_update_window_dims = vec(update_window_dims, n_uwd);
        I.scatter_inserted_window_dims = vec(inserted_window_dims, n_iwd);
        I.scatter_dims_to_operand = vec(dims_to_operand, n_dto);
        I.scatter_index_vector_dim = index_vector_dim;
        return id;
    });
}

extern "C" uint64_t vgre_xla_b_compile(uint64_t b) {
    auto m = std::make_shared<HloModule>();
    {
        std::lock_guard<std::mutex> lk(bldMu());
        auto it = blds().find(b);
        if (it == blds().end()) { setError("invalid builder handle"); return 0; }
        *m = std::move(it->second);
        blds().erase(it);
    }
    std::string verr;
    if (!m->validate(verr)) { setError("invalid module: " + verr); return 0; }
    return installModule(std::move(m));
}

extern "C" void vgre_xla_b_free(uint64_t b) {
    std::lock_guard<std::mutex> lk(bldMu());
    blds().erase(b);
}
