// XLA HLO interpreter — the compute engine a JAX/TF/PyTorch-XLA program lowers to.
// Builds HLO graphs and checks the interpreter computes them correctly.

#include "vgre/xla/hlo.h"
#include "vgre/xla/hlo_serialize.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>

using namespace vgre::xla;

static int g_pass = 0, g_total = 0;
static void check(const char* name, bool ok) {
    ++g_total;
    std::printf(ok ? "  PASS  %s\n" : "  FAIL  %s\n", name);
    if (ok) ++g_pass;
}
static bool approx(const std::vector<float>& a, const std::vector<float>& b, float t = 1e-4f) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) if (std::fabs(a[i] - b[i]) > t) return false;
    return true;
}
static bool bitwiseEqual(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() &&
        (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
}
static bool exactI64Equal(const Literal& value, const std::vector<int64_t>& expected) {
    if (value.exactIntegerType() != DType::I64 || !value.hasExactIntegerPayload() ||
        value.shape.numel() != static_cast<int64_t>(expected.size())) return false;
    for (size_t i = 0; i < expected.size(); ++i)
        if (value.exactIntegerAt(i) != expected[i]) return false;
    return true;
}

int main() {
    std::printf("=== XLA HLO interpreter ===\n");

    // ── elementwise: add(p0, p1) ─────────────────────────────────────────
    {
        HloModule m;
        int p0 = m.parameter(0, Shape{{2, 2}});
        int p1 = m.parameter(1, Shape{{2, 2}});
        m.binary(HloOp::Add, p0, p1);
        Literal r = m.evaluate({Literal::make({{2, 2}}, {1, 2, 3, 4}),
                                Literal::make({{2, 2}}, {10, 20, 30, 40})});
        check("add", approx(r.data, {11, 22, 33, 44}));
    }

    // ── dot (matmul) [2x3]·[3x2] ─────────────────────────────────────────
    {
        HloModule m;
        int a = m.parameter(0, Shape{{2, 3}});
        int b = m.parameter(1, Shape{{3, 2}});
        m.dot(a, b);
        Literal r = m.evaluate({Literal::make({{2, 3}}, {1, 2, 3, 4, 5, 6}),
                                Literal::make({{3, 2}}, {1, 2, 3, 4, 5, 6})});
        check("dot matmul", approx(r.data, {22, 28, 49, 64}));
    }

    // ── broadcast a [N] bias to [M,N] and add ────────────────────────────
    {
        HloModule m;
        int x = m.parameter(0, Shape{{2, 3}});
        int bias = m.parameter(1, Shape{{3}});
        int bb = m.broadcast(bias, Shape{{2, 3}}, {1}); // bias over dim 1
        m.binary(HloOp::Add, x, bb);
        Literal r = m.evaluate({Literal::make({{2, 3}}, {0, 0, 0, 0, 0, 0}),
                                Literal::r1({10, 20, 30})});
        check("broadcast + add bias", approx(r.data, {10, 20, 30, 10, 20, 30}));
    }

    // ── reduce sum over axis 1 of [2,3] → [2] ────────────────────────────
    {
        HloModule m;
        int x = m.parameter(0, Shape{{2, 3}});
        m.reduce(x, {1}, "sum", 0.0f);
        Literal r = m.evaluate({Literal::make({{2, 3}}, {1, 2, 3, 4, 5, 6})});
        check("reduce sum axis1", approx(r.data, {6, 15}));
    }
    // ── reduce max over axis 0 of [2,3] → [3] ────────────────────────────
    {
        HloModule m;
        int x = m.parameter(0, Shape{{2, 3}});
        m.reduce(x, {0}, "max", -1e30f);
        Literal r = m.evaluate({Literal::make({{2, 3}}, {1, 9, 3, 4, 5, 6})});
        check("reduce max axis0", approx(r.data, {4, 9, 6}));
    }

    // ── transpose [2,3] → [3,2] ──────────────────────────────────────────
    {
        HloModule m;
        int x = m.parameter(0, Shape{{2, 3}});
        m.transpose(x, {1, 0});
        Literal r = m.evaluate({Literal::make({{2, 3}}, {1, 2, 3, 4, 5, 6})});
        check("transpose", r.shape == Shape{{3, 2}} && approx(r.data, {1, 4, 2, 5, 3, 6}));
    }

    // ── relu via Maximum(x, 0) ───────────────────────────────────────────
    {
        HloModule m;
        int x = m.parameter(0, Shape{{4}});
        int z = m.broadcast(m.constant(Literal::scalar(0.0f)), Shape{{4}}, {});
        m.binary(HloOp::Maximum, x, z);
        Literal r = m.evaluate({Literal::r1({-1, 2, -3, 4})});
        check("relu (maximum with 0)", approx(r.data, {0, 2, 0, 4}));
    }

    // ── compare + select (where x>0, x, 0) ───────────────────────────────
    {
        HloModule m;
        int x = m.parameter(0, Shape{{4}});
        int zero = m.broadcast(m.constant(Literal::scalar(0.0f)), Shape{{4}}, {});
        int pred = m.compare(x, zero, "GT");
        m.select(pred, x, zero);
        Literal r = m.evaluate({Literal::r1({-5, 1, -2, 7})});
        check("compare + select", approx(r.data, {0, 1, 0, 7}));
    }

    // ── end-to-end: y = relu(x @ W + b) (a dense layer in HLO) ───────────
    {
        HloModule m;
        int x = m.parameter(0, Shape{{2, 3}}); // batch 2, in 3
        int W = m.parameter(1, Shape{{3, 2}}); // 3 -> 2
        int b = m.parameter(2, Shape{{2}});
        int xw = m.dot(x, W);                          // [2,2]
        int bb = m.broadcast(b, Shape{{2, 2}}, {1});   // bias
        int z = m.binary(HloOp::Add, xw, bb);
        int zero = m.broadcast(m.constant(Literal::scalar(0.0f)), Shape{{2, 2}}, {});
        m.binary(HloOp::Maximum, z, zero);             // relu
        Literal r = m.evaluate({
            Literal::make({{2, 3}}, {1, 2, 3, -1, -1, -1}),
            Literal::make({{3, 2}}, {1, 0, 0, 1, 1, 1}),
            Literal::r1({-10, 0}),
        });
        // row0: [1,2,3]·W = [1+3, 2+3] = [4,5]; +b=[-6,5]; relu=[0,5]
        // row1: [-1,-1,-1]·W = [-2,-2]; +b=[-12,-2]; relu=[0,0]
        check("relu(x@W + b) dense layer", approx(r.data, {0, 5, 0, 0}));
    }

    // ── softmax numerator: exp(x - max(x)) ───────────────────────────────
    {
        HloModule m;
        int x = m.parameter(0, Shape{{3}});
        int mx = m.reduce(x, {0}, "max", -1e30f);          // scalar []
        int mxb = m.broadcast(mx, Shape{{3}}, {});         // broadcast scalar
        int shifted = m.binary(HloOp::Subtract, x, mxb);
        m.unary(HloOp::Exp, shifted);
        Literal r = m.evaluate({Literal::r1({1, 2, 3})});
        check("exp(x - max(x))", approx(r.data, {std::exp(-2.f), std::exp(-1.f), std::exp(0.f)}));
    }

    // ── DotGeneral: batched matmul [B,M,K]·[B,K,N] ───────────────────────
    {
        HloModule m;
        int a = m.parameter(0, Shape{{2, 2, 3}});
        int b = m.parameter(1, Shape{{2, 3, 2}});
        m.dotGeneral(a, b, {0}, {0}, {2}, {1}, Shape{{2, 2, 2}});
        Literal r = m.evaluate({
            Literal::make({{2, 2, 3}}, {1, 2, 3, 4, 5, 6, 1, 0, 0, 0, 1, 0}),
            Literal::make({{2, 3, 2}}, {1, 0, 0, 1, 1, 1, 1, 0, 0, 1, 0, 0}),
        });
        // batch0: [[1,2,3],[4,5,6]]·[[1,0],[0,1],[1,1]] = [[4,5],[10,11]]
        check("dotGeneral batched matmul", approx(r.data, {4, 5, 10, 11, 1, 0, 0, 1}));
    }

    // ── Concatenate along dim 1 ──────────────────────────────────────────
    {
        HloModule m;
        int a = m.parameter(0, Shape{{2, 2}});
        int b = m.parameter(1, Shape{{2, 1}});
        m.concatenate({a, b}, 1, Shape{{2, 3}});
        Literal r = m.evaluate({Literal::make({{2, 2}}, {1, 2, 3, 4}), Literal::make({{2, 1}}, {5, 6})});
        check("concatenate", approx(r.data, {1, 2, 5, 3, 4, 6}));
    }

    // ── Slice [0:4:2, 1:3] ───────────────────────────────────────────────
    {
        HloModule m;
        int a = m.parameter(0, Shape{{4, 3}});
        m.slice(a, {0, 1}, {4, 3}, {2, 1}, Shape{{2, 2}});
        Literal r = m.evaluate({Literal::make({{4, 3}}, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11})});
        check("slice strided", approx(r.data, {1, 2, 7, 8}));  // rows 0,2 cols 1,2
    }

    // ── Pad: edge low/high with fill value ───────────────────────────────
    {
        HloModule m;
        int a = m.parameter(0, Shape{{2, 2}});
        int pv = m.constant(Literal::scalar(9.0f));
        m.pad(a, pv, {1, 0}, {0, 1}, {0, 0}, Shape{{3, 3}});
        Literal r = m.evaluate({Literal::make({{2, 2}}, {1, 2, 3, 4})});
        check("pad edges", approx(r.data, {9, 9, 9, 1, 2, 9, 3, 4, 9}));
    }

    // ── Convolution: 1x1x3x3 input, 1x1x2x2 kernel, VALID, NCHW/OIHW ──────
    {
        HloModule m;
        int in = m.parameter(0, Shape{{1, 1, 3, 3}});
        int w = m.parameter(1, Shape{{1, 1, 2, 2}});
        int id = m.convolution(in, w, Shape{{1, 1, 2, 2}});
        HloInstruction& I = m.last();
        I.conv_in_batch = 0; I.conv_in_feat = 1; I.conv_in_spatial = {2, 3};
        I.conv_k_out = 0; I.conv_k_in = 1; I.conv_k_spatial = {2, 3};
        I.conv_out_batch = 0; I.conv_out_feat = 1; I.conv_out_spatial = {2, 3};
        I.conv_strides = {1, 1}; I.conv_pad_low = {0, 0}; I.conv_pad_high = {0, 0};
        I.conv_rhs_dil = {1, 1}; I.conv_lhs_dil = {1, 1}; I.conv_groups = 1;
        m.setRoot(id);
        Literal r = m.evaluate({
            Literal::make({{1, 1, 3, 3}}, {1, 2, 3, 4, 5, 6, 7, 8, 9}),
            Literal::make({{1, 1, 2, 2}}, {1, 0, 0, 1}),  // main-diagonal sum per window
        });
        // out: [1+5, 2+6, 4+8, 5+9] = [6, 8, 12, 14]
        check("convolution 2x2 VALID", approx(r.data, {6, 8, 12, 14}));
    }

    // ── Gather: embedding lookup rows {2,0} of a 3x2 table ───────────────
    {
        HloModule m;
        int t = m.parameter(0, Shape{{3, 2}});
        int idx = m.parameter(1, Shape{{2, 1}});
        int id = m.gather(t, idx, Shape{{2, 2}});
        HloInstruction& I = m.last();
        I.gather_offset_dims = {1};
        I.gather_collapsed = {0};
        I.gather_start_map = {0};
        I.gather_slice_sizes = {1, 2};
        I.gather_index_vector_dim = 1;
        m.setRoot(id);
        Literal r = m.evaluate({Literal::make({{3, 2}}, {10, 11, 20, 21, 30, 31}),
                                Literal::make({{2, 1}}, {2, 0})});
        check("gather embedding", approx(r.data, {30, 31, 10, 11}));
    }

    // Integer Gather operands keep their source-width values through the
    // evaluator and VXLA1's optional typed-index extension.
    {
        HloModule m;
        int table = m.parameter(0, Shape{{4, 2}});
        int indices = m.parameter(1, Shape{{2, 1}}, DType::I64);
        int gathered = m.gather(table, indices, Shape{{2, 2}});
        HloInstruction& gather = m.last();
        gather.gather_offset_dims = {1};
        gather.gather_collapsed = {0};
        gather.gather_start_map = {0};
        gather.gather_slice_sizes = {1, 2};
        gather.gather_index_vector_dim = 1;
        m.setRoot(gathered);
        const std::vector<Literal> params = {
            Literal::make({{4, 2}}, {10, 11, 20, 21, 30, 31, 40, 41}),
            Literal::makeI64({{2, 1}}, {2, 0}),
        };
        const Literal fused = m.evaluate(params);
        const Literal unfused = m.evaluateUnfused(params);
        const std::string blob = serialize(m);
        HloModule restored;
        const bool decoded = deserialize(blob, restored);
        const Literal roundTrip = decoded ? restored.evaluate(params) : Literal{};
        Literal precisionProbe = Literal::makeI64(
            {{2}}, {16777217, std::numeric_limits<int64_t>::max()}).toF32();
        check("I64 Gather indices stay exact in fused, unfused, and serialized paths",
              approx(fused.data, {30, 31, 10, 11}) &&
              bitwiseEqual(fused.data, unfused.data) &&
              bitwiseEqual(fused.data, roundTrip.data) && decoded &&
              restored.instr(indices).param_dtype == DType::I64 &&
              precisionProbe.integerData == std::vector<int64_t>{
                  16777217, std::numeric_limits<int64_t>::max()} &&
              precisionProbe.data[0] == 16777216.0f);
    }

    {
        HloModule m;
        int table = m.parameter(0, Shape{{3, 1}});
        int indices = m.constant(Literal::makeI32({{2, 1}}, {2, 0}));
        int gathered = m.gather(table, indices, Shape{{2, 1}});
        HloInstruction& gather = m.last();
        gather.gather_offset_dims = {1};
        gather.gather_collapsed = {0};
        gather.gather_start_map = {0};
        gather.gather_slice_sizes = {1, 1};
        gather.gather_index_vector_dim = 1;
        m.setRoot(gathered);
        const std::string blob = serialize(m);
        HloModule restored;
        const bool decoded = deserialize(blob, restored);
        const Literal result = decoded
            ? restored.evaluate({Literal::make({{3, 1}}, {4, 5, 6})}) : Literal{};
        check("I32 Gather constant keeps integer payload across serialization",
              decoded && restored.instr(indices).literal.dtype == DType::I32 &&
              restored.instr(indices).literal.integer32Data == std::vector<int32_t>{2, 0} &&
              approx(result.data, {6, 4}));
    }

    {
        HloModule m;
        int table = m.parameter(0, Shape{{4, 1}});
        int indices = m.parameter(1, Shape{{2, 2}}, DType::I64);
        int reshapedIndices = m.reshape(indices, Shape{{4}});
        int reversedIndices = m.reverse(reshapedIndices, {0});
        int gathered = m.gather(table, reversedIndices, Shape{{4, 1}});
        HloInstruction& gather = m.last();
        gather.gather_offset_dims = {1};
        gather.gather_collapsed = {0};
        gather.gather_start_map = {0};
        gather.gather_slice_sizes = {1, 1};
        gather.gather_index_vector_dim = 1;
        m.setRoot(gathered);
        const std::vector<Literal> params{
            Literal::make({{4, 1}}, {10, 20, 30, 40}),
            Literal::makeI64({{2, 2}}, {2, 0, 3, 1})};
        std::string error;
        const bool valid = m.validate(error);
        const Literal fused = m.evaluate(params);
        const Literal unfused = m.evaluateUnfused(params);
        const std::string blob = serialize(m);
        HloModule restored;
        const bool decoded = deserialize(blob, restored);
        const Literal roundTrip = decoded ? restored.evaluate(params) : Literal{};
        check("reshaped/reversed I64 Gather indices work in fused, materialized, and serialized paths",
              valid && approx(fused.data, {20, 40, 10, 30}) &&
              bitwiseEqual(fused.data, unfused.data) && decoded &&
              bitwiseEqual(fused.data, roundTrip.data));
    }

    {
        HloModule m;
        int indices = m.parameter(0, Shape{{4}}, DType::I64);
        int reshaped = m.reshape(indices, Shape{{2, 2}});
        int transposed = m.transpose(reshaped, {1, 0});
        int reversed = m.reverse(transposed, {1});
        m.setRoot(reversed);
        Literal result = m.evaluate({Literal::makeI64(
            {{4}}, {16777217, -16777217, std::numeric_limits<int64_t>::max(),
                    std::numeric_limits<int64_t>::min()})});
        check("exact I64 payload survives reshape, transpose, and reverse",
              result.exactIntegerType() == DType::I64 && result.hasExactIntegerPayload() &&
              result.exactIntegerAt(0) == std::numeric_limits<int64_t>::max() &&
              result.exactIntegerAt(1) == 16777217 &&
              result.exactIntegerAt(2) == std::numeric_limits<int64_t>::min() &&
              result.exactIntegerAt(3) == -16777217);
    }

    {
        HloModule m;
        const int input = m.parameter(0, Shape{{2}}, DType::I64);
        m.broadcast(input, Shape{{2, 3}}, {0});
        const Literal result = m.evaluate({Literal::makeI64({{2}}, {16777217, -16777217})});
        check("exact I64 payload survives Broadcast",
              exactI64Equal(result, {16777217, 16777217, 16777217,
                                     -16777217, -16777217, -16777217}));
    }

    {
        HloModule m;
        const int input = m.parameter(0, Shape{{5}}, DType::I64);
        m.slice(input, {1}, {5}, {2}, Shape{{2}});
        const Literal result = m.evaluate({Literal::makeI64({{5}}, {0, 16777217, 2, -16777217, 4})});
        check("exact I64 payload survives strided Slice",
              exactI64Equal(result, {16777217, -16777217}));
    }

    {
        HloModule m;
        const int input = m.parameter(0, Shape{{4}}, DType::I64);
        const int start = m.parameter(1, Shape{{}}, DType::I64);
        m.dynamicSlice(input, {start}, {2}, Shape{{2}});
        const Literal result = m.evaluate({Literal::makeI64({{4}}, {0, 16777217, -16777217, 3}),
                                            Literal::makeI64({{}}, {1})});
        check("exact I64 payload survives DynamicSlice",
              exactI64Equal(result, {16777217, -16777217}));
    }

    {
        HloModule m;
        const int left = m.parameter(0, Shape{{2}}, DType::I64);
        const int right = m.parameter(1, Shape{{1}}, DType::I64);
        m.concatenate({left, right}, 0, Shape{{3}});
        const Literal result = m.evaluate({Literal::makeI64({{2}}, {16777217, -16777217}),
                                            Literal::makeI64({{1}}, {std::numeric_limits<int64_t>::max()})});
        check("exact I64 payload survives Concatenate",
              exactI64Equal(result, {16777217, -16777217, std::numeric_limits<int64_t>::max()}));
    }

    {
        HloModule m;
        const int input = m.parameter(0, Shape{{2}}, DType::I64);
        const int fill = m.parameter(1, Shape{{}}, DType::I64);
        m.pad(input, fill, {1}, {1}, {1}, Shape{{5}});
        const Literal result = m.evaluate({Literal::makeI64({{2}}, {16777217, -16777217}),
                                            Literal::makeI64({{}}, {std::numeric_limits<int64_t>::max()})});
        check("exact I64 payload survives interior Pad",
              exactI64Equal(result, {std::numeric_limits<int64_t>::max(), 16777217,
                                     std::numeric_limits<int64_t>::max(), -16777217,
                                     std::numeric_limits<int64_t>::max()}));
    }

    {
        HloModule m;
        const int predicate = m.parameter(0, Shape{{3}});
        const int onTrue = m.parameter(1, Shape{{3}}, DType::I64);
        const int onFalse = m.parameter(2, Shape{{3}}, DType::I64);
        m.select(predicate, onTrue, onFalse);
        const Literal result = m.evaluate({Literal::r1({1, 0, 1}),
                                            Literal::makeI64({{3}}, {16777217, 2, -16777217}),
                                            Literal::makeI64({{3}}, {3, -16777217, 4})});
        check("exact I64 payload survives Select",
              exactI64Equal(result, {16777217, -16777217, -16777217}));
    }

    {
        HloModule m;
        const int table = m.parameter(0, Shape{{4, 1}}, DType::I64);
        const int indices = m.parameter(1, Shape{{2, 1}});
        const int gathered = m.gather(table, indices, Shape{{2, 1}});
        HloInstruction& gather = m.last();
        gather.gather_offset_dims = {1};
        gather.gather_collapsed = {0};
        gather.gather_start_map = {0};
        gather.gather_slice_sizes = {1, 1};
        gather.gather_index_vector_dim = 1;
        m.setRoot(gathered);
        const Literal result = m.evaluate({
            Literal::makeI64({{4, 1}}, {16777217, -16777217,
                std::numeric_limits<int64_t>::max(), std::numeric_limits<int64_t>::min()}),
            Literal::make({{2, 1}}, {2, 0})});
        check("Gather preserves exact integer table values",
              exactI64Equal(result, {std::numeric_limits<int64_t>::max(), 16777217}));
    }

    {
        HloModule m;
        const int indices = m.parameter(0, Shape{{2}}, DType::I64);
        const int zero = m.constant(Literal::r1({0, 0}));
        m.binary(HloOp::Add, indices, zero);
        std::string error;
        check("integer + float arithmetic is rejected before float32 precision loss",
              !m.validate(error) && error.find("two integer operands of one type") != std::string::npos);
    }
    {
        HloModule m;   // integer + integer: exact integer arithmetic (test_hlo_int_arith)
        const int a = m.parameter(0, Shape{{2}}, DType::I64);
        const int b = m.parameter(1, Shape{{2}}, DType::I64);
        m.binary(HloOp::Add, a, b);
        std::string error;
        check("integer + integer arithmetic validates", m.validate(error));
    }

    {
        HloModule m;
        int table = m.parameter(0, Shape{{2, 1}});
        int indices = m.parameter(1, Shape{{1, 1}});
        int gathered = m.gather(table, indices, Shape{{1, 1}});
        HloInstruction& gather = m.last();
        gather.gather_offset_dims = {1};
        gather.gather_collapsed = {0};
        gather.gather_start_map = {0};
        gather.gather_slice_sizes = {1, 1};
        gather.gather_index_vector_dim = 1;
        m.setRoot(gathered);
        bool rejected = false;
        try {
            (void)m.evaluate({Literal::make({{2, 1}}, {3, 4}),
                              Literal::make({{1, 1}}, {
                                  std::numeric_limits<float>::quiet_NaN()})});
        } catch (const std::runtime_error& e) {
            rejected = std::string(e.what()).find("must be finite") != std::string::npos;
        }
        check("Gather rejects non-finite legacy float indices with a clear error", rejected);
    }

    // ── Reverse along a dim ──────────────────────────────────────────────
    {
        HloModule m;
        int a = m.parameter(0, Shape{{2, 3}});
        m.reverse(a, {1});
        Literal r = m.evaluate({Literal::make({{2, 3}}, {1, 2, 3, 4, 5, 6})});
        check("reverse axis1", approx(r.data, {3, 2, 1, 6, 5, 4}));
    }

    // ── DynamicSlice / DynamicUpdateSlice ────────────────────────────────
    {
        HloModule m;
        int a = m.parameter(0, Shape{{5}});
        int s = m.parameter(1, Shape{{}}, DType::I64); // exact scalar start
        m.dynamicSlice(a, {s}, {2}, Shape{{2}});
        Literal r = m.evaluate({Literal::r1({10, 11, 12, 13, 14}),
                                Literal::makeI64({{}}, {2})});
        check("dynamic_slice with exact I64 start", approx(r.data, {12, 13}));
    }
    {
        HloModule m;
        int a = m.parameter(0, Shape{{5}});
        int u = m.parameter(1, Shape{{2}});
        int s = m.parameter(2, Shape{{}});
        m.dynamicUpdateSlice(a, u, {s}, Shape{{5}});
        Literal r = m.evaluate({Literal::r1({0, 0, 0, 0, 0}), Literal::r1({7, 8}), Literal::scalar(1)});
        check("dynamic_update_slice", approx(r.data, {0, 7, 8, 0, 0}));
    }
    {
        HloModule m;
        int input = m.parameter(0, Shape{{4}}, DType::I64);
        int update = m.parameter(1, Shape{{2}}, DType::I64);
        int start = m.parameter(2, Shape{{}}, DType::I64);
        m.dynamicUpdateSlice(input, update, {start}, Shape{{4}});
        const int64_t low = std::numeric_limits<int64_t>::min();
        const int64_t high = std::numeric_limits<int64_t>::max();
        Literal result = m.evaluate({Literal::makeI64({{4}}, {low, high, 4, 5}),
                                     Literal::makeI64({{2}}, {16777217, -16777217}),
                                     Literal::makeI64({{}}, {1})});
        check("DynamicUpdateSlice preserves exact integer data and typed starts",
              result.exactIntegerType() == DType::I64 && result.hasExactIntegerPayload() &&
              result.exactIntegerAt(0) == low && result.exactIntegerAt(1) == 16777217 &&
              result.exactIntegerAt(2) == -16777217 && result.exactIntegerAt(3) == 5);
    }

    // ── While: count i from 0..4 accumulating acc += i (loop-carried tuple) ─
    {
        // cond(i, acc) = i < 5
        auto cond = std::make_shared<HloModule>();
        {
            int i = cond->parameter(0, Shape{{}});
            cond->parameter(1, Shape{{}});             // acc (unused in cond)
            int lim = cond->constant(Literal::scalar(5));
            cond->setRoot(cond->compare(i, lim, "LT"));
        }
        // body(i, acc) = (i+1, acc+i)
        auto body = std::make_shared<HloModule>();
        {
            int i = body->parameter(0, Shape{{}});
            int acc = body->parameter(1, Shape{{}});
            int one = body->constant(Literal::scalar(1));
            int i1 = body->binary(HloOp::Add, i, one);
            int acc1 = body->binary(HloOp::Add, acc, i);
            body->setRoot(body->tuple({i1, acc1}));
        }
        HloModule m;
        int i0 = m.constant(Literal::scalar(0));
        int a0 = m.constant(Literal::scalar(0));
        int w = m.whileOp({i0, a0}, cond, body, Shape{{}});
        m.setRoot(m.getTupleElement(w, 1, Shape{{}}));   // final acc
        Literal r = m.evaluate({});
        check("while loop (0+1+2+3+4)", approx(r.data, {10}));
    }

    // ── Sort: ascending along last dim via a LT comparator ───────────────
    {
        auto cmp = std::make_shared<HloModule>();
        {
            int a = cmp->parameter(0, Shape{{}});
            int b = cmp->parameter(1, Shape{{}});
            cmp->setRoot(cmp->compare(a, b, "LT"));
        }
        HloModule m;
        int x = m.parameter(0, Shape{{2, 3}});
        int s = m.sort({x}, 1, cmp);
        m.setRoot(m.getTupleElement(s, 0, Shape{{2, 3}}));
        Literal r = m.evaluate({Literal::make({{2, 3}}, {3, 1, 2, 9, 7, 8})});
        check("sort ascending", approx(r.data, {1, 2, 3, 7, 8, 9}));
    }

    // ── Iota ─────────────────────────────────────────────────────────────
    {
        HloModule m;
        m.iota(Shape{{2, 3}}, 1);
        Literal r = m.evaluate({});
        check("iota dim1", approx(r.data, {0, 1, 2, 0, 1, 2}));
    }

    // ── ReduceGeneral: argmax over (value, index) along dim 1 ─────────────
    {
        // reducer(accV, accI, elV, elI) = (max(accV,elV), index of the max)
        auto body = std::make_shared<HloModule>();
        {
            int accV = body->parameter(0, Shape{{}});
            int accI = body->parameter(1, Shape{{}});
            int elV = body->parameter(2, Shape{{}});
            int elI = body->parameter(3, Shape{{}});
            int gt = body->compare(accV, elV, "GE");          // keep acc on ties/greater
            int nv = body->select(gt, accV, elV);
            int ni = body->select(gt, accI, elI);
            body->setRoot(body->tuple({nv, ni}));
        }
        HloModule m;
        int v = m.parameter(0, Shape{{2, 3}});
        int idx = m.iota(Shape{{2, 3}}, 1);
        int negInf = m.constant(Literal::scalar(-1e30f));
        int zero = m.constant(Literal::scalar(0.0f));
        int r = m.reduceGeneral({v, idx, negInf, zero}, {1}, body, Shape{{2}});
        m.setRoot(m.getTupleElement(r, 1, Shape{{2}}));        // the argmax indices
        Literal out = m.evaluate({Literal::make({{2, 3}}, {3, 9, 2, 5, 1, 8})});
        check("reduceGeneral argmax", approx(out.data, {1, 2}));  // row0 max@1, row1 max@2
    }

    // ── Scatter: a.at[:,2].set(v) — set column 2 of a 2x4 matrix ──────────
    {
        auto comb = std::make_shared<HloModule>();        // combiner returns the update
        {
            comb->parameter(0, Shape{{}});                // existing (ignored)
            int u = comb->parameter(1, Shape{{}});
            comb->setRoot(u);
        }
        HloModule m;
        int operand = m.parameter(0, Shape{{2, 4}});
        int idxv = m.parameter(1, Shape{{1}}, DType::I64); // exact scatter index = [2]
        int updates = m.parameter(2, Shape{{2}});         // new column values
        int s = m.scatter(operand, idxv, updates, comb);
        HloInstruction& I = m.last();
        I.scatter_update_window_dims = {0};               // updates dim 0 -> operand rows
        I.scatter_inserted_window_dims = {1};             // operand col is inserted (from index)
        I.scatter_dims_to_operand = {1};                  // index addresses operand dim 1
        I.scatter_index_vector_dim = 0;
        m.setRoot(s);
        Literal r = m.evaluate({Literal::make({{2, 4}}, {0, 0, 0, 0, 0, 0, 0, 0}),
                                Literal::makeI64({{1}}, {2}), Literal::r1({7, 9})});
        check("scatter set column with exact I64 index", approx(r.data, {0, 0, 7, 0, 0, 0, 9, 0}));
    }

    // ── deep chain: exercises liveness-based buffer reuse (free dead operands) ─
    {
        // 400 deep ops: each iteration does (x+1)-1 (bounded → stays 3). Every
        // op's input dies immediately, so the live set is O(1) while the graph is
        // O(400). Correctness here means the free-after-last-use pass never
        // released a still-needed buffer.
        HloModule m;
        int cur = m.parameter(0, Shape{{4}});
        int one = m.constant(Literal::r1({1, 1, 1, 1}));
        for (int k = 0; k < 200; ++k) {
            cur = m.binary(HloOp::Add, cur, one);        // +1
            cur = m.binary(HloOp::Subtract, cur, one);   // -1  → net 0
        }
        m.setRoot(cur);
        Literal r = m.evaluate({Literal::r1({3, 3, 3, 3})});
        check("deep 400-op chain (buffer reuse correctness)",
              approx(r.data, {3, 3, 3, 3}));
    }

    // ── graph fusion: same-shape elementwise DAG equals materialized execution ─
    {
        HloModule m;
        int x = m.parameter(0, Shape{{3, 4}});
        int y = m.parameter(1, Shape{{3, 4}});
        int scaled = m.binary(HloOp::Multiply, x, y);
        int shifted = m.binary(HloOp::Add, scaled, y);
        int nonlinear = m.unary(HloOp::Tanh, shifted);
        int result = m.unary(HloOp::Abs, nonlinear);
        m.setRoot(result);

        std::vector<float> xv(12), yv(12);
        for (int i = 0; i < 12; ++i) {
            xv[(size_t)i] = (float)(i - 5) * 0.25f;
            yv[(size_t)i] = (float)((i % 5) - 2) * 0.5f;
        }
        const std::vector<Literal> params = {
            Literal::make({{3, 4}}, xv), Literal::make({{3, 4}}, yv)};
        Literal fused = m.evaluate(params);
        Literal materialized = m.evaluateUnfused(params);
        check("fused multiply-add-tanh-abs chain is bit-identical to materialized HLO",
              bitwiseEqual(fused.data, materialized.data));
    }

    // A shared intermediate must remain materialized; its two downstream paths
    // can still fuse together at their final add without consuming it twice.
    {
        HloModule m;
        int x = m.parameter(0, Shape{{8}});
        int shared = m.unary(HloOp::Negate, x);
        int e = m.unary(HloOp::Exp, shared);
        int a = m.unary(HloOp::Abs, shared);
        int sum = m.binary(HloOp::Add, e, a);
        int root = m.unary(HloOp::Logistic, sum);
        m.setRoot(root);
        Literal input = Literal::r1({-2, -1, -0.5f, 0, 0.5f, 1, 2, 4});
        Literal fused = m.evaluate({input});
        Literal materialized = m.evaluateUnfused({input});
        check("fusion preserves shared-value semantics bit-for-bit",
              bitwiseEqual(fused.data, materialized.data));
    }

    // Compare/select are included in the fused elementwise region. The scalar
    // branch is read once per output while vector branches stay lane-aligned.
    {
        HloModule m;
        int x = m.parameter(0, Shape{{16}});
        int threshold = m.constant(Literal::scalar(0.25f));
        int thresholdVec = m.broadcast(threshold, Shape{{16}}, {});
        int predicate = m.compare(x, thresholdVec, "GE");
        int zero = m.constant(Literal::r1(std::vector<float>(16, 0.0f)));
        int positive = m.binary(HloOp::Maximum, x, zero);
        int negative = m.binary(HloOp::Minimum, x, zero);
        int selected = m.select(predicate, positive, negative);
        int squared = m.binary(HloOp::Multiply, selected, selected);
        m.unary(HloOp::Sqrt, squared);

        std::vector<float> input(16);
        for (int i = 0; i < 16; ++i) input[(size_t)i] = (float)(i - 8) * 0.2f;
        Literal literal = Literal::r1(input);
        Literal fused = m.evaluate({literal});
        Literal materialized = m.evaluateUnfused({literal});
        check("fused compare/select branches match materialized outputs exactly",
              bitwiseEqual(fused.data, materialized.data));
    }

    // Large arrays cross the evaluator's parallel threshold, exercising worker
    // chunk-local scratch while keeping each element's operation order exact.
    {
        constexpr int64_t n = 32768;
        HloModule m;
        int x = m.parameter(0, Shape{{n}});
        int y = m.parameter(1, Shape{{n}});
        int product = m.binary(HloOp::Multiply, x, y);
        int shifted = m.binary(HloOp::Add, product, x);
        int bounded = m.unary(HloOp::Tanh, shifted);
        int output = m.unary(HloOp::Abs, bounded);
        m.setRoot(output);

        std::vector<float> xv((size_t)n), yv((size_t)n);
        for (int64_t i = 0; i < n; ++i) {
            xv[(size_t)i] = (float)((i % 101) - 50) * 0.015625f;
            yv[(size_t)i] = (float)((i % 67) - 33) * 0.03125f;
        }
        std::vector<Literal> params = {
            Literal::make({{n}}, std::move(xv)), Literal::make({{n}}, std::move(yv))};
        Literal fused = m.evaluate(params);
        Literal materialized = m.evaluateUnfused(params);
        check("parallel fused elementwise region is bit-identical across all elements",
              bitwiseEqual(fused.data, materialized.data));
    }

    // A transformer-style bias epilogue fuses through a rank-1 to rank-2
    // broadcast, including the elementwise scale that produces the bias.
    {
        constexpr int64_t rows = 64, cols = 128;
        HloModule m;
        int matrix = m.parameter(0, Shape{{rows, cols}});
        int bias = m.parameter(1, Shape{{cols}});
        int factor = m.constant(Literal::r1(std::vector<float>((size_t)cols, 0.5f)));
        int scaledBias = m.binary(HloOp::Multiply, bias, factor);
        int broadcast = m.broadcast(scaledBias, Shape{{rows, cols}}, {1});
        int sum = m.binary(HloOp::Add, matrix, broadcast);
        int activation = m.unary(HloOp::Tanh, sum);
        int output = m.unary(HloOp::Abs, activation);
        m.setRoot(output);

        std::vector<float> values((size_t)(rows * cols));
        std::vector<float> biasValues((size_t)cols);
        for (size_t i = 0; i < values.size(); ++i)
            values[i] = (float)((int)(i % 61) - 30) * 0.03125f;
        for (size_t i = 0; i < biasValues.size(); ++i)
            biasValues[i] = (float)((int)(i % 23) - 11) * 0.0625f;
        std::vector<Literal> params = {
            Literal::make({{rows, cols}}, std::move(values)),
            Literal::r1(std::move(biasValues)),
        };
        Literal fused = m.evaluate(params);
        Literal materialized = m.evaluateUnfused(params);
        check("fused bias scale/broadcast/add/activation matches exactly",
              bitwiseEqual(fused.data, materialized.data));
    }

    // Reshape is a linear index-preserving fusion boundary when element counts
    // match; this covers a graph where a flat operation feeds a matrix op.
    {
        HloModule m;
        int x = m.parameter(0, Shape{{16}});
        int y = m.parameter(1, Shape{{4, 4}});
        int transformed = m.unary(HloOp::Negate, x);
        int reshaped = m.reshape(transformed, Shape{{4, 4}});
        int sum = m.binary(HloOp::Add, reshaped, y);
        int output = m.unary(HloOp::Tanh, sum);
        m.setRoot(output);
        Literal xv = Literal::r1({-2, -1, -0.5f, 0, 0.5f, 1, 2, 4,
                                  -3, -2, -1, 1, 2, 3, 4, 5});
        Literal yv = Literal::make({{4, 4}}, std::vector<float>(16, 0.125f));
        Literal fused = m.evaluate({xv, yv});
        Literal materialized = m.evaluateUnfused({xv, yv});
        check("fused elementwise graph through reshape matches exactly",
              bitwiseEqual(fused.data, materialized.data));
    }

    // Transpose maps each fused output index back to its input layout before a
    // preceding elementwise producer is evaluated.
    {
        HloModule m;
        int x = m.parameter(0, Shape{{2, 3}});
        int y = m.parameter(1, Shape{{3, 2}});
        int shifted = m.binary(HloOp::Add, x, m.constant(Literal::make({{2, 3}},
            {0.25f, -0.5f, 0.75f, -1.0f, 1.25f, -1.5f})));
        int transposed = m.transpose(shifted, {1, 0});
        int sum = m.binary(HloOp::Add, transposed, y);
        int output = m.unary(HloOp::Tanh, sum);
        m.setRoot(output);
        Literal xv = Literal::make({{2, 3}}, {1, 2, 3, 4, 5, 6});
        Literal yv = Literal::make({{3, 2}}, {-1, 2, -3, 4, -5, 6});
        Literal fused = m.evaluate({xv, yv});
        Literal materialized = m.evaluateUnfused({xv, yv});
        check("fused elementwise graph through transpose matches exactly",
              bitwiseEqual(fused.data, materialized.data));
    }

    // Equal input/output extents do not make a transpose's index map the
    // identity. This catches the shape-preserving case in the fused planner.
    {
        HloModule m;
        int x = m.parameter(0, Shape{{2, 2}});
        int shifted = m.unary(HloOp::Negate, x);
        int transposed = m.transpose(shifted, {1, 0});
        int output = m.unary(HloOp::Abs, transposed);
        m.setRoot(output);
        Literal input = Literal::make({{2, 2}}, {1.0f, -2.0f, -3.0f, 4.0f});
        Literal fused = m.evaluate({input});
        Literal materialized = m.evaluateUnfused({input});
        check("fused square transpose preserves the non-identity index map",
              bitwiseEqual(fused.data, materialized.data));
    }

    // Broadcast's dimension map can permute equal-sized axes even when the
    // output shape is unchanged, so it also needs index propagation.
    {
        HloModule m;
        int x = m.parameter(0, Shape{{2, 2}});
        int broadcast = m.broadcast(x, Shape{{2, 2}}, {1, 0});
        int output = m.unary(HloOp::Negate, broadcast);
        m.setRoot(output);
        Literal input = Literal::make({{2, 2}}, {1.0f, 2.0f, 3.0f, 4.0f});
        Literal fused = m.evaluate({input});
        Literal materialized = m.evaluateUnfused({input});
        check("fused shape-preserving broadcast applies its dimension map",
              bitwiseEqual(fused.data, materialized.data));
    }

    // Strided slice maps a compact result back to a subset of a producer's
    // coordinates. Keep the producer and consumer in one fused region.
    {
        HloModule m;
        int x = m.parameter(0, Shape{{5, 6}});
        int bias = m.parameter(1, Shape{{2, 3}});
        int shifted = m.unary(HloOp::Negate, x);
        int sliced = m.slice(shifted, {1, 0}, {5, 6}, {2, 2}, Shape{{2, 3}});
        int sum = m.binary(HloOp::Add, sliced, bias);
        int output = m.unary(HloOp::Tanh, sum);
        m.setRoot(output);
        std::vector<float> xv(30), yv(6);
        for (size_t i = 0; i < xv.size(); ++i)
            xv[i] = (static_cast<int>(i) - 14) * 0.125f;
        for (size_t i = 0; i < yv.size(); ++i)
            yv[i] = (static_cast<int>(i) - 2) * 0.25f;
        const std::vector<Literal> params = {
            Literal::make({{5, 6}}, std::move(xv)),
            Literal::make({{2, 3}}, std::move(yv)),
        };
        Literal fused = m.evaluate(params);
        Literal materialized = m.evaluateUnfused(params);
        check("fused strided slice matches materialized evaluation",
              bitwiseEqual(fused.data, materialized.data));
    }

    // Negative strides are supported by the interpreter's Slice semantics and
    // must preserve their reversed element mapping inside a fused region.
    {
        HloModule m;
        int x = m.parameter(0, Shape{{3, 4}});
        int shifted = m.unary(HloOp::Negate, x);
        int reversed = m.slice(shifted, {2, 3}, {-1, -1}, {-1, -1}, Shape{{3, 4}});
        int output = m.unary(HloOp::Abs, reversed);
        m.setRoot(output);
        Literal input = Literal::make({{3, 4}}, {
            1.0f, -2.0f, 3.0f, -4.0f,
            -5.0f, 6.0f, -7.0f, 8.0f,
            9.0f, -10.0f, 11.0f, -12.0f});
        Literal fused = m.evaluate({input});
        Literal materialized = m.evaluateUnfused({input});
        check("fused reverse slice matches materialized evaluation",
              bitwiseEqual(fused.data, materialized.data));
    }

    // Reverse is shape-preserving but still changes the index map. Combining
    // both axes checks that reverse coordinates are applied before producers.
    {
        HloModule m;
        int x = m.parameter(0, Shape{{2, 3}});
        int shifted = m.binary(HloOp::Add, x, m.constant(Literal::make(
            {{2, 3}}, {0.5f, -0.25f, 0.75f, -1.0f, 1.25f, -1.5f})));
        int reversed = m.reverse(shifted, {0, 1});
        int output = m.unary(HloOp::Tanh, reversed);
        m.setRoot(output);
        Literal input = Literal::make({{2, 3}}, {1, -2, 3, 4, -5, 6});
        Literal fused = m.evaluate({input});
        Literal materialized = m.evaluateUnfused({input});
        check("fused reverse applies each selected axis map",
              bitwiseEqual(fused.data, materialized.data));
    }

    // DynamicSlice uses runtime scalar starts. Their scalar computations stay
    // available to the fused data path, which must apply the evaluator's clamp.
    {
        HloModule m;
        int x = m.parameter(0, Shape{{4, 5}});
        int rowStartInput = m.parameter(1, Shape{});
        int colStart = m.parameter(2, Shape{});
        int rowStart = m.binary(HloOp::Add, rowStartInput, m.constant(Literal::scalar(1.0f)));
        int bias = m.parameter(3, Shape{{2, 3}});
        int shifted = m.unary(HloOp::Negate, x);
        int sliced = m.dynamicSlice(shifted, {rowStart, colStart}, {2, 3}, Shape{{2, 3}});
        int sum = m.binary(HloOp::Add, sliced, bias);
        int output = m.unary(HloOp::Tanh, sum);
        m.setRoot(output);

        std::vector<float> source(20), biasValues(6);
        for (size_t i = 0; i < source.size(); ++i)
            source[i] = (static_cast<int>(i) - 8) * 0.125f;
        for (size_t i = 0; i < biasValues.size(); ++i)
            biasValues[i] = (static_cast<int>(i) - 2) * 0.25f;
        for (const auto starts : {std::pair<float, float>{0.0f, 2.0f},
                                  std::pair<float, float>{9.0f, -3.0f}}) {
            const std::vector<Literal> params = {
                Literal::make({{4, 5}}, source),
                Literal::scalar(starts.first),
                Literal::scalar(starts.second),
                Literal::make({{2, 3}}, biasValues),
            };
            Literal fused = m.evaluate(params);
            Literal materialized = m.evaluateUnfused(params);
            check("fused dynamic slice matches runtime start and clamp semantics",
                  bitwiseEqual(fused.data, materialized.data));
        }
    }

    // Pad emits either an input coordinate or the fill scalar. The following
    // unary operation is fused with that selection, including interior gaps.
    {
        HloModule m;
        int x = m.parameter(0, Shape{{2, 2}});
        int fill = m.parameter(1, Shape{});
        int padded = m.pad(x, fill, {1, 0}, {0, 1}, {1, 1}, Shape{{4, 4}});
        int output = m.unary(HloOp::Tanh, padded);
        m.setRoot(output);
        const std::vector<Literal> params = {
            Literal::make({{2, 2}}, {1.0f, -2.0f, 3.0f, -4.0f}),
            Literal::scalar(-0.75f),
        };
        Literal fused = m.evaluate(params);
        Literal materialized = m.evaluateUnfused(params);
        check("fused edge and interior padding matches materialized evaluation",
              bitwiseEqual(fused.data, materialized.data));
    }

    // Concatenate along an interior axis, then consume it in the same fused
    // region. This exercises row-major outer/axis/inner mapping with three
    // differently sized inputs and compares against materialized HLO.
    {
        HloModule m;
        int a = m.parameter(0, Shape{{2, 1, 2}});
        int b = m.parameter(1, Shape{{2, 2, 2}});
        int c = m.parameter(2, Shape{{2, 1, 2}});
        int joined = m.concatenate({a, b, c}, 1, Shape{{2, 4, 2}});
        int output = m.unary(HloOp::Negate, joined);
        m.setRoot(output);
        const std::vector<Literal> params = {
            Literal::make({{2, 1, 2}}, {1, 2, 7, 8}),
            Literal::make({{2, 2, 2}}, {3, 4, 5, 6, 9, 10, 11, 12}),
            Literal::make({{2, 1, 2}}, {13, 14, 15, 16}),
        };
        Literal fused = m.evaluate(params);
        Literal materialized = m.evaluateUnfused(params);
        check("interior-axis concatenate fusion matches materialized evaluation",
              fused.shape == Shape{{2, 4, 2}} &&
              bitwiseEqual(fused.data, materialized.data) &&
              approx(fused.data, {-1, -2, -3, -4, -5, -6, -13, -14,
                                  -7, -8, -9, -10, -11, -12, -15, -16}));
    }

    // Gather's table and runtime indices stay materialized; its output can
    // join a downstream elementwise region. Cover explicit index vectors,
    // clamped starts, and implicit vector dimensions with batched indices.
    {
        HloModule m;
        int table = m.parameter(0, Shape{{4, 3}});
        int indices = m.parameter(1, Shape{{2, 1}});
        int gathered = m.gather(table, indices, Shape{{2, 3}});
        HloInstruction& gather = m.last();
        gather.gather_offset_dims = {1};
        gather.gather_collapsed = {0};
        gather.gather_start_map = {0};
        gather.gather_slice_sizes = {1, 3};
        gather.gather_index_vector_dim = 1;
        int output = m.unary(HloOp::Negate, gathered);
        m.setRoot(output);
        const std::vector<Literal> params = {
            Literal::make({{4, 3}}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}),
            Literal::make({{2, 1}}, {99, -7}),
        };
        Literal fused = m.evaluate(params);
        Literal materialized = m.evaluateUnfused(params);
        check("clamped gather fusion matches materialized evaluation",
              fused.shape == Shape{{2, 3}} &&
              bitwiseEqual(fused.data, materialized.data) &&
              approx(fused.data, {-10, -11, -12, -1, -2, -3}));
    }
    {
        HloModule m;
        int table = m.parameter(0, Shape{{4, 2}});
        int indices = m.parameter(1, Shape{{2, 2}});
        int gathered = m.gather(table, indices, Shape{{2, 2, 2}});
        HloInstruction& gather = m.last();
        gather.gather_offset_dims = {2};
        gather.gather_collapsed = {0};
        gather.gather_start_map = {0};
        gather.gather_slice_sizes = {1, 2};
        gather.gather_index_vector_dim = 2;
        int output = m.unary(HloOp::Negate, gathered);
        m.setRoot(output);
        const std::vector<Literal> params = {
            Literal::make({{4, 2}}, {1, 2, 3, 4, 5, 6, 7, 8}),
            Literal::make({{2, 2}}, {3, 0, 1, 2}),
        };
        Literal fused = m.evaluate(params);
        Literal materialized = m.evaluateUnfused(params);
        check("batched gather fusion matches materialized evaluation",
              fused.shape == Shape{{2, 2, 2}} &&
              bitwiseEqual(fused.data, materialized.data) &&
              approx(fused.data, {-7, -8, -1, -2, -3, -4, -5, -6}));
    }

    // StableHLO batching pairs operand axis 0 with start_indices axis 0;
    // remaining index axes still form output batch axes. The index vector
    // addresses operand axes 2 and 1 while the gathered window spans axis 2.
    {
        HloModule m;
        int table = m.parameter(0, Shape{{2, 3, 4, 2}});
        int indices = m.parameter(1, Shape{{2, 2, 3, 2}}, DType::I64);
        int gathered = m.gather(table, indices, Shape{{2, 2, 3, 2, 2}});
        HloInstruction& gather = m.last();
        gather.gather_offset_dims = {3, 4};
        gather.gather_collapsed = {1};
        gather.gather_start_map = {2, 1};
        gather.gather_slice_sizes = {1, 1, 2, 2};
        gather.gather_index_vector_dim = 3;
        gather.gather_operand_batching_dims = {0};
        gather.gather_start_indices_batching_dims = {0};
        int output = m.unary(HloOp::Negate, gathered);
        m.setRoot(output);

        std::vector<float> tableData(48), expected;
        std::vector<int64_t> indexData(24);
        for (int b = 0; b < 2; ++b)
            for (int row = 0; row < 3; ++row)
                for (int col = 0; col < 4; ++col)
                    for (int feature = 0; feature < 2; ++feature)
                        tableData[((b * 3 + row) * 4 + col) * 2 + feature] =
                            static_cast<float>(100 * b + 20 * row + 2 * col + feature);
        for (int b = 0; b < 2; ++b) {
            for (int extraBatch = 0; extraBatch < 2; ++extraBatch) {
                for (int position = 0; position < 3; ++position) {
                    const size_t index = (size_t)(((b * 2 + extraBatch) * 3 + position) * 2);
                    indexData[index] = (position + extraBatch) % 4;
                    indexData[index + 1] = (b + position) % 3;
                    const int startCol = std::min((position + extraBatch) % 4, 2);
                    const int startRow = (b + position) % 3;
                    for (int colOffset = 0; colOffset < 2; ++colOffset)
                        for (int feature = 0; feature < 2; ++feature) {
                            const size_t tableIndex =
                                (size_t)(((b * 3 + startRow) * 4 + startCol + colOffset) * 2 + feature);
                            expected.push_back(-tableData[tableIndex]);
                        }
                }
            }
        }
        const std::vector<Literal> params = {
            Literal::make({{2, 3, 4, 2}}, tableData),
            Literal::makeI64({{2, 2, 3, 2}}, indexData),
        };
        Literal fused = m.evaluate(params);
        Literal materialized = m.evaluateUnfused(params);
        const std::string batchBlob = serialize(m);
        HloModule roundTrip;
        const bool restored = deserialize(batchBlob, roundTrip);
        Literal restoredResult = restored ? roundTrip.evaluate(params) : Literal{};
        check("I64 operand/index batching Gather round-trips both extensions and matches references",
              fused.shape == Shape{{2, 2, 3, 2, 2}} &&
              bitwiseEqual(fused.data, materialized.data) &&
              bitwiseEqual(fused.data, restoredResult.data) &&
              approx(fused.data, expected));
        const size_t extension = batchBlob.rfind("GBA1");
        HloModule legacyBody;
        check("VXLA1 base record remains readable without batching extension",
              extension != std::string::npos &&
              deserialize(batchBlob.substr(0, extension), legacyBody));
        const size_t integerExtension = batchBlob.find("ITP1");
        HloModule gatherExtensionOnly;
        check("existing GBA1 records remain readable without the newer integer trailer",
              extension != std::string::npos && integerExtension != std::string::npos &&
              deserialize(batchBlob.substr(0, integerExtension), gatherExtensionOnly) &&
              gatherExtensionOnly.instr(gathered).gather_operand_batching_dims ==
                  std::vector<int64_t>{0});
    }
    {
        HloModule m;
        int table = m.parameter(0, Shape{{2, 3, 2}});
        int indices = m.parameter(1, Shape{{3, 2, 1}});
        int gathered = m.gather(table, indices, Shape{{3, 2, 2}});
        HloInstruction& gather = m.last();
        gather.gather_offset_dims = {2};
        gather.gather_collapsed = {1};
        gather.gather_start_map = {1};
        gather.gather_slice_sizes = {1, 1, 2};
        gather.gather_index_vector_dim = 2;
        gather.gather_operand_batching_dims = {0};
        gather.gather_start_indices_batching_dims = {0};
        m.setRoot(gathered);
        std::string error;
        check("Gather validation rejects mismatched paired batch extents",
              !m.validate(error) && error.find("gather dimension metadata") != std::string::npos);
    }

    std::printf("\n%d / %d passed\n", g_pass, g_total);
    return (g_pass == g_total) ? 0 : 1;
}
