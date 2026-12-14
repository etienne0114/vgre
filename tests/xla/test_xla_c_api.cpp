// XLA executable C ABI — serialize an HLO module, compile, execute via the C API.
// Models the PJRT compile→executable→execute lifecycle over the HLO engine.

#include "vgre/xla/hlo.h"
#include "vgre/xla/hlo_serialize.h"
#include "vgre/xla/xla_c_api.h"

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <thread>
#include <vector>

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

int main() {
    std::printf("=== XLA executable C ABI (compile/execute) ===\n");

    // Build a dense layer: relu(x@W + b), x:[2,3] W:[3,2] b:[2].
    HloModule m;
    int x = m.parameter(0, Shape{{2, 3}});
    int W = m.parameter(1, Shape{{3, 2}});
    int b = m.parameter(2, Shape{{2}});
    int xw = m.dot(x, W);
    int bb = m.broadcast(b, Shape{{2, 2}}, {1});
    int z = m.binary(HloOp::Add, xw, bb);
    int zero = m.broadcast(m.constant(Literal::scalar(0.0f)), Shape{{2, 2}}, {});
    m.binary(HloOp::Maximum, z, zero);

    // ── serialize → deserialize round-trip preserves semantics ───────────
    std::string blob = serialize(m);
    check("serialize produces a non-trivial blob", blob.size() > 16);
    {
        HloModule m2;
        check("deserialize succeeds", deserialize(blob, m2));
        check("deserialized module has same instruction count", m2.size() == m.size());
    }

    // ── compile via C ABI ────────────────────────────────────────────────
    uint64_t exe = vgre_xla_compile(blob.data(), blob.size());
    check("vgre_xla_compile returns a handle", exe != 0);
    check("output numel reported (2x2 = 4)", vgre_xla_output_numel(exe) == 4);

    // ── execute via C ABI with flat float buffers ───────────────────────
    std::vector<float> xd = {1, 2, 3, -1, -1, -1};  // [2,3]
    std::vector<float> Wd = {1, 0, 0, 1, 1, 1};      // [3,2]
    std::vector<float> bd = {-10, 0};                // [2]
    const float* ins[3] = {xd.data(), Wd.data(), bd.data()};
    int64_t numels[3] = {6, 6, 2};
    std::vector<float> out(4, -999.0f);
    int64_t n = vgre_xla_execute(exe, ins, numels, 3, out.data(), 4);
    check("execute wrote 4 outputs", n == 4);
    // row0 [1,2,3]·W=[4,5]; +b=[-6,5]; relu=[0,5]; row1 [-1,-1,-1]·W=[-2,-2];+b=[-12,-2];relu=[0,0]
    check("C-ABI result matches reference", approx(out, {0, 5, 0, 0}));

    // Batched Gather through the public builder C ABI. The explicit batching
    // pair is retained through builder compilation and execution.
    {
        const int64_t operandDims[] = {2, 3, 2};
        const int64_t indexDims[] = {2, 2, 1};
        const int64_t resultDims[] = {2, 2, 2};
        const int64_t offsetDims[] = {2};
        const int64_t collapsedDims[] = {1};
        const int64_t startMap[] = {1};
        const int64_t sliceSizes[] = {1, 1, 2};
        const int64_t operandBatchDims[] = {0};
        const int64_t indicesBatchDims[] = {0};
        const float tableData[] = {1, 2, 3, 4, 5, 6, 10, 20, 30, 40, 50, 60};
        const float indexData[] = {2, 0, 1, 2};
        uint64_t builder = vgre_xla_builder_new();
        const int table = vgre_xla_b_parameter(builder, 0, operandDims, 3);
        const int indices = vgre_xla_b_parameter(builder, 1, indexDims, 3);
        const int gathered = vgre_xla_b_gather_with_batching(
            builder, table, indices, resultDims, 3, offsetDims, 1,
            collapsedDims, 1, startMap, 1, sliceSizes, 3, 2,
            operandBatchDims, 1, indicesBatchDims, 1);
        const int negated = vgre_xla_b_unary(builder, (int)HloOp::Negate, gathered);
        vgre_xla_b_set_root(builder, negated);
        const uint64_t batchedExe = vgre_xla_b_compile(builder);
        const float* batchedInputs[] = {tableData, indexData};
        const int64_t batchedNumels[] = {12, 4};
        float batchedOutput[8] = {};
        const int64_t written = vgre_xla_execute(
            batchedExe, batchedInputs, batchedNumels, 2, batchedOutput, 8);
        check("C-ABI batched Gather dimension pairs execute correctly",
              written == 8 && approx(std::vector<float>(batchedOutput, batchedOutput + 8),
                                     {-5, -6, -1, -2, -30, -40, -50, -60}));
        vgre_xla_free(batchedExe);
    }

    // Typed execution keeps i64 Gather coordinates exact all the way from the
    // caller's buffer through the C builder and evaluator.
    {
        const int64_t operandDims[] = {4, 2};
        const int64_t indexDims[] = {4, 1};
        const int64_t resultDims[] = {4, 2};
        const int64_t offsetDims[] = {1};
        const int64_t collapsedDims[] = {0};
        const int64_t startMap[] = {0};
        const int64_t sliceSizes[] = {1, 2};
        const float tableData[] = {1, 2, 3, 4, 5, 6, 7, 8};
        const int64_t indexData[] = {
            2, 0, std::numeric_limits<int64_t>::max(),
            std::numeric_limits<int64_t>::min()};
        uint64_t builder = vgre_xla_builder_new();
        const int table = vgre_xla_b_parameter_typed(
            builder, 0, operandDims, 2, VGRE_XLA_F32);
        const int indices = vgre_xla_b_parameter_typed(
            builder, 1, indexDims, 2, VGRE_XLA_I64);
        const int gathered = vgre_xla_b_gather(
            builder, table, indices, resultDims, 2, offsetDims, 1,
            collapsedDims, 1, startMap, 1, sliceSizes, 2, 1);
        vgre_xla_b_set_root(builder, gathered);
        const uint64_t typedExe = vgre_xla_b_compile(builder);
        const void* typedInputs[] = {tableData, indexData};
        const int64_t typedNumels[] = {8, 4};
        const int typedDtypes[] = {VGRE_XLA_F32, VGRE_XLA_I64};
        float typedOutput[8] = {};
        const int64_t typedWritten = vgre_xla_execute_typed(
            typedExe, typedInputs, typedNumels, typedDtypes, 2, typedOutput, 8);
        check("typed C ABI preserves i64 Gather indices and clamps integer extremes",
              typedWritten == 8 &&
              approx(std::vector<float>(typedOutput, typedOutput + 8),
                     {5, 6, 1, 2, 7, 8, 1, 2}));
        const int wrongDtypes[] = {VGRE_XLA_F32, VGRE_XLA_F32};
        check("typed C ABI rejects an index dtype mismatch",
              vgre_xla_execute_typed(typedExe, typedInputs, typedNumels,
                                     wrongDtypes, 2, typedOutput, 8) == -1);
        const float* legacyInputs[] = {tableData, tableData};
        check("legacy float C ABI reports typed-index inputs explicitly",
              vgre_xla_execute(typedExe, legacyInputs, typedNumels, 2, typedOutput, 8) == -1 &&
              std::strstr(vgre_xla_last_error(), "typed") != nullptr);
        vgre_xla_free(typedExe);

        HloModule serializedModule;
        const int serializedTable = serializedModule.parameter(0, Shape{{4, 2}});
        const int serializedIndices = serializedModule.parameter(
            1, Shape{{4, 1}}, DType::I64);
        const int serializedGather = serializedModule.gather(
            serializedTable, serializedIndices, Shape{{4, 2}});
        HloInstruction& serializedGatherInst = serializedModule.last();
        serializedGatherInst.gather_offset_dims = {1};
        serializedGatherInst.gather_collapsed = {0};
        serializedGatherInst.gather_start_map = {0};
        serializedGatherInst.gather_slice_sizes = {1, 2};
        serializedGatherInst.gather_index_vector_dim = 1;
        serializedModule.setRoot(serializedGather);
        const std::string typedBlob = serialize(serializedModule);
        const uint64_t serializedExe = vgre_xla_compile(typedBlob.data(), typedBlob.size());
        float serializedOutput[8] = {};
        const int64_t serializedWritten = vgre_xla_execute_typed(
            serializedExe, typedInputs, typedNumels, typedDtypes, 2,
            serializedOutput, 8);
        check("serialized typed module compiles and executes through the public C ABI",
              serializedWritten == 8 &&
              approx(std::vector<float>(serializedOutput, serializedOutput + 8),
                     {5, 6, 1, 2, 7, 8, 1, 2}));
        vgre_xla_free(serializedExe);
    }

    // I32 constant indices have a real builder path while table parameters
    // continue to use the original float32 execution ABI.
    {
        const int64_t tableDims[] = {3, 1};
        const int64_t indexDims[] = {2, 1};
        const int64_t resultDims[] = {2, 1};
        const int64_t offsetDims[] = {1};
        const int64_t collapsedDims[] = {0};
        const int64_t startMap[] = {0};
        const int64_t sliceSizes[] = {1, 1};
        const int32_t indexData[] = {2, 0};
        uint64_t builder = vgre_xla_builder_new();
        const int table = vgre_xla_b_parameter(builder, 0, tableDims, 2);
        const int indices = vgre_xla_b_constant_i32(
            builder, indexDims, 2, indexData, 2);
        const int gathered = vgre_xla_b_gather(
            builder, table, indices, resultDims, 2, offsetDims, 1,
            collapsedDims, 1, startMap, 1, sliceSizes, 2, 1);
        vgre_xla_b_set_root(builder, gathered);
        const uint64_t constantExe = vgre_xla_b_compile(builder);
        const float tableData[] = {4, 5, 6};
        const float* inputs[] = {tableData};
        const int64_t numels[] = {3};
        float output[2] = {};
        const int64_t written = vgre_xla_execute(
            constantExe, inputs, numels, 1, output, 2);
        check("I32 constant Gather indices execute through the C builder",
              written == 2 && approx(std::vector<float>(output, output + 2), {6, 4}));
        vgre_xla_free(constantExe);

        const int64_t index64Data[] = {2, 0};
        uint64_t i64Builder = vgre_xla_builder_new();
        const int table64 = vgre_xla_b_parameter(i64Builder, 0, tableDims, 2);
        const int indices64 = vgre_xla_b_constant_i64(
            i64Builder, indexDims, 2, index64Data, 2);
        const int gathered64 = vgre_xla_b_gather(
            i64Builder, table64, indices64, resultDims, 2, offsetDims, 1,
            collapsedDims, 1, startMap, 1, sliceSizes, 2, 1);
        vgre_xla_b_set_root(i64Builder, gathered64);
        const uint64_t i64ConstantExe = vgre_xla_b_compile(i64Builder);
        float output64[2] = {};
        const int64_t written64 = vgre_xla_execute(
            i64ConstantExe, inputs, numels, 1, output64, 2);
        check("I64 constant Gather indices execute through the C builder",
              written64 == 2 && approx(std::vector<float>(output64, output64 + 2), {6, 4}));
        vgre_xla_free(i64ConstantExe);
    }

    // ── error handling ───────────────────────────────────────────────────
    check("bad handle → -1", vgre_xla_execute(999999, ins, numels, 3, out.data(), 4) == -1);
    check("too-small capacity → -1", vgre_xla_execute(exe, ins, numels, 3, out.data(), 2) == -1);
    check("garbage blob → handle 0", vgre_xla_compile("nope", 4) == 0);

    vgre_xla_free(exe);
    check("freed handle no longer executes", vgre_xla_output_numel(exe) == -1);

    // ── multi-output: a module whose root is a Tuple (e.g. a training step) ──
    {
        HloModule mm;
        int p = mm.parameter(0, Shape{{2}});
        int q = mm.parameter(1, Shape{{2}});
        int sum = mm.binary(HloOp::Add, p, q);
        int diff = mm.binary(HloOp::Subtract, p, q);
        mm.setRoot(mm.tuple({sum, diff}));            // two outputs
        std::string blob2 = serialize(mm);
        uint64_t e2 = vgre_xla_compile(blob2.data(), blob2.size());
        std::vector<float> pd = {5, 7}, qd = {1, 2};
        const float* ins2[2] = {pd.data(), qd.data()};
        int64_t nm2[2] = {2, 2};
        std::vector<float> out2(4, 0.0f);
        int64_t got = vgre_xla_execute_multi(e2, ins2, nm2, 2, out2.data(), 4);
        check("execute_multi returns 4 total elements", got == 4);
        // [sum(5+1,7+2)=6,9][diff(5-1,7-2)=4,5]
        check("execute_multi concatenates both outputs", approx(out2, {6, 9, 4, 5}));
        vgre_xla_free(e2);
    }

    {
        HloModule typedMulti;
        const int table = typedMulti.parameter(0, Shape{{3, 1}});
        const int indices = typedMulti.parameter(1, Shape{{2, 1}}, DType::I32);
        const int gathered = typedMulti.gather(table, indices, Shape{{2, 1}});
        HloInstruction& gather = typedMulti.last();
        gather.gather_offset_dims = {1};
        gather.gather_collapsed = {0};
        gather.gather_start_map = {0};
        gather.gather_slice_sizes = {1, 1};
        gather.gather_index_vector_dim = 1;
        const int negated = typedMulti.unary(HloOp::Negate, gathered);
        typedMulti.setRoot(typedMulti.tuple({gathered, negated}));
        const std::string typedMultiBlob = serialize(typedMulti);
        const uint64_t typedMultiExe = vgre_xla_compile(
            typedMultiBlob.data(), typedMultiBlob.size());
        const float tableData[] = {4, 5, 6};
        const int32_t indexData[] = {2, 0};
        const void* inputs[] = {tableData, indexData};
        const int64_t numels[] = {3, 2};
        const int dtypes[] = {VGRE_XLA_F32, VGRE_XLA_I32};
        float output[4] = {};
        const int64_t written = vgre_xla_execute_multi_typed(
            typedMultiExe, inputs, numels, dtypes, 2, output, 4);
        check("typed multi-output execution binds exact integer Gather inputs",
              written == 4 && approx(std::vector<float>(output, output + 4),
                                     {6, 4, -6, -4}));
        vgre_xla_free(typedMultiExe);
    }

    // ── production: structured error reporting via vgre_xla_last_error ───────
    {
        std::vector<float> tmp(4);
        const float* z[3] = {nullptr, nullptr, nullptr};
        int64_t zn[3] = {0, 0, 0};
        vgre_xla_execute(424242, z, zn, 0, tmp.data(), 4);
        check("bad-handle error message set", std::strlen(vgre_xla_last_error()) > 0);
        check("garbage-blob compile error message set",
              (vgre_xla_compile("xx", 2) == 0) && std::strlen(vgre_xla_last_error()) > 0);
    }

    // ── production: concurrent execution of one executable from many threads ─
    {
        HloModule cm;
        int a = cm.parameter(0, Shape{{64, 64}});
        int b = cm.parameter(1, Shape{{64, 64}});
        cm.dot(a, b);                                   // 64x64 matmul (hits parallelFor)
        std::string cblob = serialize(cm);
        uint64_t ce = vgre_xla_compile(cblob.data(), cblob.size());
        std::vector<float> A(64 * 64, 1.0f), B(64 * 64, 2.0f);
        const float* ci[2] = {A.data(), B.data()};
        int64_t cn[2] = {64 * 64, 64 * 64};
        std::atomic<int> ok_count{0};
        const int NT = 8;
        std::vector<std::thread> threads;
        for (int t = 0; t < NT; ++t) {
            threads.emplace_back([&] {
                for (int rep = 0; rep < 20; ++rep) {
                    std::vector<float> o(64 * 64, -1.0f);
                    int64_t n = vgre_xla_execute(ce, ci, cn, 2, o.data(), 64 * 64);
                    // each row·col = sum_k 1*2 = 128 for all elements
                    bool good = (n == 64 * 64) && o[0] == 128.0f && o[64 * 64 - 1] == 128.0f;
                    if (good) ok_count.fetch_add(1);
                }
            });
        }
        for (auto& th : threads) th.join();
        check("concurrent execution: all threads correct", ok_count.load() == NT * 20);
        vgre_xla_free(ce);
    }

    // ── production: engine telemetry (vgre_xla_stats) ────────────────────────
    {
        uint64_t c0 = 0, e0 = 0, x0 = 0;
        vgre_xla_stats(&c0, &e0, &x0);
        // compile + execute a trivial module, then confirm the counters advanced
        HloModule tm;
        int p = tm.parameter(0, Shape{{2}});
        tm.unary(HloOp::Negate, p);
        std::string tb = serialize(tm);
        uint64_t te = vgre_xla_compile(tb.data(), tb.size());
        std::vector<float> ti = {1, 2}, to(2, 0);
        const float* tip[1] = {ti.data()};
        int64_t tin[1] = {2};
        vgre_xla_execute(te, tip, tin, 1, to.data(), 2);
        vgre_xla_execute(99999999, tip, tin, 1, to.data(), 2);  // one failure
        uint64_t c1 = 0, e1 = 0, x1 = 0;
        vgre_xla_stats(&c1, &e1, &x1);
        check("stats: compile count advanced", c1 > c0);
        check("stats: execute count advanced", e1 > e0);
        check("stats: error count advanced", x1 > x0);
        vgre_xla_free(te);
    }

    std::printf("\n%d / %d passed\n", g_pass, g_total);
    return (g_pass == g_total) ? 0 : 1;
}
