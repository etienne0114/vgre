// Every CUDA-runtime / driver / library / C API entry point that may touch device memory
// on the host must start with VGRE_HOST_ACCESS(), so data the GPU tier keeps resident
// (vgre/core/device_residency.h) is brought back — and re-uploaded later — around it, or
// with VGRE_HOST_ARGS(...) naming every one of its pointer parameters (then only their
// allocations are synced): allowed only when it has no array-of-pointers parameter.
// This test reads the sources and fails on any exported function definition without it,
// so a new entry point cannot silently read stale device memory on a discrete GPU.
//
// Exempt: entry points that never touch device contents (queries, streams, events,
// allocation, module loading) and those that handle it precisely themselves (the
// 1-D memcpy / memset family, which reaches MemoryManager's hooked copies, kernel
// launches, which go through the engine, and graph launches, whose nodes sync what each
// touches when it runs on the stream). The list below is the whole policy.
#undef NDEBUG
#include <algorithm>
#include <cctype>
#include <cstring>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <regex>
#include <sstream>
#include <string>
#include <vector>

#ifndef VGRE_SOURCE_DIR
#error "VGRE_SOURCE_DIR must name the source tree"
#endif

// Every .cpp under these directories, and these files.
static const char* kDirs[] = {"src/api/cublas", "src/api/cublaslt", "src/api/cudnn", "src/api/cufft",
                              "src/api/curand", "src/api/cusolver", "src/api/cusparse", "src/api/nccl",
                              "src/api/cudart", "src/api/cuda_driver"};
static const char* kExtra[] = {"src/api/cuda_ipc_memory.cpp", "src/api/cuda_virtual_memory.cpp",
                               "src/api/cuda_external_semaphore.cpp", "src/api/vgre_c_api.cpp",
                               "src/api/vgre_c_api_graphs.cpp", "src/api/vgre_c_api_telemetry.cpp",
                               "src/api/vgre_ext.cpp"};

static const std::regex kName(
    R"(^(?:[A-Za-z_][\w:<>,\*\s]*?[\s\*&])?((?:cuda|cu[A-Z]|cublas|cudnn|cufft|curand|cusolver|cusparse|nccl|vgre_)\w*)\s*\()");
static const std::regex kExempt(
    R"(^(?:)"
    R"(cuda(?:Malloc|Free|LaunchKernel|LaunchCooperativeKernel|DeviceSynchronize|ThreadSynchronize|StreamSynchronize|Stream|Event|Get|Peek|SetDevice|DeviceGet|DeviceSet|DriverGetVersion|RuntimeGetVersion|FuncGet|FuncSet|Occupancy|PointerGetAttributes|MemGetInfo|ChooseDevice|Profiler|ConfigureCall|SetupArgument|PushCallConfiguration|PopCallConfiguration|Register|Unregister|InitDevice|SetValidDevices|SetDeviceFlags)\w*)"
    R"(|cuda(?:Memcpy|MemcpyAsync|Memset|MemsetAsync|GraphLaunch))"
    R"(|cuGraphLaunch|vgre_graphLaunch)"
    R"(|cu(?:Init|DriverGetVersion|Device|Ctx|Stream|Event|GetError|Module|Func|Launch|MemAlloc|MemFree|MemGetInfo|Occupancy|PointerGetAttribute|GetProcAddress|GetExportTable|Library|Kernel)\w*)"
    R"(|cu(?:MemcpyHtoD|MemcpyDtoH|MemcpyDtoD|MemcpyHtoDAsync|MemcpyDtoHAsync|MemcpyDtoDAsync)(?:_v2)?)"
    R"(|vgre_(?:set_config|get_config|init|get_device_count|set_device|get_device|get_device_properties|synchronize|drain|malloc\w*|free\w*|memcpy|memset|device_\w+|register_kernel|module_\w+|launch_kernel\w*|stream_\w+|get_\w+|tensor_core_caps|set_\w+|export_\w+|reset_cache_stats|credits_\w+|cluster_world_size|cluster_get_security_info|cluster_set_security|pool_\w+))"
    R"()$)");

// The parameters of a parameter list (comments dropped), split at top-level commas.
static std::vector<std::string> splitParams(std::string p) {
    p = std::regex_replace(p, std::regex(R"(/\*[\s\S]*?\*/|//[^\n]*)"), " ");
    std::vector<std::string> out;
    std::string cur;
    int depth = 0;
    for (char c : p) {
        if (c == '(' || c == '<' || c == '[') ++depth;
        if (c == ')' || c == '>' || c == ']') --depth;
        if (c == ',' && depth == 0) { out.push_back(cur); cur.clear(); } else cur += c;
    }
    out.push_back(cur);
    return out;
}

// Where VGRE_HOST_ARGS is allowed. A call's operands must all be its pointer arguments:
//  - files whose calls reach device memory through handles (cuDNN's backend, graph, RNN,
//    attention and dropout APIs, cufftXt) keep VGRE_HOST_ACCESS();
//  - so do calls taking a handle that holds device pointers (cuSPARSE's generic-API
//    descriptors, cuDNN dropout / RNN / attention / backend / fused-op descriptors, cublasLt
//    descriptors, NCCL communicators, cufftXt descriptors);
//  - and every pointer parameter must point to plain values (numbers, complex, half; void
//    for data) — a pointer to a struct or a handle may lead to more device memory.
static const std::regex kArgsExcludedFile(
    R"(.*/(cudnn_backend_api|cudnn_graph|cudnn_attention|cudnn_dropout|cudnn_rnn|cufft_xt)\.cpp$)");
static const std::regex kHoldsPointers(
    R"(\b(cusparse(?!MatDescr_t)\w*Descr_t|cudnn(Dropout|RNN|RNNData|Attn|MultiHeadAttn|SeqData|Backend|FusedOps)\w*_t|cudaLibXtDesc\w*|cublasLt\w*|ncclComm_t)\b)");
static const std::regex kValuePointee(
    R"(^(void|bool|char|short|int|long|long long|size_t|ptrdiff_t|u?int(8|16|32|64)_t|float|double|__half|half|__nv_bfloat16|cuComplex|cuDoubleComplex|cuFloatComplex|cufftComplex|cufftDoubleComplex|cufftReal|cufftDoubleReal)$)");

// VGRE_HOST_ARGS(...) at src[j]: "" when it names every pointer parameter of `params`, all
// of them point to plain values and no parameter is a handle holding device pointers, else
// the reason.
static std::string checkHostArgs(const std::string& rel, const std::string& src, size_t j,
                                 const std::string& params) {
    if (std::regex_match(rel, kArgsExcludedFile)) return "this file's calls reach device memory through handles";
    const size_t open = j + std::strlen("VGRE_HOST_ARGS(");
    const size_t close = src.find(')', open);
    if (close == std::string::npos) return "an unterminated VGRE_HOST_ARGS";
    std::vector<std::string> named;
    for (std::string a : splitParams(src.substr(open, close - open))) {
        a.erase(std::remove_if(a.begin(), a.end(), [](unsigned char c) { return std::isspace(c); }), a.end());
        named.push_back(a);
    }
    for (const std::string& raw : splitParams(params)) {
        std::string p = raw;
        if (p.find_first_not_of(" \t\r\n") == std::string::npos || std::regex_match(p, std::regex(R"(\s*void\s*)")))
            continue;
        if (std::regex_search(p, kHoldsPointers)) return "a handle holding device pointers (" + p + ")";
        const bool pointer = p.find('*') != std::string::npos || p.find('[') != std::string::npos;
        if (!pointer) continue;
        if (std::count(p.begin(), p.end(), '*') > 1 || p.find('[') != std::string::npos)
            return "a pointer-array parameter (" + p + ") needs VGRE_HOST_ACCESS()";
        static const std::regex kIdent(R"([A-Za-z_]\w*)");
        std::string last;
        for (auto it = std::sregex_iterator(p.begin(), p.end(), kIdent);
             it != std::sregex_iterator(); ++it)
            last = it->str();
        std::string pointee = p.substr(0, p.rfind('*'));
        pointee = std::regex_replace(pointee, std::regex(R"(\b(const|volatile|struct|signed|unsigned)\b)"), " ");
        {
            std::istringstream words(pointee);
            std::string w, joined;
            while (words >> w) joined += (joined.empty() ? "" : " ") + w;
            pointee = joined.empty() ? "int" : joined;
        }
        if (!std::regex_match(pointee, kValuePointee))
            return "pointer parameter '" + last + "' points to " + pointee + ", not plain values";
        if (std::find(named.begin(), named.end(), last) == named.end())
            return "pointer parameter '" + last + "' is not named in VGRE_HOST_ARGS";
    }
    return "";
}

static bool startsWithAny(const std::string& line) {
    if (line.empty() || line[0] == ' ' || line[0] == '\t' || line[0] == '#' || line[0] == '/') return false;
    if (line.rfind("static", 0) == 0 || line.rfind("inline", 0) == 0) return false;
    return line.find("cu") != std::string::npos || line.find("nccl") != std::string::npos ||
           line.find("vgre_") != std::string::npos;
}

int main(int argc, char** argv) {
    const bool list = argc > 1 && std::string(argv[1]) == "--list";   // print every definition found
    namespace fs = std::filesystem;
    std::vector<std::string> rels;
    for (const char* d : kDirs) {
        std::error_code ec;
        for (const auto& e : fs::directory_iterator(fs::path(VGRE_SOURCE_DIR) / d, ec))
            if (e.path().extension() == ".cpp") rels.push_back(std::string(d) + "/" + e.path().filename().string());
        if (ec) { std::printf("FAIL: cannot list %s\n", d); return 1; }
    }
    for (const char* f : kExtra) rels.push_back(f);
    std::sort(rels.begin(), rels.end());
    int defs = 0, exempt = 0, missing = 0, files = 0, precise = 0;
    for (const std::string& relS : rels) {
        const char* rel = relS.c_str();
        const std::string path = std::string(VGRE_SOURCE_DIR) + "/" + rel;
        std::ifstream in(path, std::ios::binary);
        if (!in) { std::printf("FAIL: cannot read %s\n", path.c_str()); return 1; }
        std::stringstream ss;
        ss << in.rdbuf();
        const std::string src = ss.str();
        ++files;
        size_t lineStart = 0;
        while (lineStart < src.size()) {
            size_t lineEnd = src.find('\n', lineStart);
            if (lineEnd == std::string::npos) lineEnd = src.size();
            const std::string line = src.substr(lineStart, lineEnd - lineStart);
            std::smatch m;
            if (startsWithAny(line) && std::regex_search(line, m, kName)) {
                // the parameter list's closing parenthesis, then the body's '{' (a definition)
                size_t i = lineStart + (size_t)m.position(0) + (size_t)m.length(0) - 1;
                int depth = 0;
                for (; i < src.size(); ++i) {
                    if (src[i] == '(') ++depth;
                    else if (src[i] == ')' && --depth == 0) break;
                }
                size_t k = i + 1;
                while (k < src.size() && std::isspace((unsigned char)src[k])) ++k;
                if (src.compare(k, 8, "noexcept") == 0) {
                    k += 8;
                    while (k < src.size() && std::isspace((unsigned char)src[k])) ++k;
                }
                if (k < src.size() && src[k] == '{') {
                    ++defs;
                    const std::string name = m[1].str();
                    if (list) std::printf("%s %s\n", rel, name.c_str());
                    if (std::regex_match(name, kExempt)) {
                        ++exempt;
                    } else {
                        size_t j = k + 1;
                        for (;;) {   // skip whitespace and comments
                            while (j < src.size() && std::isspace((unsigned char)src[j])) ++j;
                            if (src.compare(j, 2, "//") == 0) { j = src.find('\n', j); continue; }
                            if (src.compare(j, 2, "/*") == 0) { j = src.find("*/", j) + 2; continue; }
                            break;
                        }
                        const size_t open = lineStart + (size_t)m.position(0) + (size_t)m.length(0);
                        if (src.compare(j, 15, "VGRE_HOST_ARGS(") == 0) {
                            ++precise;
                            const std::string why = checkHostArgs(relS, src, j, src.substr(open, i - open));
                            if (!why.empty()) {
                                std::printf("FAIL: %s: %s: %s\n", rel, name.c_str(), why.c_str());
                                ++missing;
                            }
                        } else if (src.compare(j, 19, "VGRE_HOST_ACCESS();") != 0) {
                            std::printf("FAIL: %s: %s does not start with VGRE_HOST_ACCESS()\n", rel, name.c_str());
                            ++missing;
                        }
                    }
                }
            }
            lineStart = lineEnd + 1;
        }
    }
    std::printf("%d files, %d API definitions, %d exempt, %d with VGRE_HOST_ARGS, %d missing the hook\n", files, defs,
                exempt, precise, missing);
    if (defs < 1000) { std::printf("FAIL: expected over 1000 API definitions (did the scan break?)\n"); return 1; }
    if (missing) return 1;
    std::printf("PASS: every API entry point that may touch device memory starts with VGRE_HOST_ACCESS()\n");
    return 0;
}
