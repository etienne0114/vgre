// Every CUDA-runtime / driver / library / C API entry point that may touch device memory
// on the host must start with VGRE_HOST_ACCESS(), so data the GPU tier keeps resident
// (vgre/core/device_residency.h) is brought back — and re-uploaded later — around it, or
// with VGRE_HOST_ARGS(...) naming every one of its pointer parameters (then only their
// allocations are synced): allowed only when it has no array-of-pointers parameter.
// This test reads the sources and fails on any exported function definition without it,
// so a new entry point cannot silently read stale device memory on a discrete GPU.
//
// A library function that works on device memory takes its place on its stream before that
// (vgre/api/library_call.h): its first statement is VGRE_LIBRARY_CALL or a library's macro for
// it, naming the function and every parameter in order, or VGRE_LIBRARY_TURN / _PLACE for a call
// that cannot become a node of a graph this way. Without it the call would overtake the work
// queued on the stream. kNoTurn lists the functions that only touch the program's memory.
//
// Exempt: entry points that never touch device contents (queries, streams, events,
// allocation, module loading) and those that handle it precisely themselves (the
// 1-D memcpy / memset family, which reaches MemoryManager's hooked copies, kernel
// launches, which go through the engine, and graph launches, whose nodes sync what each
// touches when it runs on the stream; the 2-D, 3-D and array copies, all of which are a
// core::PitchedCopy that syncs its two sides when it runs; arrays, texture and surface
// objects and references, which hold no device data of the caller's, and imported memory). The list below is the whole policy.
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
    R"(^(?:extern "C"\s+)?(?:[A-Za-z_][\w:<>,\*\s]*?[\s\*&])?((?:cuda|cu[A-Z]|cublas|cudnn|cufft|curand|cusolver|cusparse|nccl|vgre_)\w*)\s*\()");
static const std::regex kExempt(
    R"(^(?:)"
    R"(cuda(?:Malloc|Free|LaunchKernel|LaunchCooperativeKernel|DeviceSynchronize|ThreadSynchronize|StreamSynchronize|Stream|Event|Get|Peek|SetDevice|DeviceGet|DeviceSet|DriverGetVersion|RuntimeGetVersion|FuncGet|FuncSet|Occupancy|PointerGetAttributes|MemGetInfo|ChooseDevice|Profiler|ConfigureCall|SetupArgument|PushCallConfiguration|PopCallConfiguration|Register|Unregister|InitDevice|SetValidDevices|SetDeviceFlags)\w*)"
    R"(|cuda(?:Memcpy|MemcpyAsync|Memset|MemsetAsync|GraphLaunch))"
    R"(|cudaMemcpy(?:2D|3D|3DPeer|ToArray|FromArray|ArrayToArray|2DToArray|2DFromArray|2DArrayToArray)(?:Async)?)"
    R"(|cuMemcpy(?:2D|2DUnaligned|3D|3DPeer|HtoA|AtoH|DtoA|AtoD|AtoA)(?:Async)?(?:_v2)?)"
    R"(|cuda(?:Array(?:Destroy|Get\w+)|MipmappedArrayGet\w+|CreateChannelDesc))"
    R"(|cu(?:Array|Array3D|MipmappedArray|TexRef|SurfRef|TexObject|SurfObject)[A-Z]\w*)"
    R"(|cu(?:ImportExternalMemory|DestroyExternalMemory|ExternalMemoryGet\w+))"
    R"(|cuda(?:ImportExternalMemory|DestroyExternalMemory|ExternalMemoryGet\w+|ExternalSemaphoreGet\w+))"
    R"(|cuda(?:Create|Destroy)(?:Texture|Surface)Object|cuda(?:Bind|Unbind)(?:Texture|Surface)\w*|cudaThread(?:SetLimit|GetLimit|Exit|ExchangeStreamCaptureMode))"
    R"(|cudaMemset(?:2D|3D)(?:Async)?|cuMemsetD(?:2D)?(?:8|16|32)(?:Async)?(?:_v2)?)"
    R"(|cu(?:da)?Mem(?:Pool\w+|(?:Get|Set)MemPool|GetDefaultMemPool)|cuMemGetAddressRange(?:_v2)?)"
    R"(|cudaHost(?:Register|Unregister|GetFlags|GetDevicePointer))"
    R"(|cuMemHost(?:Register|Unregister|GetFlags|GetDevicePointer)(?:_v2)?)"
    R"(|cuGraphLaunch|vgre_graphLaunch)"
    R"(|cudnn(?:Get(?:|MaxDevice|Cudart)Version|(?:Graph|Ops|Cnn|Adv)VersionCheck|GetErrorString))"
    R"(|cu(?:Init|DriverGetVersion|Device|Ctx|Stream|Event|GetError|Module|Func|Launch|MemAlloc|MemFree|MemGetInfo|Occupancy|PointerGetAttribute|GetProcAddress|GetExportTable|Library|Kernel|ThreadExchange)\w*)"
    R"(|cu(?:MemcpyHtoD|MemcpyDtoH|MemcpyDtoD|MemcpyHtoDAsync|MemcpyDtoHAsync|MemcpyDtoDAsync)(?:_v2)?)"
    R"(|vgre_(?:lookup_\w+|register_module_data|unregister_module_data|cuModuleLoadBitcode|jit_report_\w+|set_config|get_config|init|get_device_count|set_device|get_device|get_device_properties|synchronize|drain|malloc\w*|free\w*|memcpy|memset|device_\w+|register_kernel|module_\w+|launch_kernel\w*|stream_\w+|get_\w+|tensor_core_caps|set_\w+|export_\w+|reset_cache_stats|credits_\w+|cluster_world_size|cluster_get_security_info|cluster_set_security|pool_\w+))"
    R"()$)");

// The parameters of a parameter list (comments dropped), split at top-level commas.
static std::vector<std::string> splitParams(std::string p) {
    p = std::regex_replace(p, std::regex(R"(/\*[\s\S]*?\*/|//[^\n]*)"), " ");
    std::vector<std::string> out;
    std::string cur;
    int depth = 0;
    char last = 0;
    for (char c : p) {
        if (c == '(' || c == '<' || c == '[') ++depth;
        if (c == ')' || (c == '>' && last != '-' && last != ' ') || c == ']') --depth;
        last = c;
        if (c == ',' && depth == 0) { out.push_back(cur); cur.clear(); } else cur += c;
    }
    out.push_back(cur);
    return out;
}

// Where VGRE_HOST_ARGS is allowed. A call's operands must all be its pointer arguments:
//  - files whose calls reach device memory through handles (cuDNN's backend and graph
//    APIs) keep VGRE_HOST_ACCESS();
//  - so do calls taking a handle that holds device pointers (cuSPARSE's generic-API
//    descriptors — not its SpGEMM / SpSV / SpSM algorithm descriptors, whose state VGRE
//    keeps in host vectors (cusparse_generic.cpp), cuDNN dropout / RNN / attention / backend / fused-op descriptors, cublasLt
//    descriptors, NCCL communicators, cufftXt descriptors — unless an operand macro below
//    names them);
//  - and every pointer parameter must point to plain values (numbers, complex, half; void
//    for data) — a pointer to a struct or a handle may lead to more device memory.
static const std::regex kArgsExcludedFile(
    R"(.*/(cudnn_backend_api|cudnn_graph)\.cpp$)");
static const std::regex kHoldsPointers(
    R"(\b(cusparse(?!MatDescr_t|SpGEMMDescr_t|SpSVDescr_t|SpSMDescr_t)\w*Descr_t|cudnn(Dropout|RNN|RNNData|Attn|SeqData)Descriptor_t|cudnnBackendDescriptor_t|cudnnFusedOps(ConstParamPack|VariantParamPack|Plan)_t|cudaLibXtDesc\w*|cublasLt(MatmulDesc|EmulationDesc)_t|ncclComm_t)\b)");
static const std::regex kValuePointee(
    R"(^(void|bool|char|short|int|long|long long|long int|long long int|size_t|ptrdiff_t|u?int(8|16|32|64)_t|float|double|__half|half|__nv_bfloat16|cuComplex|cuDoubleComplex|cuFloatComplex|cufftComplex|cufftDoubleComplex|cufftReal|cufftDoubleReal|cublasOperation_t|cusolver_int_t|FILE|cudnn(Status|MathType|SeqDataAxis)_t|cublasLt(MatmulAlgo|MatmulHeuristicResult)_t)$)");

// A library's operand macro: its calls list their pointer arguments and their data
// descriptors wrapped (the wrapper syncs the device memory the descriptor refers to).
//   cuSPARSE's generic API: matrix / vector descriptors as vgre_sp::in(d) / vgre_sp::out(d)
//   cublasLt: the matmul descriptor (bias, scale, amax, epilogue-aux, output-scale pointers) as
//   vgre_lt::desc(d), the emulation descriptor (its mantissa-bit-count output) as vgre_lt::emu(e),
//   each matrix with its layout as vgre_lt::mat(layout, p) (a pointer-array batch: the array and
//   every matrix it lists), a create call's out-parameter as vgre_lt::created(p); handles, layouts,
//   preferences and transform descriptors hold no pointers and are not named
//   NCCL: the communicator as vgre_nccl::comm(c), which syncs nothing — during a call it
//   holds the other ranks' buffers, which their own calls synced before publishing them,
//   and a rank writes only its own buffers (nccl_internal.h)
//   cufftXt: each cudaLibXtDesc* as vgre_xt::desc(d), syncing the allocations it holds
//   cuDNN's backend API and graph: descriptors, the handle and a CUDA graph as vgre_dnn::backend(d)
//   and attribute arrays as vgre_dnn::hostData(p) (host data: nothing synced), the variant pack of an
//   execution as vgre_dnn::pack(vp) (every data pointer it holds; a plan in a CUDA graph syncs the
//   pointers its node bound when the node runs); the only operand macro allowed in those files
//   cuDNN dropout, RNN, multi-head attention and fused operations: the descriptors as
//   vgre_dnn::dropout(d), rnn(d) and attn(d), which sync the generator states dropout keeps, and
//   vgre_dnn::fused(pack), which syncs every pointer in a variant pack; tensor, filter, RNN-data and
//   sequence descriptors (or host arrays of them) and fused plans hold only shapes and are not named
struct OperandMacro {
    const char* macro;
    std::regex file, descr;
    std::vector<std::string> wrappers;
    // descriptors of the library that hold no device memory (and host arrays of them): not named
    std::regex hostOnly = std::regex("$^");
    // a descriptor named by pointer (cudaLibXtDesc*, a struct) rather than as a handle
    long descrStars = 0;
    // allowed in a file whose calls reach device memory through handles (kArgsExcludedFile)
    bool inHandleFiles = false;
    // the wrapper that may name a pointer to a descriptor (one more star): an out-parameter
    // receiving a descriptor that is a host id, so a create call need not sync everything
    const char* outWrapper = nullptr;
};
static const std::vector<OperandMacro>& operandMacros() {
    static const std::vector<OperandMacro> m = {
        {"VGRE_SPARSE_OPERANDS(", std::regex(R"(^src/api/cusparse/[^/]*\.cpp$)"),
         std::regex(R"(\bcusparse(Const)?(SpMat|DnVec|DnMat|SpVec)Descr_t\b)"), {"vgre_sp::in(", "vgre_sp::out("}},
        {"VGRE_LT_OPERANDS(", std::regex(R"(^src/api/cublaslt/[^/]*\.cpp$)"),
         std::regex(R"(\bcublasLt(MatmulDesc|EmulationDesc)_t\b)"), {"vgre_lt::desc(", "vgre_lt::emu(", "vgre_lt::mat("},
         std::regex(R"(\bcublasLt(Handle|MatrixLayout|MatmulPreference|MatrixTransformDesc)_t\b)"), 0, false,
         "vgre_lt::created("},
        {"VGRE_NCCL_OPERANDS(", std::regex(R"(^src/api/nccl/[^/]*\.cpp$)"),
         std::regex(R"(\bncclComm_t\b)"), {"vgre_nccl::comm("}},
        {"VGRE_DNN_OPERANDS(", std::regex(R"(^src/api/cudnn/[^/]*\.cpp$)"),
         std::regex(R"(\bcudnn(Dropout|RNN|Attn)Descriptor_t\b|\bcudnnFusedOpsVariantParamPack_t\b)"),
         {"vgre_dnn::dropout(", "vgre_dnn::rnn(", "vgre_dnn::attn(", "vgre_dnn::fused("},
         std::regex(R"(\bcudnn((Tensor|Filter|RNNData|SeqData)Descriptor|FusedOpsPlan)_t\b)")},
        {"VGRE_XT_OPERANDS(", std::regex(R"(^src/api/cufft/[^/]*\.cpp$)"), std::regex(R"(\bcudaLibXtDesc\b)"),
         {"vgre_xt::desc(", "vgre_xt::copyDst(", "vgre_xt::copySrc("}, std::regex("$^"), 1},
        // cuDNN's backend API and graph: descriptors, the handle and a CUDA graph as vgre_dnn::backend,
        // host data (attribute arrays, counts, created descriptors) as vgre_dnn::hostData, and the
        // variant pack an execution reads and writes as vgre_dnn::pack
        {"VGRE_DNN_BACKEND_OPERANDS(", std::regex(R"(^src/api/cudnn/cudnn_(backend_api|graph)\.cpp$)"),
         std::regex(R"(\bcudnnBackendDescriptor_t\b)"), {"vgre_dnn::backend(", "vgre_dnn::hostData(", "vgre_dnn::pack("},
         std::regex("$^"), 0, true, "vgre_dnn::hostData("},
    };
    return m;
}

// A parameter's name, or "" when it has none (a commented-out name: the body cannot use
// it, so the call cannot reach memory through it).
static std::string paramName(const std::string& p) {
    static const std::regex kIdent(R"([A-Za-z_]\w*)");
    static const std::regex kTypeWord(
        R"(const|volatile|struct|signed|unsigned|void|bool|char|short|int|long|float|double|size_t)");
    const size_t star = p.find_last_of("*&");
    const std::string tail = star == std::string::npos ? p : p.substr(star + 1);
    std::vector<std::string> ids;
    for (auto it = std::sregex_iterator(tail.begin(), tail.end(), kIdent); it != std::sregex_iterator(); ++it)
        if (!std::regex_match(it->str(), kTypeWord)) ids.push_back(it->str());
    if (star != std::string::npos) return ids.empty() ? "" : ids.back();
    return ids.size() >= 2 ? ids.back() : "";   // a non-pointer: a type, then its name
}

// VGRE_HOST_ARGS(...) or an operand macro (`om`) at src[j]: "" when it names every named
// pointer parameter of `params` (each pointing to plain values), every named data
// descriptor of the macro's library wrapped, and no named parameter is any other handle
// holding device pointers; else the reason.
static std::string checkHostArgs(const std::string& rel, const std::string& src, size_t j,
                                 const std::string& params, const OperandMacro* om) {
    if (std::regex_match(rel, kArgsExcludedFile) && !(om && om->inHandleFiles))
        return "this file's calls reach device memory through handles";
    if (om && !std::regex_match(rel, om->file)) return std::string(om->macro) + ") outside its library";
    const char* macro = om ? om->macro : "VGRE_HOST_ARGS(";
    const size_t open = j + std::strlen(macro);
    int depth = 1;
    size_t close = open;
    for (; close < src.size() && depth; ++close) {
        if (src[close] == '(') ++depth;
        if (src[close] == ')') --depth;
    }
    if (depth) return std::string("an unterminated ") + macro;
    std::vector<std::string> named;
    for (std::string a : splitParams(src.substr(open, close - 1 - open))) {
        a.erase(std::remove_if(a.begin(), a.end(), [](unsigned char c) { return std::isspace(c); }), a.end());
        named.push_back(a);
    }
    auto has = [&](const std::string& n) { return std::find(named.begin(), named.end(), n) != named.end(); };
    for (const std::string& raw : splitParams(params)) {
        std::string p = raw;
        if (p.find_first_not_of(" \t\r\n") == std::string::npos || std::regex_match(p, std::regex(R"(\s*void\s*)")))
            continue;
        const std::string name = paramName(p);
        if (name.empty()) continue;   // unnamed: unused
        if (om && std::regex_search(p, om->descr)) {
            if (std::count(p.begin(), p.end(), '*') > om->descrStars) {
                // a create call's out-parameter: host memory receiving a host id
                if (om->outWrapper && std::count(p.begin(), p.end(), '*') == om->descrStars + 1 &&
                    has(std::string(om->outWrapper) + name + ")"))
                    continue;
                return "a pointer to a descriptor (" + p + ") needs VGRE_HOST_ACCESS()";
            }
            bool wrapped = false;
            for (const std::string& w : om->wrappers) wrapped |= has(w + name + ")");
            if (!wrapped) return "descriptor '" + name + "' is not wrapped in " + std::string(om->macro) + ")";
            continue;
        }
        if (om && std::regex_search(p, om->hostOnly)) {
            const long stars = std::count(p.begin(), p.end(), '*');
            if (stars <= 1) continue;
            // a create call's out-parameter receiving a host-only handle
            if (stars == 2 && om->outWrapper && has(std::string(om->outWrapper) + name + ")")) continue;
        }
        if (std::regex_search(p, kHoldsPointers)) return "a handle holding device pointers (" + p + ")";
        const bool pointer = p.find('*') != std::string::npos || p.find('[') != std::string::npos;
        if (!pointer) continue;
        if (om) {   // wrapped by itself: the wrapper's type says what it points to
            bool wrapped = false;
            for (const std::string& w : om->wrappers) wrapped |= has(w + name + ")");
            if (wrapped) continue;
        }
        // An array of pointers (T** / T* const* / T* const name[]): named with its length as
        // VGRE_PTR_ARRAY(name, count); its entries must point to plain values.
        const long stars = std::count(p.begin(), p.end(), '*') + (p.find('[') != std::string::npos ? 1 : 0);
        if (stars > 2) return "a pointer to a pointer array (" + p + ") needs VGRE_HOST_ACCESS()";
        const bool array = stars == 2;
        if (array && om) return "pointer array '" + name + "' in " + std::string(om->macro) + ") (use VGRE_HOST_ARGS)";
        // The pointee: the type before the first '*', or before the name of `T name[]`.
        std::string pointee = p.find('*') != std::string::npos
                                  ? p.substr(0, p.find('*'))
                                  : p.substr(0, p.rfind(name, p.find('[')));
        pointee = std::regex_replace(pointee, std::regex(R"(\b(const|volatile|struct|signed|unsigned)\b)"), " ");
        {
            std::istringstream words(pointee);
            std::string w, joined;
            while (words >> w) joined += (joined.empty() ? "" : " ") + w;
            pointee = joined.empty() ? "int" : joined;
        }
        if (!std::regex_match(pointee, kValuePointee))
            return "pointer parameter '" + name + "' points to " + pointee + ", not plain values";
        if (array) {
            bool listed = false;
            for (const std::string& n : named) listed |= n.rfind("VGRE_PTR_ARRAY(" + name + ",", 0) == 0;
            if (!listed) return "pointer array '" + name + "' is not named as VGRE_PTR_ARRAY(" + name + ", count)";
            continue;
        }
        // or as the last argument of one of the macro's wrappers (vgre_xt::copyDst(type, p):
        // the wrapper decides what the pointer is)
        bool inWrapper = false;
        if (om)
            for (const std::string& n : named)
                for (const std::string& w : om->wrappers) {
                    const std::string tail = "," + name + ")";
                    inWrapper |= n.rfind(w, 0) == 0 && n.size() > w.size() + tail.size() &&
                                 n.compare(n.size() - tail.size(), tail.size(), tail) == 0 &&
                                 n.find('(', w.size()) == std::string::npos;
                }
        if (!has(name) && !inWrapper)
            return "pointer parameter '" + name + "' is not named in " + std::string(macro) + ")";
    }
    return "";
}

// The libraries, and their functions that have no place on a stream: handles, descriptors, sizes,
// settings, queries, and cuSOLVER's *Host functions, which work in the program's memory.
static const std::regex kLibraryDir(R"(^src/api/(cublas|cublaslt|cudnn|cufft|curand|cusolver|cusparse|nccl)/.*)");
static const std::regex kNoTurn(
    R"([bB]uffer[sS]ize|Create|create|Destroy|destroy|[wW]ork[sS]paceSize|Shutdown|Version|Enable|Disable|WorkSpaceSize|Estimate|estimateMemory)"
    R"(|Get(?!Vector|Matrix(Async)?(_64)?$|rfBatched|riBatched|rsBatched)|Set(?!Vector|Matrix(Async)?(_64)?$|Tensor$|DropoutDescriptor|upHost|upDevice)|Init|MakePlan|Plan(1d|2d|3d|Many)$|SizeInBytes|Alloc|Free|XtMalloc|QueryPlan)"
    R"(|Logger|InfosRequest|BufferInfo|getNumProducts|SizeOf|csr\w*Setup|Derive|BuildRNN|BackendFinalize|CudaGraph|AlgoCheck|ClearCallback)"
    R"(|Host$|Comm[A-Z]\w*|Group(Start|End|SimulateEnd)$|RedOp|DevicesSelect|DeviceSelect|Heuristics?$|ErrorString|^p?ncclMem|^pnccl|ResetPlanProperty|MatmulAlgo|Xerbla|QueryRuntimeError|MakeFusedOpsPlan|SpMMOp$)");

// The library-call macro at src[j], if there is one: `end` is the position after its statement,
// and `why` says what is wrong with it.
static bool libraryTurn(const std::string& src, size_t j, const std::string& name, const std::string& params,
                        size_t& end, std::string& why) {
    static const std::regex kMacro(R"(^VGRE_(\w+)_(CALL|TURN|PLACE)\()");
    std::smatch m;
    const std::string head = src.substr(j, 64);
    if (!std::regex_search(head, m, kMacro)) return false;
    size_t close = j + (size_t)m.length(0);
    const size_t open = close;
    for (int depth = 1; close < src.size() && depth; ++close) {
        if (src[close] == '(') ++depth;
        if (src[close] == ')') --depth;
    }
    end = src.find(';', close) + 1;
    why.clear();
    if (m[2].str() != "CALL") return true;
    std::vector<std::string> args = splitParams(src.substr(open, close - 1 - open));
    for (std::string& a : args)
        a.erase(std::remove_if(a.begin(), a.end(), [](unsigned char c) { return std::isspace(c); }), a.end());
    const size_t first = m[1].str() == "LIBRARY" ? 2 : 0;   // VGRE_LIBRARY_CALL(stream, refused, ...)
    const std::vector<std::string> want = splitParams(params);
    if (args.size() != first + 1 + want.size() || args[first] != name) {
        why = "the library call does not name the function and all its parameters";
        return true;
    }
    for (size_t i = 0; i < want.size(); ++i) {
        std::string p = std::regex_replace(want[i], std::regex(R"(\[[^\]]*\]\s*$)"), "");
        std::smatch id;
        if (!std::regex_search(p, id, std::regex(R"(([A-Za-z_]\w*)\s*$)"))) continue;
        // the parameter itself, or one of the wrappers around it (vgre::api::number(p))
        const std::string& a = args[first + 1 + i];
        const size_t paren = a.find('(');
        const std::string inner = paren == std::string::npos ? a : a.substr(paren + 1, a.find_first_of(",)", paren) - paren - 1);
        if (inner != id[1].str()) why = "argument " + std::to_string(i + 1) + " of the library call is not '" + id[1].str() + "'";
    }
    return true;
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
    int defs = 0, exempt = 0, missing = 0, files = 0, precise = 0, turns = 0;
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
                        size_t end = 0;
                        std::string wrong;
                        if (libraryTurn(src, j, name, src.substr(open, i - open), end, wrong)) {
                            ++turns;
                            for (j = end; j < src.size();) {
                                if (std::isspace((unsigned char)src[j])) ++j;
                                else if (src.compare(j, 2, "//") == 0) j = src.find('\n', j);
                                else break;
                            }
                        } else if (relS == "src/api/cublas/cublas_api.cpp" &&
                                   src.substr(open, i - open).find("cublasHandle_t") == std::string::npos &&
                                   src.substr(k, src.find("\n}", k) - k).find(name + "_v2(h") != std::string::npos) {
                            // cuBLAS's first interface: the _v2 function takes the turn, then syncs the operands
                            ++turns;
                            if (src.compare(j, 11, "VGRE_HOST_A") != 0) goto next;
                            wrong = "syncs its operands before cublas*_v2 has waited for the stream";
                        } else if (std::regex_match(relS, kLibraryDir) && !std::regex_search(name, kNoTurn)) {
                            wrong = "a library function on device memory without its place on the stream";
                        }
                        if (!wrong.empty()) {
                            std::printf("FAIL: %s: %s: %s\n", rel, name.c_str(), wrong.c_str());
                            ++missing;
                        }
                        const OperandMacro* om = nullptr;
                        for (const OperandMacro& c : operandMacros())
                            if (src.compare(j, std::strlen(c.macro), c.macro) == 0) om = &c;
                        if (om || src.compare(j, 15, "VGRE_HOST_ARGS(") == 0) {
                            ++precise;
                            const std::string why = checkHostArgs(relS, src, j, src.substr(open, i - open), om);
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
        next:
            lineStart = lineEnd + 1;
        }
    }
    std::printf("%d files, %d API definitions, %d exempt, %d syncing only their operands, %d in turn on their stream, %d wrong\n",
                files, defs, exempt, precise, turns, missing);
    if (defs < 1000) { std::printf("FAIL: expected over 1000 API definitions (did the scan break?)\n"); return 1; }
    if (turns < 1000) { std::printf("FAIL: expected over 1000 library calls in turn (did the scan break?)\n"); return 1; }
    if (missing) return 1;
    std::printf("PASS: every API entry point that may touch device memory starts with VGRE_HOST_ACCESS()\n");
    return 0;
}
