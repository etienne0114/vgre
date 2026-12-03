#include "vgre/compiler/backend/backend_registry.h"
#include <algorithm>  // std::sort/min_element/find_if/... (don't rely on transitive includes)

#include "interpreter/interpreter_backend.h"
#include "vgre/common/logger.h"

#include <cstdlib>
#include <string>

namespace vgre {
namespace compiler {
namespace backend {

std::unique_ptr<ExecutionBackend> makeBackend(const std::string& name) {
    if (name == "interpreter") {
        return std::unique_ptr<ExecutionBackend>(new InterpreterBackend());
    }
    // Only the PTX interpreter is an ExecutionBackend. The faster tiers (native
    // x86-64 JIT, SSA backend, compiled closures) compile CUDA-C directly and are
    // selected by RuntimeEngine::makeBackendKernel / tryRegisterBackendKernel.
    VGRE_LOG_WARN("BackendRegistry", "unknown execution backend '" + name + "'");
    return nullptr;
}

std::unique_ptr<ExecutionBackend> makeDefaultBackend() {
    const char* env = std::getenv("VGRE_EXEC_BACKEND");
    const std::string name = (env && env[0]) ? std::string(env) : std::string("interpreter");
    auto backend = makeBackend(name);
    if (!backend && name != "interpreter") {
        VGRE_LOG_WARN("BackendRegistry",
                      "unknown VGRE_EXEC_BACKEND='" + name +
                      "' — falling back to the interpreter tier");
        backend = makeBackend("interpreter");
    }
    return backend;
}

}  // namespace backend
}  // namespace compiler
}  // namespace vgre
