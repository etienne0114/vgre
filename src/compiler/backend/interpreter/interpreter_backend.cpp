#include "interpreter_backend.h"

#include "vgre/common/logger.h"
#include "vgre/debug/ptx_interpreter.h"
#include "vgre/xla/thread_pool.h"

#include <algorithm>
#include <atomic>
#include <exception>
#include <string>
#include <utility>

namespace vgre {
namespace compiler {
namespace backend {

namespace {

// The decoded kernel, which launches only read; each launch has interpreters of its own.
class InterpreterKernel : public PreparedKernel {
public:
    explicit InterpreterKernel(std::shared_ptr<const vgre::debug::PtxKernel> kernel) : kernel_(std::move(kernel)) {}

    const std::string& entry() const override { return kernel_->name; }
    const std::shared_ptr<const vgre::debug::PtxKernel>& kernel() const { return kernel_; }

private:
    std::shared_ptr<const vgre::debug::PtxKernel> kernel_;
};

}  // namespace

std::unique_ptr<PreparedKernel> InterpreterBackend::preparePtx(
    const std::string& ptx, const std::string& entry) {
    std::string why;
    auto kernel = vgre::debug::PtxInterpreter::prepare(ptx, entry, why);
    if (!kernel) {
        VGRE_LOG_ERROR("InterpreterBackend", "cannot run '" + entry + "': " + why);
        return nullptr;
    }
    return std::unique_ptr<PreparedKernel>(new InterpreterKernel(std::move(kernel)));
}

bool InterpreterBackend::launch(PreparedKernel& kernel, const LaunchConfig& cfg,
                                void* const* args, int numArgs) {
    auto* k = dynamic_cast<InterpreterKernel*>(&kernel);
    if (!k) {
        VGRE_LOG_ERROR("InterpreterBackend", "launch: foreign kernel handle");
        return false;
    }

    const vgre::debug::Dim3 grid{static_cast<int>(cfg.gridDim[0]),
                                 static_cast<int>(cfg.gridDim[1]),
                                 static_cast<int>(cfg.gridDim[2])};
    const vgre::debug::Dim3 block{static_cast<int>(cfg.blockDim[0]),
                                  static_cast<int>(cfg.blockDim[1]),
                                  static_cast<int>(cfg.blockDim[2])};
    const int gridTotal = grid.total();
    auto& pool = vgre::xla::ThreadPool::global();
    const int workers = static_cast<int>(pool.concurrency());

    // The grid in contiguous ranges of blocks, each run by an interpreter of its own on a
    // pool worker (blocks are independent, and atomics are the host's).
    const int chunks = std::max(1, std::min(workers, gridTotal));
    std::atomic<bool> ok{true};
    auto run = [&](int64_t c) {
        const int begin = static_cast<int>(c * gridTotal / chunks);
        const int end   = static_cast<int>((c + 1) * gridTotal / chunks);
        std::string why;
        if (!vgre::debug::PtxInterpreter::runKernelRange(k->kernel(), grid, block, args, numArgs, begin, end, cfg.sharedBytes, why) &&
            ok.exchange(false)) VGRE_LOG_ERROR("InterpreterBackend", "kernel '" + k->entry() + "': " + why);
    };
    if (chunks == 1) run(0);
    else pool.parallelFor(chunks, 1, run);
    return ok.load(std::memory_order_relaxed);
}

}  // namespace backend
}  // namespace compiler
}  // namespace vgre
