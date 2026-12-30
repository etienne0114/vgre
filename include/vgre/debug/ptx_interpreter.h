// PTX single-step interpreter — the execution core of VGRE's CUDA-GDB support
// (missingFeatures §6.1). Unlike the JIT (which compiles kernels to native code
// and therefore cannot stop between PTX instructions), this interpreter executes
// a kernel's PTX **one instruction at a time**, per thread, with:
//
//   • per-thread virtual register files (%r/%rd/%f/%fd/%p…) and a per-thread PC
//   • real global memory (kernel pointer args are host addresses), per-CTA
//     .shared memory, and kernel .param space
//   • bar.sync-aware cooperative scheduling of the CTA's threads
//   • instruction-granular breakpoints, single-step, and register/memory
//     inspection — the primitives a GDB stub needs
//
// It also runs every kernel that arrives as PTX (the output of nvcc and clang): the
// whole instruction set those emit for compute, calls included (direct, recursive and
// through pointers), module variables, textures and surfaces, warp operations, video
// instructions, rounding modes. An instruction it does not have is refused when the
// kernel is prepared, with its text; a fault at run time names the instruction, the
// block and the thread.
//
// Grid semantics: a PtxInterpreter runs the blocks it is given one after the other
// (runKernelRange lets several host threads share a launch); the threads within the
// running block are all live and individually addressable, as in cuda-gdb.
#ifndef VGRE_DEBUG_PTX_INTERPRETER_H
#define VGRE_DEBUG_PTX_INTERPRETER_H

#include <cstdint>
#include <cstdlib>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

namespace vgre {
namespace debug {

// One parsed PTX instruction (post-tokenization).
struct PtxInstr {
    std::string pred;               // predicate register ("" = none), e.g. "%p1"
    bool        predNeg = false;    // @!%p
    std::string op;                 // full dotted opcode, e.g. "mad.lo.s32"
    std::vector<std::string> args;  // raw operand strings
    int line = 0;                   // 1-based line in the original PTX (for listings)
    std::string text;               // original source text (trimmed)
};

struct PtxParam {
    std::string name;
    int sizeBytes = 0;              // 4 or 8
    int offset = 0;                 // byte offset in the param block
};

struct PtxProgram;                  // the decoded form (src/debug/ptx_program.h)

struct PtxKernel {
    std::string name;
    std::vector<PtxParam> params;
    // The kernel's instructions, then those of the functions it can call. PC = index into
    // this vector; the kernel starts at 0.
    std::vector<PtxInstr> code;
    std::map<std::string, int> labels;          // label -> PC
    int sharedBytes = 0;                        // static `.shared` memory of a block
    std::shared_ptr<const PtxProgram> program;
};

// What cudaFuncGetAttributes and cuFuncGetAttribute report of a kernel.
struct PtxKernelFacts {
    int smVersion = 0;              // the module's .target: 70 for sm_70
    int maxThreads = 0;             // .maxntid / .reqntid; 0: no limit of its own
    int registers = 0;              // 32-bit registers named by the kernel and what it calls
    size_t sharedBytes = 0, constBytes = 0, localBytes = 0;
};

// Why the machine stopped.
enum class StopReason { Running, Breakpoint, Step, Exited, Fault };

// A CUDA-style 3D extent (grid or block). Components default to 1 so a plain
// 1D launch is {n,1,1}.
struct Dim3 {
    int x = 1, y = 1, z = 1;
    int total() const { return x * y * z; }
};

struct Operand;
struct PtxOp;

class PtxInterpreter {
public:
    // Parses `ptx` and prepares kernel `entry` for execution. Throws
    // std::runtime_error on parse failure or if the kernel is absent.
    PtxInterpreter(const std::string& ptx, const std::string& entry);

    // Launch configuration + kernel arguments (CUDA-style: one pointer per
    // .param, dereferenced to the param's size). Resets all execution state.
    // The 1D overload is a convenience for {gridX,1,1} × {blockX,1,1}; the 3D
    // overload exposes the full grid/block extents (real %tid/%ctaid .y/.z).
    void launch(int gridX, int blockX, void* const* args, int numArgs);
    void launch(const Dim3& grid, const Dim3& block, void* const* args, int numArgs);

    // Bytes of dynamic (`extern __shared__`) shared memory the launch requests,
    // beyond the kernel's statically-declared `.shared`. Set before launch/run*.
    void setDynamicSharedBytes(size_t bytes) { dynSharedBytes_ = (int)bytes; }

    // ── Bulk (non-debug) execution, for other components ─────────────────────
    // Nothing here throws: on macOS an exception raised in this translation unit and
    // caught in a different library fails to unwind (even catch(...)) and aborts.
    //   prepare:        decodes `entry` of `ptx` once; null, with the reason, if it can't run
    //   runKernelRange: runs blocks [ctaBegin, ctaEnd) of a launch to completion. Blocks are
    //                   independent, so several ranges can run on different host threads.
    static std::shared_ptr<const PtxKernel> prepare(const std::string& ptx, const std::string& entry,
                                                    std::string& err) noexcept;
    //   describe:       the attributes of `entry`; false if it can't run
    static bool describe(const std::string& ptx, const std::string& entry, PtxKernelFacts& facts) noexcept;
    static bool runKernelRange(const std::shared_ptr<const PtxKernel>& kernel,
                               const Dim3& grid, const Dim3& block,
                               void* const* args, int numArgs,
                               int ctaBegin, int ctaEnd,
                               size_t dynSharedBytes, std::string& err) noexcept;

    // ── Execution (debugger surface) ─────────────────────────────────────────
    // Run until a breakpoint fires on any thread, the whole grid exits, or an instruction
    // faults (see error()).
    StopReason resume();
    // Single-step one instruction on `thread` (global thread id within the
    // current CTA). Other threads do not advance.
    StopReason stepThread(int thread);

    void setBreakpoint(int pc)   { breakpoints_.insert(pc); }
    void clearBreakpoint(int pc) { breakpoints_.erase(pc); }
    bool hasBreakpoint(int pc) const { return breakpoints_.count(pc) != 0; }

    // ── Inspection ───────────────────────────────────────────────────────────
    const PtxKernel& kernel() const { return *kernel_; }
    const std::string& error() const { return error_; }   // why it stopped with Fault
    int  numThreads() const { return blockTotal_; }  // threads per CTA (x*y*z)
    int  currentCta() const { return cta_; }         // linear CTA index
    bool exited() const { return exited_; }
    int  stoppedThread() const { return stoppedThread_; }  // thread that hit the bp/step
    int  pcOf(int thread) const;
    bool threadExited(int thread) const;

    // Ordered register names of `thread` (deterministic: declaration order).
    // (those of the kernel; readRegister looks in the function the thread is in).
    std::vector<std::string> registerNames() const;
    bool     readRegister(int thread, const std::string& name, uint64_t& out) const;
    bool     writeRegister(int thread, const std::string& name, uint64_t v);

    // Global memory = this process's memory; bounds are the debuggee's problem,
    // exactly like a real gdbserver. Returns false on a null/unmapped-page probe.
    static bool readGlobal(uint64_t addr, void* dst, size_t n);
    static bool writeGlobal(uint64_t addr, const void* src, size_t n);

private:
    explicit PtxInterpreter(std::shared_ptr<const PtxKernel> kernel);

    struct Frame {             // a caller, while a function it called runs
        int returnPc = 0, function = 0, site = 0;
        size_t regBase = 0, paramBase = 0, localBase = 0, localTop = 0;
    };
    struct FreeMemory { void operator()(uint8_t* p) const { std::free(p); } };
    struct Thread {
        int pc = 0;
        bool done = false;
        bool atBarrier = false;
        bool atBarrierRed = false; // parked at a bar.red (__syncthreads_count/and/or)
        bool atShfl = false;       // parked at a warp-shuffle rendezvous
        bool atVote = false;       // parked at a warp-vote (ballot/any/all) rendezvous
        bool atWarpSync = false;   // parked at a __syncwarp (bar.warp.sync) rendezvous
        bool carry = false;        // the condition code add.cc / sub.cc / mad.cc leave
        uint64_t shflVal = 0;      // the value this lane offers to the shuffle
        uint32_t warpMask = 0;     // the member mask of the warp op it is parked at
        int function = 0;
        size_t regBase = 0;        // of the running function's registers in `regs`
        size_t paramBase = 0, localBase = 0, localTop = 0;   // its `.param` and `.local` memory
        std::vector<uint64_t> regs;
        std::vector<Frame> callers;
        // `.param` memory of the call stack, then `.local` memory; its address never changes,
        // since pointers into it are handed out.
        std::unique_ptr<uint8_t, FreeMemory> memory;
    };

    // A thread that can still execute an instruction right now (not exited, not
    // parked at a barrier or a warp-shuffle / warp-vote rendezvous).
    static bool runnable(const Thread& t) {
        return !t.done && !t.atBarrier && !t.atBarrierRed && !t.atShfl && !t.atVote && !t.atWarpSync;
    }

    // Validate the config and load grid/block extents + the packed param block.
    // Shared by launch() (debugger entry) and runCtaRange() (parallel backend).
    bool setupLaunch(const Dim3& grid, const Dim3& block, void* const* args, int numArgs);
    bool runCtaRange(const Dim3& grid, const Dim3& block, void* const* args,
                     int numArgs, int ctaBegin, int ctaEnd);
    // Executes exactly one instruction on t (which then may be parked, done, or faulted_).
    void execOne(Thread& t, int tid);
    // Runs every thread as far as it goes and releases what is complete; false when nothing moved.
    enum class Round { Moved, Finished, Breakpoint, Fault };
    Round round(bool breakpoints);
    void fault(const Thread& t, const std::string& why);
    void releaseBarrierIfReady();
    // CTA-wide barrier-reduce (bar.red → __syncthreads_count/and/or): once every
    // thread of the block has arrived, reduce over their predicates (popc count /
    // logical AND / logical OR) and write each thread's result, then release all.
    void releaseBarrierRedIfReady();
    // Warp ops (shfl / vote / redux / match / bar.warp.sync) of `anyTid`'s warp: the
    // lanes parked with the same member mask complete together once every live lane of
    // that mask is parked with it — lanes of different branches synchronise separately,
    // as on a GPU — and each gets its op's result over that group; when every live lane
    // is parked and no group is complete, they all complete as one group.
    void releaseWarpIfReady(int anyTid);
    void releaseWarpGroup(int warpBase, int warpEnd, uint32_t group);
    void startCta(int cta);
    bool ctaFinished() const;

    uint64_t value(const Thread& t, int tid, const Operand& o) const;
    uint64_t special(const Thread& t, int tid, const Operand& o) const;
    // Host address of a memory operand (null after a fault).
    uint8_t* locate(Thread& t, int tid, const PtxOp& op, size_t bytes, bool write);
    void call(Thread& t, int tid, const PtxOp& op);
    void ret(Thread& t, int tid);
    void texture(Thread& t, int tid, const PtxOp& op);
    void inTreeTexture(Thread& t, int tid, const PtxOp& op);
    void inTreePrintf(Thread& t, int tid, const PtxOp& op);
    int slotOf(const Thread& t, const std::string& name) const;

    std::shared_ptr<const PtxKernel> kernel_;
    const PtxProgram* program_ = nullptr;
    std::string error_;
    bool faulted_ = false;

    // 3D launch geometry. gridDim_ = %nctaid.{x,y,z}, blockDim_ = %ntid.{x,y,z}.
    // cta_ is the linear CTA counter (0..gridTotal_); ctaIdx_ is its %ctaid.{x,y,z}.
    int gridDim_[3]  = {1, 1, 1};
    int blockDim_[3] = {1, 1, 1};
    int gridTotal_ = 0;   // gridDim_ x*y*z
    int blockTotal_ = 0;  // blockDim_ x*y*z
    int cta_ = 0;
    int ctaIdx_[3] = {0, 0, 0};
    std::vector<uint8_t> paramBlock_;
    std::vector<uint8_t> shared_;
    int dynSharedBytes_ = 0;   // extern __shared__ bytes requested by the launch
    std::vector<Thread> threads_;
    std::set<int> breakpoints_;
    bool exited_ = true;
    int stoppedThread_ = 0;
};

}  // namespace debug
}  // namespace vgre

#endif  // VGRE_DEBUG_PTX_INTERPRETER_H
