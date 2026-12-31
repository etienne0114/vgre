// CUDA Driver API — cuda driver stream event

#include "cuda_driver_internal.h"
#include "vgre/common/platform.h"
#include "vgre/core/device_residency.h"
#include "vgre/core/runtime_engine.h"
#include "vgre/core/scheduler.h"
#include "vgre/core/virtual_gpu_device.h"
#include <atomic>
#include <chrono>
#include <any>
#include <functional>
#include <memory>
#include <thread>
#include <type_traits>
#include <vector>
#include "vgre/common/cpu_barriers.h"

// ── cuStreamWaitValue / cuStreamWriteValue flag constants ─────────────────────
// (0: greater or equal)
static constexpr unsigned int CU_STREAM_WAIT_VALUE_EQ   = 0x1;
static constexpr unsigned int CU_STREAM_WAIT_VALUE_AND  = 0x2;
static constexpr unsigned int CU_STREAM_WAIT_VALUE_NOR  = 0x3;
static constexpr unsigned int CU_STREAM_WAIT_VALUE_FLUSH = 0x40000000u;

using cuuint32_t = unsigned int;
using cuuint64_t = unsigned long long;

extern "C" {

VGRE_PUBLIC_API
CUresult cuStreamCreate(CUstream *phStream, unsigned int flags) {
  auto err = vgre::api::CUDAInterceptor::instance().streamCreateWithFlags(phStream, flags);
  return toCU(err);
}

VGRE_PUBLIC_API
CUresult cuStreamDestroy(CUstream hStream) {
  auto err = vgre::api::CUDAInterceptor::instance().streamDestroy(hStream);
  return toCU(err);
}

VGRE_PUBLIC_API
CUresult cuStreamSynchronize(CUstream hStream) {
  auto err = vgre::api::CUDAInterceptor::instance().streamSynchronize(hStream);
  return toCU(err);
}

CUresult cuStreamWaitEvent(CUstream hStream, CUevent hEvent, unsigned int flags) {
  auto err = vgre::api::CUDAInterceptor::instance().streamWaitEvent(hStream, hEvent, flags);
  return toCU(err);
}

CUresult cuStreamQuery(CUstream hStream) {
  auto err = vgre::api::CUDAInterceptor::instance().streamQuery(hStream);
  return toCU(err);
}

CUresult cuStreamAddCallback(CUstream hStream,
                               void (*callback)(CUstream, CUresult, void *),
                               void *userData, unsigned int flags) {
  (void)flags;
  auto err = vgre::api::CUDAInterceptor::instance().streamAddCallback(
      hStream,
      reinterpret_cast<void (*)(vgre::api::cudaStream_t, vgre::api::cudaError_t, void*)>(callback),
      userData, flags);
  return toCU(err);
}

CUresult cuStreamGetFlags(CUstream hStream, unsigned int *flags) {
  if (!flags) return CUDA_ERROR_INVALID_VALUE;
  *flags = vgre::api::CUDAInterceptor::instance().getStreamFlags(hStream);
  return CUDA_SUCCESS;
}

CUresult cuStreamGetPriority(CUstream hStream, int *priority) {
  if (!priority) return CUDA_ERROR_INVALID_VALUE;
  *priority = vgre::api::CUDAInterceptor::instance().getStreamPriority(hStream);
  return CUDA_SUCCESS;
}

CUresult cuStreamGetId(CUstream hStream, unsigned long long *streamId) {
  if (!streamId) return CUDA_ERROR_INVALID_VALUE;
  // VGRE driver streams use the handle itself as the canonical ID
  *streamId = static_cast<unsigned long long>(hStream);
  return CUDA_SUCCESS;
}

CUresult cuStreamGetCtx(CUstream hStream, CUcontext *pctx) {
  auto &api = vgre::api::CUDAInterceptor::instance();
  if (!pctx) return CUDA_ERROR_INVALID_VALUE;
  if (auto err = api.useDevice()) return toCU(err);
  const auto stream = vgre::core::resolveStream(hStream);
  if (stream && !vgre::core::RuntimeEngine::instance().getDevice().hasStream(stream)) return CUDA_ERROR_INVALID_HANDLE;
  *pctx = api.currentContext();
  return CUDA_SUCCESS;
}

CUresult cuStreamGetDevice(CUstream hStream, CUdevice *device) {
  CUcontext ctx = nullptr;
  if (!device) return CUDA_ERROR_INVALID_VALUE;
  if (auto err = cuStreamGetCtx(hStream, &ctx)) return err;
  *device = ctx->device;
  return CUDA_SUCCESS;
}

CUresult cuStreamCreateWithPriority(CUstream *phStream, unsigned int flags, int priority) {
  return toCU(vgre::api::CUDAInterceptor::instance().streamCreateWithPriority(phStream, flags, priority));
}

CUresult cuLaunchHostFunc(CUstream hStream, void (*fn)(void *), void *userData) {
  return toCU(vgre::api::CUDAInterceptor::instance().launchHostFunc(hStream, fn, userData));
}

CUresult cuStreamDestroy_v2(CUstream hStream) { return cuStreamDestroy(hStream); }

CUresult cuStreamGetAttribute(CUstream hStream, int attr, void *value_out) {
  if (!value_out) return CUDA_ERROR_INVALID_VALUE;
  return toCU(vgre::api::CUDAInterceptor::instance().streamAttribute(hStream, attr, nullptr, value_out));
}

CUresult cuStreamSetAttribute(CUstream hStream, int attr, const void *value) {
  if (!value) return CUDA_ERROR_INVALID_VALUE;
  return toCU(vgre::api::CUDAInterceptor::instance().streamAttribute(hStream, attr, value, nullptr));
}

CUresult cuStreamCopyAttributes(CUstream dst, CUstream src) {
  return toCU(vgre::api::CUDAInterceptor::instance().streamCopyAttributes(dst, src));
}

VGRE_PUBLIC_API
CUresult cuEventCreate(CUevent *phEvent, unsigned int flags) {
  (void)flags;
  auto err = vgre::api::CUDAInterceptor::instance().eventCreate(phEvent);
  return toCU(err);
}

VGRE_PUBLIC_API
CUresult cuEventRecord(CUevent hEvent, CUstream hStream) {
  auto err = vgre::api::CUDAInterceptor::instance().eventRecord(hEvent, hStream);
  return toCU(err);
}

CUresult cuEventQuery(CUevent hEvent) {
  auto err = vgre::api::CUDAInterceptor::instance().eventQuery(hEvent);
  return toCU(err);
}

VGRE_PUBLIC_API
CUresult cuEventSynchronize(CUevent hEvent) {
  auto err = vgre::api::CUDAInterceptor::instance().eventSynchronize(hEvent);
  return toCU(err);
}

VGRE_PUBLIC_API
CUresult cuEventElapsedTime(float *ms, CUevent hStart, CUevent hEnd) {
  auto err = vgre::api::CUDAInterceptor::instance().eventElapsedTime(ms, hStart, hEnd);
  return toCU(err);
}

VGRE_PUBLIC_API
CUresult cuEventDestroy(CUevent hEvent) {
  auto err = vgre::api::CUDAInterceptor::instance().eventDestroy(hEvent);
  return toCU(err);
}
CUresult cuEventDestroy_v2(CUevent hEvent) { return cuEventDestroy(hEvent); }
CUresult cuEventElapsedTime_v2(float *ms, CUevent hStart, CUevent hEnd) { return cuEventElapsedTime(ms, hStart, hEnd); }

CUresult cuEventRecordWithFlags(CUevent hEvent, CUstream hStream, unsigned int flags) {
  return toCU(vgre::api::CUDAInterceptor::instance().eventRecord(hEvent, hStream, flags));
}

} // extern "C"

// ── Memory operations of a stream ─────────────────────────────────────────────
// A wait holds up the stream it is queued on, not the caller, for as long as the value takes to
// arrive; a write is visible once the stream's earlier work is done.

template <typename T>
static bool holds(T now, T value, unsigned int flags) {
  switch (flags & 0x3u) {
  case CU_STREAM_WAIT_VALUE_EQ:  return now == value;
  case CU_STREAM_WAIT_VALUE_AND: return (now & value) != 0;
  case CU_STREAM_WAIT_VALUE_NOR: return static_cast<T>(~(now | value)) != 0;
  default: return static_cast<std::make_signed_t<T>>(static_cast<T>(now - value)) >= 0;   // GEQ, cyclic
  }
}

template <typename T>
static void waitForValue(CUdeviceptr addr, T value, unsigned int flags) {
  const auto *at = static_cast<const volatile T *>(addr);
  auto arrived = [&] {
    vgre::core::residency::hostRange(addr, sizeof(T), false);
    return holds<T>(*at, value, flags);
  };
  if (!arrived())
    vgre::core::Scheduler::blockOn([&] {
      for (int spins = 0; !arrived(); ++spins) {
        if (spins < 128) VGRE_CPU_PAUSE();
        else std::this_thread::sleep_for(std::chrono::microseconds(20));
      }
    });
  std::atomic_thread_fence(std::memory_order_acquire);
}

template <typename T>
static void writeValue(CUdeviceptr addr, T value) {
  vgre::core::residency::hostRange(addr, sizeof(T), true);
  std::atomic_thread_fence(std::memory_order_release);
  *static_cast<volatile T *>(addr) = value;
}

namespace {
struct NodeBatch {
  CUcontext ctx;
  std::vector<CUstreamBatchMemOpParams> ops;
};
} // namespace

CUresult vgreBatchMemOpNode(const CUDA_BATCH_MEM_OP_NODE_PARAMS *p, vgre::core::GraphNode &out) {
  if (!p || p->count > 256 || (p->count && !p->paramArray) || p->flags) return CUDA_ERROR_INVALID_VALUE;
  auto batch = std::make_shared<NodeBatch>();
  batch->ctx = p->ctx;
  batch->ops.assign(p->paramArray, p->paramArray + p->count);
  for (const auto &op : batch->ops) {
    const bool wide = op.operation == 4 || op.operation == 5, wait = op.operation == 1 || op.operation == 4;
    if (op.operation < 1 || op.operation > 6) return CUDA_ERROR_INVALID_VALUE;
    if (op.operation == 3 || op.operation == 6) continue;
    if (!op.value.address || reinterpret_cast<uintptr_t>(op.value.address) % (wide ? 8 : 4) ||
        (op.value.flags & ~(wait ? 0x3u | CU_STREAM_WAIT_VALUE_FLUSH : 0x1u)))   // a write's 1: no barrier
      return CUDA_ERROR_INVALID_VALUE;
  }
  out.type = vgre::core::GraphNodeType::BATCH_MEM_OP;
  out.params = batch;
  out.action = std::make_shared<const std::function<void()>>([batch] {
    for (const auto &op : batch->ops) {
      const auto &v = op.value;
      switch (op.operation) {
      case 1: waitForValue<uint32_t>(v.address, v.value, v.flags); break;
      case 2: writeValue<uint32_t>(v.address, v.value); break;
      case 4: waitForValue<uint64_t>(v.address, v.value64, v.flags); break;
      case 5: writeValue<uint64_t>(v.address, v.value64); break;
      default: std::atomic_thread_fence(std::memory_order_seq_cst);
      }
    }
  });
  return CUDA_SUCCESS;
}

CUresult vgreBatchMemOpNodeParams(const vgre::core::GraphNode &node, CUDA_BATCH_MEM_OP_NODE_PARAMS &out) {
  const auto *held = std::any_cast<std::shared_ptr<NodeBatch>>(&node.params);
  if (!held) return CUDA_ERROR_INVALID_VALUE;
  out = {(*held)->ctx, static_cast<unsigned int>((*held)->ops.size()), (*held)->ops.data(), 0};
  return CUDA_SUCCESS;
}

extern "C" {

CUresult cuStreamBatchMemOp(CUstream stream, unsigned int count, CUstreamBatchMemOpParams *paramArray, unsigned int flags) {
  auto &api = vgre::api::CUDAInterceptor::instance();
  const CUDA_BATCH_MEM_OP_NODE_PARAMS batch{api.currentContext(), count, paramArray, flags};
  vgre::core::GraphNode node;
  if (auto err = vgreBatchMemOpNode(&batch, node)) return err;
  const auto action = node.action;
  return toCU(api.captureOrRun(stream, std::move(node), [action] { (*action)(); }));
}

static CUresult streamValue(CUstream stream, int operation, CUdeviceptr addr, cuuint64_t value, unsigned int flags) {
  CUstreamBatchMemOpParams op{};
  op.value.operation = operation;
  op.value.address = addr;
  if (operation > 2) op.value.value64 = value;
  else op.value.value = static_cast<cuuint32_t>(value);
  op.value.flags = flags;
  return cuStreamBatchMemOp(stream, 1, &op, 0);
}

CUresult cuStreamWaitValue32(CUstream s, CUdeviceptr a, cuuint32_t v, unsigned int f) { return streamValue(s, 1, a, v, f); }
CUresult cuStreamWaitValue64(CUstream s, CUdeviceptr a, cuuint64_t v, unsigned int f) { return streamValue(s, 4, a, v, f); }
CUresult cuStreamWriteValue32(CUstream s, CUdeviceptr a, cuuint32_t v, unsigned int f) { return streamValue(s, 2, a, v, f); }
CUresult cuStreamWriteValue64(CUstream s, CUdeviceptr a, cuuint64_t v, unsigned int f) { return streamValue(s, 5, a, v, f); }

// The names cuda.h gives them.
CUresult cuStreamWaitValue32_v2(CUstream s, CUdeviceptr a, cuuint32_t v, unsigned int f) { return cuStreamWaitValue32(s, a, v, f); }
CUresult cuStreamWaitValue64_v2(CUstream s, CUdeviceptr a, cuuint64_t v, unsigned int f) { return cuStreamWaitValue64(s, a, v, f); }
CUresult cuStreamWriteValue32_v2(CUstream s, CUdeviceptr a, cuuint32_t v, unsigned int f) { return cuStreamWriteValue32(s, a, v, f); }
CUresult cuStreamWriteValue64_v2(CUstream s, CUdeviceptr a, cuuint64_t v, unsigned int f) { return cuStreamWriteValue64(s, a, v, f); }
CUresult cuStreamBatchMemOp_v2(CUstream s, unsigned int n, CUstreamBatchMemOpParams *p, unsigned int f) { return cuStreamBatchMemOp(s, n, p, f); }

} // extern "C"
