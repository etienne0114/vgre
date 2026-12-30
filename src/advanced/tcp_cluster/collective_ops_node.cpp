/**
 * CollectiveOpsManager - node-wide collectives (the master and every worker): all-reduce,
 * barrier, and the reductions themselves. The transport and the gathers are in
 * collective_ops_manager.cpp.
 */
#include "vgre/advanced/tcp_cluster/internal/collective_ops_manager.h"
#include "vgre/advanced/tcp_cluster.h"
#include "vgre/api/vgre_c_api.h"
#include "vgre/common/logger.h"
#include "vgre/common/types.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>

// SIMD intrinsics headers — AVX2 is RUNTIME-DISPATCHED (compiled unconditionally
// via target attribute, picked by CPUID). SSE2 is part of the x86-64 baseline so
// it is always available on x86-64 and needs no runtime guard.
#include "vgre/common/simd_dispatch.h"
#if defined(__SSE2__) || defined(_M_X64) || defined(_M_AMD64)
#include <emmintrin.h>  // SSE2
#elif defined(__ARM_NEON__) || defined(__aarch64__)
#include <arm_neon.h>   // ARM NEON (AArch32 / AArch64)
#endif

namespace vgre {
namespace advanced {

namespace {
using Clock = std::chrono::steady_clock;

// VGRE_REDUCTION_TIMEOUT_MS, or 30 s plus the data's time at 10 MB/s.
int collectiveTimeoutMs(size_t bytes) {
  if (const char* e = vgre_get_config("VGRE_REDUCTION_TIMEOUT_MS")) {
    const int v = std::atoi(e);
    if (v > 0) return v;
  }
  return static_cast<int>(std::min<size_t>(30000 + bytes / 10000, 24u * 3600u * 1000u));
}
} // namespace

// ── Node-wide collectives: the master and every worker ─────────────────────────

VGREResult CollectiveOpsManager::allReduce(void* ptr, size_t count, int datatype, ReductionOp op) {
  Combine combine;
  auto typed = [&](auto zero) {
    using T = decltype(zero);
    combine = [this, count, op](uint8_t* acc, const uint8_t* in) {
      applyReduce(reinterpret_cast<T*>(acc), reinterpret_cast<const T*>(in), count, op);
    };
  };
  switch (static_cast<ArgType>(datatype)) {
    case ArgType::FLOAT32: typed(float{}); break;
    case ArgType::FLOAT64: typed(double{}); break;
    case ArgType::INT32: typed(int32_t{}); break;
    case ArgType::INT64: typed(int64_t{}); break;
    case ArgType::UINT32: typed(uint32_t{}); break;
    case ArgType::UINT64: typed(uint64_t{}); break;
    case ArgType::FLOAT16:
    case ArgType::BFLOAT16:
      combine = [this, count, op, datatype](uint8_t* acc, const uint8_t* in) { applyReduceFp16(acc, in, count, op, datatype); };
      break;
    default: return VGREResult::ERR_INVALID_VALUE; // not a number
  }
  const size_t element_size = ::vgre::vgre_get_type_size(datatype);
  if (!ptr || count > SIZE_MAX / element_size) return VGREResult::ERR_INVALID_VALUE;
  const uint64_t signature = (static_cast<uint64_t>(encodeCollectiveOpType(0, op)) << 32) | static_cast<uint32_t>(datatype);
  return nodeCollective(static_cast<uint8_t*>(ptr), count * element_size, signature, combine);
}

VGREResult CollectiveOpsManager::barrier() {
  return nodeCollective(nullptr, 0, static_cast<uint64_t>(encodeCollectiveOpType(1, ReductionOp::Sum)) << 32,
                        [](uint8_t*, const uint8_t*) {});
}

VGREResult CollectiveOpsManager::nodeCollective(uint8_t* data, size_t bytes, uint64_t signature, const Combine& combine) {
  if (!parent_->isEnabled()) return VGREResult::ERR_NOT_INITIALIZED;
  std::lock_guard<std::mutex> one(nodeCallMu_);
  const int timeoutMs = collectiveTimeoutMs(bytes);
  if (!parent_->isMaster()) return workerCollective(data, bytes, signature, timeoutMs);
  parent_->is_reducing_ = true;
  const VGREResult r = masterCollective(data, bytes, signature, combine, timeoutMs);
  parent_->is_reducing_ = false;
  return r;
}

// A worker's n-th node-wide collective meets the master's next one: each connection's data is
// taken in the order it was sent. A worker that leaves while the master waits is left out.
VGREResult CollectiveOpsManager::masterCollective(uint8_t* data, size_t bytes, uint64_t signature, const Combine& combine,
                                                  int timeoutMs) {
  const auto deadline = Clock::now() + std::chrono::milliseconds(timeoutMs);
  std::vector<std::pair<std::shared_ptr<void>, NodeMessage>> in;
  VGREResult result = VGREResult::SUCCESS;
  for (;;) {
    const auto live = workers(); // before mu_: see the lock order
    std::unique_lock<std::mutex> lock(mu_);
    auto ready = [&](const std::shared_ptr<void>& c) {
      const auto it = inbox_.find(c.get());
      return it != inbox_.end() && !it->second.queue.empty() && it->second.queue.front().complete;
    };
    const bool all = std::all_of(live.begin(), live.end(), ready);
    if (!parent_->isEnabled()) return VGREResult::ERR_IO;
    if (!all && Clock::now() < deadline) {
      cv_.wait_for(lock, std::chrono::milliseconds(20));
      continue;
    }
    if (!all) result = VGREResult::ERR_TIMEOUT;
    for (const auto& c : live) {
      auto& box = inbox_[c.get()];
      box.conn = c;
      if (ready(c)) {
        in.emplace_back(c, std::move(box.queue.front()));
        box.queue.pop_front();
      } else {
        ++box.skip;
      }
    }
    for (auto it = inbox_.begin(); it != inbox_.end();) it = connected(it->second.conn) ? std::next(it) : inbox_.erase(it);
    break;
  }
  for (const auto& m : in)
    if (m.second.signature != signature || m.second.data.size() != bytes) {
      VGRE_LOG_ERROR("TCPCluster", "collective: the nodes called it with different operations, datatypes or counts");
      if (result == VGREResult::SUCCESS) result = VGREResult::ERR_INVALID_VALUE;
    }
  if (result == VGREResult::SUCCESS)
    for (const auto& m : in) combine(data, m.second.data.data());
  for (const auto& m : in) {
    if (result != VGREResult::SUCCESS) {
      sendFailure(m.first, {m.second.seq, signature}, kCollectivePartNode, result);
      continue;
    }
    CollectivePartPacket h{};
    h.key[0] = m.second.seq;
    h.key[1] = signature;
    h.flags = kCollectivePartNode;
    if (!sendPart(m.first, h, data, bytes)) VGRE_LOG_ERROR("TCPCluster", "collective: a worker did not take the result");
  }
  return result;
}

VGREResult CollectiveOpsManager::workerCollective(uint8_t* data, size_t bytes, uint64_t signature, int timeoutMs) {
  CollectivePartPacket h{};
  h.key[1] = signature;
  h.flags = kCollectivePartNode;
  {
    std::lock_guard<std::mutex> lock(mu_);
    h.key[0] = ++nodeSeq_;
    reply_ = NodeMessage{};
    replyError_ = VGREResult::SUCCESS;
  }
  if (!parent_->hasMaster()) return VGREResult::ERR_NOT_INITIALIZED;
  if (!sendPart(nullptr, h, data, bytes)) return VGREResult::ERR_IO;
  const auto deadline = Clock::now() + std::chrono::milliseconds(timeoutMs);
  std::unique_lock<std::mutex> lock(mu_);
  while (!reply_.complete && replyError_ == VGREResult::SUCCESS) {
    if (!parent_->isEnabled() || !parent_->hasMaster()) return VGREResult::ERR_IO;
    if (Clock::now() >= deadline) return VGREResult::ERR_TIMEOUT;
    cv_.wait_for(lock, std::chrono::milliseconds(100));
  }
  if (replyError_ != VGREResult::SUCCESS) return replyError_;
  if (reply_.data.size() != bytes) return VGREResult::ERR_INVALID_VALUE;
  if (bytes) memcpy(data, reply_.data.data(), bytes);
  return VGREResult::SUCCESS;
}

void CollectiveOpsManager::onNodePart(const std::shared_ptr<void>& conn, const CollectivePartPacket& h, const uint8_t* data,
                                      size_t n) {
  VGREResult refuse = VGREResult::SUCCESS;
  {
    std::lock_guard<std::mutex> lock(mu_);
    NodeMessage* m = &reply_;
    NodeInbox* box = nullptr;
    if (conn) {
      box = &inbox_[conn.get()];
      box->conn = conn;
      if (h.offset == 0) box->queue.emplace_back();
      if (box->queue.empty()) return; // the rest of data already refused
      m = &box->queue.back();
    } else {
      if (h.key[0] != nodeSeq_ || reply_.complete) return; // of a call that was given up
      if (h.flags & kCollectivePartFail) {
        replyError_ = static_cast<VGREResult>(h.rank);
        cv_.notify_all();
        return;
      }
    }
    if (h.offset == 0) {
      m->seq = h.key[0];
      m->signature = h.key[1];
      m->total = h.total;
      m->data.clear();
    }
    if (m->complete || m->seq != h.key[0] || m->total != h.total || h.offset != m->data.size() || n > h.total - h.offset) {
      if (!box) {
        replyError_ = VGREResult::ERR_INVALID_VALUE;
      } else {
        if (!m->complete) box->queue.pop_back();
        refuse = VGREResult::ERR_INVALID_VALUE;
      }
    } else {
      m->data.insert(m->data.end(), data, data + n);
      m->complete = m->data.size() == m->total;
      if (box && m->complete && box->skip > 0) {
        --box->skip;
        box->queue.pop_back();
        refuse = VGREResult::ERR_TIMEOUT;
      }
    }
    cv_.notify_all();
  }
  if (refuse != VGREResult::SUCCESS) sendFailure(conn, {h.key[0], h.key[1]}, kCollectivePartNode, refuse);
}

#if defined(VGRE_SIMD_X86)
// Runtime-selected AVX2 element-wise add (dst += src), compiled unconditionally.
template<typename T>
VGRE_TARGET_AVX2 static void reduce_add_avx2(T* dst, const T* src, size_t count) {
  size_t i = 0;
  if constexpr (std::is_same_v<T, float>) {
    size_t e = (count / 8) * 8;
    for (; i < e; i += 8)
      _mm256_storeu_ps(dst + i, _mm256_add_ps(_mm256_loadu_ps(dst + i), _mm256_loadu_ps(src + i)));
  } else if constexpr (std::is_same_v<T, double>) {
    size_t e = (count / 4) * 4;
    for (; i < e; i += 4)
      _mm256_storeu_pd(dst + i, _mm256_add_pd(_mm256_loadu_pd(dst + i), _mm256_loadu_pd(src + i)));
  } else if constexpr (std::is_same_v<T, int32_t> || std::is_same_v<T, uint32_t>) {
    size_t e = (count / 8) * 8;
    for (; i < e; i += 8)
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i),
        _mm256_add_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i)),
                         _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i))));
  } else if constexpr (std::is_same_v<T, int64_t> || std::is_same_v<T, uint64_t>) {
    size_t e = (count / 4) * 4;
    for (; i < e; i += 4)
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i),
        _mm256_add_epi64(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i)),
                         _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i))));
  }
  for (; i < count; ++i) dst[i] += src[i];
}
#endif

// applyReduce — supports Sum (SIMD-optimized), Prod, Max, Min.
template<typename T>
void CollectiveOpsManager::applyReduce(T* dst, const T* src, size_t count, ReductionOp op) {
  if (op == ReductionOp::Sum) {
    // SIMD-optimized sum reduction. AVX2 is selected at runtime; otherwise the
    // SSE2 baseline (always present on x86-64) or NEON handles it.
#if defined(VGRE_SIMD_X86)
    if (vgre::simd::have_avx2()) { reduce_add_avx2(dst, src, count); return; }
#endif
#if defined(__SSE2__) || defined(_M_X64) || defined(_M_AMD64)
    if constexpr (std::is_same_v<T, float>) {
      size_t i = 0; const size_t simd_width = 4; const size_t simd_end = (count / simd_width) * simd_width;
      for (; i < simd_end; i += simd_width) {
        __m128 dst_vec = _mm_loadu_ps(dst + i); __m128 src_vec = _mm_loadu_ps(src + i);
        _mm_storeu_ps(dst + i, _mm_add_ps(dst_vec, src_vec));
      }
      for (; i < count; ++i) dst[i] += src[i];
    } else if constexpr (std::is_same_v<T, double>) {
      size_t i = 0; const size_t simd_width = 2; const size_t simd_end = (count / simd_width) * simd_width;
      for (; i < simd_end; i += simd_width) {
        __m128d dst_vec = _mm_loadu_pd(dst + i); __m128d src_vec = _mm_loadu_pd(src + i);
        _mm_storeu_pd(dst + i, _mm_add_pd(dst_vec, src_vec));
      }
      for (; i < count; ++i) dst[i] += src[i];
    } else if constexpr (std::is_same_v<T, int32_t> || std::is_same_v<T, uint32_t>) {
      size_t i = 0; const size_t simd_width = 4; const size_t simd_end = (count / simd_width) * simd_width;
      for (; i < simd_end; i += simd_width) {
        __m128i dst_vec = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i));
        __m128i src_vec = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), _mm_add_epi32(dst_vec, src_vec));
      }
      for (; i < count; ++i) dst[i] += src[i];
    } else if constexpr (std::is_same_v<T, int64_t> || std::is_same_v<T, uint64_t>) {
      size_t i = 0; const size_t simd_width = 2; const size_t simd_end = (count / simd_width) * simd_width;
      for (; i < simd_end; i += simd_width) {
        __m128i dst_vec = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i));
        __m128i src_vec = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), _mm_add_epi64(dst_vec, src_vec));
      }
      for (; i < count; ++i) dst[i] += src[i];
    } else { for (size_t i = 0; i < count; ++i) dst[i] += src[i]; }
#elif defined(__ARM_NEON__) || defined(__aarch64__)
    if constexpr (std::is_same_v<T, float>) {
      size_t i = 0; const size_t simd_end = (count / 4) * 4;
      for (; i < simd_end; i += 4) { float32x4_t d = vld1q_f32(dst + i); float32x4_t s = vld1q_f32(src + i); vst1q_f32(dst + i, vaddq_f32(d, s)); }
      for (; i < count; ++i) dst[i] += src[i];
    } else if constexpr (std::is_same_v<T, double>) {
      size_t i = 0; const size_t simd_end = (count / 2) * 2;
      for (; i < simd_end; i += 2) { float64x2_t d = vld1q_f64(dst + i); float64x2_t s = vld1q_f64(src + i); vst1q_f64(dst + i, vaddq_f64(d, s)); }
      for (; i < count; ++i) dst[i] += src[i];
    } else if constexpr (std::is_same_v<T, int32_t> || std::is_same_v<T, uint32_t>) {
      size_t i = 0; const size_t simd_end = (count / 4) * 4;
      for (; i < simd_end; i += 4) {
        int32x4_t d = vld1q_s32(reinterpret_cast<const int32_t*>(dst + i)); int32x4_t s = vld1q_s32(reinterpret_cast<const int32_t*>(src + i));
        vst1q_s32(reinterpret_cast<int32_t*>(dst + i), vaddq_s32(d, s));
      }
      for (; i < count; ++i) dst[i] += src[i];
    } else if constexpr (std::is_same_v<T, int64_t> || std::is_same_v<T, uint64_t>) {
      size_t i = 0; const size_t simd_end = (count / 2) * 2;
      for (; i < simd_end; i += 2) {
        int64x2_t d = vld1q_s64(reinterpret_cast<const int64_t*>(dst + i)); int64x2_t s = vld1q_s64(reinterpret_cast<const int64_t*>(src + i));
        vst1q_s64(reinterpret_cast<int64_t*>(dst + i), vaddq_s64(d, s));
      }
      for (; i < count; ++i) dst[i] += src[i];
    } else { for (size_t i = 0; i < count; ++i) dst[i] += src[i]; }
#else
    for (size_t i = 0; i < count; ++i) dst[i] += src[i];
#endif
  } else if (op == ReductionOp::Prod) {
    for (size_t i = 0; i < count; ++i) dst[i] *= src[i];
  } else if (op == ReductionOp::Max) {
    for (size_t i = 0; i < count; ++i) if (src[i] > dst[i]) dst[i] = src[i];
  } else if (op == ReductionOp::Min) {
    for (size_t i = 0; i < count; ++i) if (src[i] < dst[i]) dst[i] = src[i];
  }
}

// ── FP16/BF16 helpers ─────────────────────────────────────────────────────────

static float fp16_to_f32(uint16_t h) {
    uint32_t sign = (h >> 15) & 1;
    uint32_t exp  = (h >> 10) & 0x1F;
    uint32_t mant = h & 0x3FF;
    if (exp == 0) {
        if (mant == 0) return sign ? -0.0f : 0.0f;
        float f = static_cast<float>(mant) / 1024.0f * (1.0f / 16384.0f);
        return sign ? -f : f;
    } else if (exp == 31) {
        return (mant == 0) ? (sign ? -std::numeric_limits<float>::infinity()
                                   :  std::numeric_limits<float>::infinity())
                           : std::numeric_limits<float>::quiet_NaN();
    }
    float f = (1.0f + static_cast<float>(mant) / 1024.0f)
              * std::pow(2.0f, static_cast<int>(exp) - 15);
    return sign ? -f : f;
}

static uint16_t f32_to_fp16(float f) {
    uint32_t u; memcpy(&u, &f, sizeof(u));
    uint32_t sign = (u >> 31) & 1;
    int32_t exp = static_cast<int32_t>((u >> 23) & 0xFF) - 127;
    uint32_t mant = u & 0x7FFFFF;
    if (std::isnan(f)) return (sign << 15) | 0x7E00;
    if (std::isinf(f)) return (sign << 15) | 0x7C00;
    if (exp <= -25) return sign << 15; // zero / underflow
    if (exp > 15) return (sign << 15) | 0x7C00; // overflow → inf
    if (exp <= -14) {
        int shift = -14 - exp;
        uint32_t m = (1U << 23) | mant;
        m >>= (shift + 1);
        return static_cast<uint16_t>((sign << 15) | (m & 0x3FF));
    }
    uint32_t e = static_cast<uint32_t>(exp + 15);
    uint32_t m = (mant + 0xFFFU) >> 13; // round to nearest
    if (m > 0x3FF) { m = 0; e++; }
    return static_cast<uint16_t>((sign << 15) | (e << 10) | (m & 0x3FF));
}

static float bf16_to_f32(uint16_t b) {
    uint32_t u = (static_cast<uint32_t>(b) << 16);
    float f; memcpy(&f, &u, sizeof(f));
    return f;
}

static uint16_t f32_to_bf16(float f) {
    uint32_t u; memcpy(&u, &f, sizeof(u));
    // Round to nearest even: add 1 to bit 15 if bit 16 is 1
    if ((u & 0x0001FFFFU) > 0x00010000U) u += 0x00010000U;
    return static_cast<uint16_t>(u >> 16);
}

// ── applyReduceFp16 ───────────────────────────────────────────────────────────

void CollectiveOpsManager::applyReduceFp16(
    uint8_t* dst, const uint8_t* src, size_t count, ReductionOp op, int datatype) {
    bool isBf16 = (static_cast<ArgType>(datatype) == ArgType::BFLOAT16);
    auto decode = [&](uint16_t v) -> float {
        return isBf16 ? bf16_to_f32(v) : fp16_to_f32(v);
    };
    auto encode = [&](float f) -> uint16_t {
        return isBf16 ? f32_to_bf16(f) : f32_to_fp16(f);
    };

    if (op == ReductionOp::Sum) {
        for (size_t i = 0; i < count; ++i) {
            uint16_t dv, sv;
            memcpy(&dv, dst + i * 2, sizeof(dv));
            memcpy(&sv, src + i * 2, sizeof(sv));
            float fv = decode(dv) + decode(sv);
            uint16_t rv = encode(fv);
            memcpy(dst + i * 2, &rv, sizeof(rv));
        }
    } else if (op == ReductionOp::Prod) {
        for (size_t i = 0; i < count; ++i) {
            uint16_t dv, sv;
            memcpy(&dv, dst + i * 2, sizeof(dv));
            memcpy(&sv, src + i * 2, sizeof(sv));
            float fv = decode(dv) * decode(sv);
            uint16_t rv = encode(fv);
            memcpy(dst + i * 2, &rv, sizeof(rv));
        }
    } else if (op == ReductionOp::Max) {
        for (size_t i = 0; i < count; ++i) {
            uint16_t dv, sv;
            memcpy(&dv, dst + i * 2, sizeof(dv));
            memcpy(&sv, src + i * 2, sizeof(sv));
            float fv = decode(dv), fsv = decode(sv);
            uint16_t rv = (fsv > fv) ? sv : dv;
            memcpy(dst + i * 2, &rv, sizeof(rv));
        }
    } else if (op == ReductionOp::Min) {
        for (size_t i = 0; i < count; ++i) {
            uint16_t dv, sv;
            memcpy(&dv, dst + i * 2, sizeof(dv));
            memcpy(&sv, src + i * 2, sizeof(sv));
            float fv = decode(dv), fsv = decode(sv);
            uint16_t rv = (fsv < fv) ? sv : dv;
            memcpy(dst + i * 2, &rv, sizeof(rv));
        }
    }
}

// Explicit template instantiations
template void CollectiveOpsManager::applyReduce<float>(float*, const float*, size_t, ReductionOp);
template void CollectiveOpsManager::applyReduce<double>(double*, const double*, size_t, ReductionOp);
template void CollectiveOpsManager::applyReduce<int32_t>(int32_t*, const int32_t*, size_t, ReductionOp);
template void CollectiveOpsManager::applyReduce<int64_t>(int64_t*, const int64_t*, size_t, ReductionOp);
template void CollectiveOpsManager::applyReduce<uint32_t>(uint32_t*, const uint32_t*, size_t, ReductionOp);
template void CollectiveOpsManager::applyReduce<uint64_t>(uint64_t*, const uint64_t*, size_t, ReductionOp);

} // namespace advanced
} // namespace vgre
