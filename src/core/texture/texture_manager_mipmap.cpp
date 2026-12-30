#include "vgre/core/texture_manager.h"
#include "vgre/common/logger.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "vgre/common/openmp_helper.h"
#include "vgre/compiler/cpu_cuda_fp16.h"

namespace vgre {
namespace core {


// ── Mipmapped array pipeline ──────────────────────────────────────────────

VGREResult TextureManager::createMipmappedArray(TextureId &outId, size_t width, size_t height, size_t elementSize,
                                                 unsigned int mipLevels, const TextureDescriptor &desc) {
    return createMipmappedLayeredArray(outId, width, height, elementSize, mipLevels, 0, desc);
}

VGREResult TextureManager::createMipmappedLayeredArray(TextureId &outId, size_t width, size_t height,
                                                       size_t elementSize, unsigned int mipLevels,
                                                       unsigned int layers, const TextureDescriptor &desc) {
    ArrayInfo info;
    info.width = width;
    info.height = height;
    info.layers = layers;
    info.levels = mipLevels;
    info.mipmapped = true;
    info.elementSize = elementSize;
    info.elementType = desc.elementType;
    return createArray(outId, info, desc);
}

// Box-filter 2×2 downscale of float32 data.
// src is (sw × sh) floats; dst is (dw × dh) floats where dw = sw/2, dh = sh/2.
static void boxFilter2D(const float *src, size_t sw, size_t sh,
                        float *dst, size_t dw, size_t dh) {
    #ifdef _OPENMP
    #pragma omp parallel for OMP_COLLAPSE(2) if (dw * dh > 1024)
    #endif
    for (size_t y = 0; y < dh; ++y) {
        for (size_t x = 0; x < dw; ++x) {
            size_t sx = x * 2, sy = y * 2;
            // Gather 2×2 neighbourhood (clamp at edges)
            float s00 = src[sy * sw + sx];
            float s10 = (sx + 1 < sw) ? src[sy * sw + sx + 1] : s00;
            float s01 = (sy + 1 < sh) ? src[(sy + 1) * sw + sx] : s00;
            float s11 = (sx + 1 < sw && sy + 1 < sh)
                            ? src[(sy + 1) * sw + sx + 1]
                            : s00;
            dst[y * dw + x] = (s00 + s10 + s01 + s11) * 0.25f;
        }
    }
}

static size_t baseTypeSize(TextureElementType t) {
    switch (t) {
        case TextureElementType::UINT8:
        case TextureElementType::INT8:     return 1;
        case TextureElementType::UINT16:
        case TextureElementType::INT16:
        case TextureElementType::FP16:      return 2;
        case TextureElementType::UINT32:
        case TextureElementType::INT32:
        case TextureElementType::FLOAT32:   return 4;
        default:                           return 0;
    }
}

static void channelToFloat(const uint8_t* src, size_t srcStride, size_t count,
                           TextureElementType type, float* dst) {
    switch (type) {
        case TextureElementType::FLOAT32:
            #ifdef _OPENMP
            #pragma omp parallel for if (count > 1024)
            #endif
            for (size_t i = 0; i < count; ++i)
                dst[i] = reinterpret_cast<const float*>(src + i * srcStride)[0];
            break;
        case TextureElementType::FP16:
            #ifdef _OPENMP
            #pragma omp parallel for if (count > 1024)
            #endif
            for (size_t i = 0; i < count; ++i)
                dst[i] = vgre_cuda::__half2float(reinterpret_cast<const vgre_cuda::__half*>(src + i * srcStride)[0]);
            break;
        case TextureElementType::INT8:
            #ifdef _OPENMP
            #pragma omp parallel for if (count > 1024)
            #endif
            for (size_t i = 0; i < count; ++i)
                dst[i] = static_cast<float>(reinterpret_cast<const int8_t*>(src + i * srcStride)[0]);
            break;
        case TextureElementType::INT16:
            #ifdef _OPENMP
            #pragma omp parallel for if (count > 1024)
            #endif
            for (size_t i = 0; i < count; ++i)
                dst[i] = static_cast<float>(reinterpret_cast<const int16_t*>(src + i * srcStride)[0]);
            break;
        case TextureElementType::INT32:
            #ifdef _OPENMP
            #pragma omp parallel for if (count > 1024)
            #endif
            for (size_t i = 0; i < count; ++i)
                dst[i] = static_cast<float>(reinterpret_cast<const int32_t*>(src + i * srcStride)[0]);
            break;
        case TextureElementType::UINT8:
            #ifdef _OPENMP
            #pragma omp parallel for if (count > 1024)
            #endif
            for (size_t i = 0; i < count; ++i)
                dst[i] = static_cast<float>(reinterpret_cast<const uint8_t*>(src + i * srcStride)[0]);
            break;
        case TextureElementType::UINT16:
            #ifdef _OPENMP
            #pragma omp parallel for if (count > 1024)
            #endif
            for (size_t i = 0; i < count; ++i)
                dst[i] = static_cast<float>(reinterpret_cast<const uint16_t*>(src + i * srcStride)[0]);
            break;
        case TextureElementType::UINT32:
            #ifdef _OPENMP
            #pragma omp parallel for if (count > 1024)
            #endif
            for (size_t i = 0; i < count; ++i)
                dst[i] = static_cast<float>(reinterpret_cast<const uint32_t*>(src + i * srcStride)[0]);
            break;
        default:
            break;
    }
}

static void floatToChannel(const float* src, uint8_t* dst, size_t dstStride,
                           size_t count, TextureElementType type) {
    switch (type) {
        case TextureElementType::FLOAT32:
            #ifdef _OPENMP
            #pragma omp parallel for if (count > 1024)
            #endif
            for (size_t i = 0; i < count; ++i)
                reinterpret_cast<float*>(dst + i * dstStride)[0] = src[i];
            break;
        case TextureElementType::FP16:
            #ifdef _OPENMP
            #pragma omp parallel for if (count > 1024)
            #endif
            for (size_t i = 0; i < count; ++i)
                reinterpret_cast<vgre_cuda::__half*>(dst + i * dstStride)[0] = vgre_cuda::__float2half(src[i]);
            break;
        case TextureElementType::INT8:
            #ifdef _OPENMP
            #pragma omp parallel for if (count > 1024)
            #endif
            for (size_t i = 0; i < count; ++i)
                reinterpret_cast<int8_t*>(dst + i * dstStride)[0] = static_cast<int8_t>(src[i]);
            break;
        case TextureElementType::INT16:
            #ifdef _OPENMP
            #pragma omp parallel for if (count > 1024)
            #endif
            for (size_t i = 0; i < count; ++i)
                reinterpret_cast<int16_t*>(dst + i * dstStride)[0] = static_cast<int16_t>(src[i]);
            break;
        case TextureElementType::INT32:
            #ifdef _OPENMP
            #pragma omp parallel for if (count > 1024)
            #endif
            for (size_t i = 0; i < count; ++i)
                reinterpret_cast<int32_t*>(dst + i * dstStride)[0] = static_cast<int32_t>(src[i]);
            break;
        case TextureElementType::UINT8:
            #ifdef _OPENMP
            #pragma omp parallel for if (count > 1024)
            #endif
            for (size_t i = 0; i < count; ++i)
                reinterpret_cast<uint8_t*>(dst + i * dstStride)[0] = static_cast<uint8_t>(src[i]);
            break;
        case TextureElementType::UINT16:
            #ifdef _OPENMP
            #pragma omp parallel for if (count > 1024)
            #endif
            for (size_t i = 0; i < count; ++i)
                reinterpret_cast<uint16_t*>(dst + i * dstStride)[0] = static_cast<uint16_t>(src[i]);
            break;
        case TextureElementType::UINT32:
            #ifdef _OPENMP
            #pragma omp parallel for if (count > 1024)
            #endif
            for (size_t i = 0; i < count; ++i)
                reinterpret_cast<uint32_t*>(dst + i * dstStride)[0] = static_cast<uint32_t>(src[i]);
            break;
        default:
            break;
    }
}

VGREResult TextureManager::generateMipmaps(TextureId id) {
    std::lock_guard<std::recursive_mutex> lock(mutex_);

    auto it = arrays_.find(id);
    if (it == arrays_.end() || !it->second.info.mipmapped) {
        VGRE_LOG_ERROR("TextureManager",
                       "generateMipmaps: id " + std::to_string(id) +
                       " is not a mipmapped array");
        return VGREResult::ERR_INVALID_VALUE;
    }
    const ArrayRecord &array = it->second;
    const TextureElementType type = array.info.elementType;
    const size_t element = array.info.elementSize, bSize = baseTypeSize(type);
    if (bSize == 0 || element % bSize != 0) {
        VGRE_LOG_WARN("TextureManager",
                      "generateMipmaps: unsupported element size/type combo");
        return VGREResult::ERR_NOT_SUPPORTED;
    }

    for (unsigned layer = 0; layer < std::max(array.info.layers, 1u); ++layer) {
        uint8_t *base = array.storage->data + array.offset + layer * array.layerStride;
        for (unsigned m = 1; m < array.info.levels; ++m) {
            const MipLevel &from = array.chain->levels[m - 1], &to = array.chain->levels[m];
            const size_t srcPixels = from.width * from.height, dstPixels = to.width * to.height;
            std::vector<float> srcF(srcPixels), dstF(dstPixels), nextF;
            for (size_t z = 0; z < to.depth; ++z) {
                // the one or two slices of the level above that this one stands for
                const size_t z0 = std::min(2 * z, from.depth - 1), z1 = std::min(2 * z + 1, from.depth - 1);
                for (size_t ch = 0; ch < element / bSize; ++ch) {
                    const uint8_t *src = base + from.offset + ch * bSize;
                    channelToFloat(src + z0 * srcPixels * element, element, srcPixels, type, srcF.data());
                    boxFilter2D(srcF.data(), from.width, from.height, dstF.data(), to.width, to.height);
                    if (z1 != z0) {
                        nextF.resize(dstPixels);
                        channelToFloat(src + z1 * srcPixels * element, element, srcPixels, type, srcF.data());
                        boxFilter2D(srcF.data(), from.width, from.height, nextF.data(), to.width, to.height);
                        for (size_t i = 0; i < dstPixels; ++i) dstF[i] = (dstF[i] + nextF[i]) * 0.5f;
                    }
                    floatToChannel(dstF.data(), base + to.offset + z * dstPixels * element + ch * bSize, element,
                                   dstPixels, type);
                }
            }
        }
    }
    return VGREResult::SUCCESS;
}

const void *TextureManager::getMipmapLevelData(TextureId id, unsigned int level) const {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    auto it = arrays_.find(id);
    if (it == arrays_.end() || !it->second.info.mipmapped || level >= it->second.info.levels) return nullptr;
    return it->second.storage->data + it->second.offset + it->second.chain->levels[level].offset;
}

void *TextureManager::getMipmapLevelData(TextureId id, unsigned int level) {
    return const_cast<void *>(static_cast<const TextureManager *>(this)->getMipmapLevelData(id, level));
}

void *TextureManager::getMipmappedLayeredLevelData(TextureId id, unsigned int layer, unsigned int level) {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    auto it = arrays_.find(id);
    if (it == arrays_.end() || layer >= it->second.info.layers) return nullptr;
    auto *first = static_cast<uint8_t *>(getMipmapLevelData(id, level));
    return first ? first + layer * it->second.layerStride : nullptr;
}

} // namespace core
} // namespace vgre
