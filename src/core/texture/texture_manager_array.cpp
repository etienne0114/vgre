#include "vgre/core/texture_manager.h"
#include "vgre/common/logger.h"
#include "vgre/core/device_residency.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace vgre {
namespace core {

// ── Queries ────────────────────────────────────────────────────────────────
size_t TextureManager::getTextureCount() const {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  return textures_.size();
}

size_t TextureManager::getSurfaceCount() const {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  return surfaces_.size();
}

// ── Singleton ────────────────────────────────────────────────────────────────────
TextureManager &TextureManager::instance() {
  // Never destroyed: worker threads and the engine's exit handler can outlive static destruction.
  static TextureManager *mgr = new TextureManager();
  return *mgr;
}
// ── 3D texture fetch ─────────────────────────────────────────────────────────
float TextureManager::tex3D(TextureId id, float x, float y, float z) const {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  auto it = textures_.find(id);
  if (it == textures_.end()) return 0.0f;

  const auto &tex = it->second;
  if (tex.mips > 1 && !tex.desc.plainMips()) return tex3DChan(id, x, y, z, 0);
  int w = static_cast<int>(tex.width);
  int h = static_cast<int>(tex.height);
  int d = static_cast<int>(tex.depth);

  float sampleX = x, sampleY = y, sampleZ = z;
  if (tex.desc.normalizedCoords) {
    sampleX *= static_cast<float>(w);
    sampleY *= static_cast<float>(h);
    sampleZ *= static_cast<float>(d);
  }

  if (tex.desc.filterMode == TextureFilterMode::POINT) {
    // Nearest-neighbor
    int ix = static_cast<int>(std::floor(sampleX));
    int iy = static_cast<int>(std::floor(sampleY));
    int iz = static_cast<int>(std::floor(sampleZ));
    double value = sampleTexel(tex, ix, iy, iz);
    return static_cast<float>(value);
  }

  // Trilinear interpolation
  float fx = sampleX - 0.5f;
  float fy = sampleY - 0.5f;
  float fz = sampleZ - 0.5f;
  int x0 = static_cast<int>(std::floor(fx));
  int y0 = static_cast<int>(std::floor(fy));
  int z0 = static_cast<int>(std::floor(fz));
  int x1 = x0 + 1, y1 = y0 + 1, z1 = z0 + 1;
  float fracX = fx - static_cast<float>(x0);
  float fracY = fy - static_cast<float>(y0);
  float fracZ = fz - static_cast<float>(z0);

  auto sample3D = [&](int sx, int sy, int sz) -> double {
    return sampleTexel(tex, sx, sy, sz);
  };

  // Interpolate along x for each (y, z) corner
  double c000 = sample3D(x0, y0, z0), c100 = sample3D(x1, y0, z0);
  double c010 = sample3D(x0, y1, z0), c110 = sample3D(x1, y1, z0);
  double c001 = sample3D(x0, y0, z1), c101 = sample3D(x1, y0, z1);
  double c011 = sample3D(x0, y1, z1), c111 = sample3D(x1, y1, z1);

  // Bilinear on z=0 plane
  double t0 = c000 * (1.0 - fracX) + c100 * fracX;
  double b0 = c010 * (1.0 - fracX) + c110 * fracX;
  double front = t0 * (1.0 - fracY) + b0 * fracY;

  // Bilinear on z=1 plane
  double t1 = c001 * (1.0 - fracX) + c101 * fracX;
  double b1 = c011 * (1.0 - fracX) + c111 * fracX;
  double back = t1 * (1.0 - fracY) + b1 * fracY;

  // Linear between front and back
  return static_cast<float>(front * (1.0 - fracZ) + back * fracZ);
}

// ── 3D Texture creation (explicit depth) ─────────────────────────────────────
VGREResult TextureManager::createTexture3D(TextureId &outId, const void *data,
                                           size_t width, size_t height,
                                           size_t depth, size_t elementSize,
                                           const TextureDescriptor &desc) {
  if (!data || width == 0 || height == 0 || depth == 0 || elementSize == 0)
    return VGREResult::ERR_INVALID_VALUE;

  std::lock_guard<std::recursive_mutex> lock(mutex_);

  TextureObject tex;
  tex.id = nextTextureId_++;
  tex.data = data;
  tex.offsetInBytes = 0;
  tex.width = width;
  tex.height = height;
  tex.depth = depth;
  tex.elementSize = elementSize;
  tex.desc = desc;

  textures_[tex.id] = tex;
  outId = tex.id;

  VGRE_LOG_INFO("TextureManager",
                "Created 3D texture " + std::to_string(tex.id) + " (" +
                    std::to_string(width) + "x" + std::to_string(height) +
                    "x" + std::to_string(depth) + ", " +
                    std::to_string(elementSize) + " bytes/element)");

  return VGREResult::SUCCESS;
}

// ── Arrays ────────────────────────────────────────────────────────────────────
TextureObject TextureManager::arrayTexture(const ArrayRecord &array, const TextureDescriptor &desc) {
  TextureObject tex;
  tex.data = array.storage->data;
  tex.offsetInBytes = array.offset;
  tex.width = array.info.width;
  tex.height = std::max<size_t>(array.info.height, 1);
  tex.depth = std::max<size_t>(array.info.depth, 1);
  tex.elementSize = array.info.elementSize;
  tex.layers = std::max(array.info.layers, 1u);
  tex.mips = array.info.levels;
  tex.desc = desc;
  tex.desc.elementType = array.info.elementType;
  tex.desc.normalizedRead = tex.desc.normalizedRead || array.info.normalized;
  tex.layerStride = array.layerStride;
  if (array.info.levels > 1) tex.chain = array.chain;
  tex.storage = array.storage;
  return tex;
}

VGREResult TextureManager::createArray(TextureId &outId, const ArrayInfo &info, const TextureDescriptor &desc,
                                       void *memory, size_t memoryBytes, std::shared_ptr<void> keep) {
  if (info.width == 0 || info.elementSize == 0)
    return VGREResult::ERR_INVALID_VALUE;

  ArrayRecord array;
  array.info = info;
  // no more levels than halving the longest side gives
  size_t longest = std::max(info.width, std::max(info.height, info.depth));
  unsigned most = 1;
  while ((longest >>= 1) > 0) ++most;
  array.info.levels = info.mipmapped ? std::min(info.levels ? info.levels : most, most) : 1;

  auto times = [](size_t a, size_t b, size_t &out) { out = a * b; return b == 0 || out / b == a; };
  auto chain = std::make_shared<MipChain>();
  size_t layerBytes = 0;
  for (unsigned l = 0; l < array.info.levels; ++l) {
    MipLevel level;
    level.offset = layerBytes;
    level.width = std::max<size_t>(info.width >> l, 1);
    level.height = std::max<size_t>(info.height >> l, 1);
    level.depth = std::max<size_t>(info.depth >> l, 1);
    size_t bytes = 0;
    if (!times(level.width, level.height, bytes) || !times(bytes, level.depth, bytes) ||
        !times(bytes, info.elementSize, bytes) || layerBytes + bytes < layerBytes)
      return VGREResult::ERR_OUT_OF_MEMORY;
    layerBytes += bytes;
    chain->levels.push_back(level);
  }
  if (!times(layerBytes, std::max(info.layers, 1u), array.info.bytes))
    return VGREResult::ERR_OUT_OF_MEMORY;
  array.layerStride = layerBytes;
  array.chain = std::move(chain);

  array.storage = std::make_shared<ArrayStorage>();
  if (memory) {
    if (memoryBytes < array.info.bytes) return VGREResult::ERR_INVALID_VALUE;
    array.storage->data = static_cast<uint8_t *>(memory);
    array.storage->bytes = memoryBytes;
    array.storage->external = std::move(keep);
  } else {
    try {
      array.storage->owned.assign(array.info.bytes, 0);
    } catch (const std::exception &) {   // bad_alloc, length_error
      return VGREResult::ERR_OUT_OF_MEMORY;
    }
    array.storage->data = array.storage->owned.data();
    array.storage->bytes = array.info.bytes;
  }

  std::lock_guard<std::recursive_mutex> lock(mutex_);
  outId = nextTextureId_++;
  TextureObject tex = arrayTexture(array, desc);
  tex.id = outId;
  textures_[outId] = std::move(tex);
  VGRE_LOG_INFO("TextureManager",
                "Created array " + std::to_string(outId) + " (" + std::to_string(info.width) + "x" +
                    std::to_string(info.height) + "x" + std::to_string(info.depth) + ", " +
                    std::to_string(info.layers) + " layers, " + std::to_string(array.info.levels) + " levels, " +
                    std::to_string(array.info.bytes) + " bytes)");
  arrays_[outId] = std::move(array);
  return VGREResult::SUCCESS;
}

VGREResult TextureManager::arrayLevel(TextureId mipmapped, unsigned int level, TextureId &outId) {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  auto it = arrays_.find(mipmapped);
  if (it == arrays_.end() || !it->second.info.mipmapped || level >= it->second.info.levels)
    return VGREResult::ERR_INVALID_VALUE;
  it->second.levelArrays.resize(it->second.info.levels, 0);
  if (it->second.levelArrays[level]) {
    outId = it->second.levelArrays[level];
    return VGREResult::SUCCESS;
  }
  const ArrayRecord &whole = it->second;
  const MipLevel &at = whole.chain->levels[level];
  ArrayRecord array;
  array.info = whole.info;
  array.info.mipmapped = false;
  array.info.levels = 1;
  array.info.width = at.width;
  array.info.height = whole.info.height ? at.height : 0;
  array.info.depth = whole.info.depth ? at.depth : 0;
  array.info.bytes = at.width * at.height * at.depth * whole.info.elementSize * std::max(whole.info.layers, 1u);
  array.storage = whole.storage;
  array.offset = whole.offset + at.offset;
  array.layerStride = whole.layerStride;
  auto chain = std::make_shared<MipChain>();
  chain->levels.push_back(at);
  chain->levels[0].offset = 0;
  array.chain = std::move(chain);
  array.parent = mipmapped;

  outId = nextTextureId_++;
  TextureObject tex = arrayTexture(array, textures_.count(mipmapped) ? textures_.at(mipmapped).desc : TextureDescriptor{});
  tex.id = outId;
  textures_[outId] = std::move(tex);
  it->second.levelArrays[level] = outId;
  arrays_[outId] = std::move(array);
  return VGREResult::SUCCESS;
}

VGREResult TextureManager::createArrayTexture(TextureId &outId, TextureId arrayId, const TextureDescriptor &desc,
                                              const ResourceViewDescriptor *view) {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  auto it = arrays_.find(arrayId);
  if (it == arrays_.end()) return VGREResult::ERR_INVALID_VALUE;
  const ArrayRecord &array = it->second;
  TextureObject tex = arrayTexture(array, desc);
  if (view) {
    if (view->firstMipmapLevel > view->lastMipmapLevel || view->lastMipmapLevel >= array.info.levels ||
        view->firstLayer > view->lastLayer || view->lastLayer >= std::max(array.info.layers, 1u))
      return VGREResult::ERR_INVALID_VALUE;
    const MipLevel &first = array.chain->levels[view->firstMipmapLevel];
    tex.desc.elementType = view->format;
    tex.desc.normalizedRead = desc.normalizedRead;
    tex.elementSize = elementTypeBytes(view->format) * view->channels;
    tex.width = view->width ? view->width : first.width * array.info.elementSize / tex.elementSize;
    tex.height = view->height ? view->height : first.height;
    tex.depth = array.info.layers || !view->depth ? first.depth : view->depth;
    tex.layers = view->lastLayer - view->firstLayer + 1;
    tex.mips = view->lastMipmapLevel - view->firstMipmapLevel + 1;
    // the view's levels have to be the array's: every one within the bytes of its own
    auto chain = std::make_shared<MipChain>();
    for (unsigned l = 0; l < tex.mips; ++l) {
      const MipLevel &of = array.chain->levels[view->firstMipmapLevel + l];
      MipLevel level;
      level.offset = of.offset - first.offset;
      level.width = std::max<size_t>(tex.width >> l, 1);
      level.height = std::max<size_t>(tex.height >> l, 1);
      level.depth = std::max<size_t>(tex.depth >> l, 1);
      if (level.width * level.height * level.depth * tex.elementSize >
          of.width * of.height * of.depth * array.info.elementSize)
        return VGREResult::ERR_INVALID_VALUE;
      chain->levels.push_back(level);
    }
    tex.chain = tex.mips > 1 ? std::move(chain) : nullptr;
    tex.offsetInBytes += first.offset + view->firstLayer * array.layerStride;
  }
  outId = tex.id = nextTextureId_++;
  textures_[outId] = std::move(tex);
  return VGREResult::SUCCESS;
}

VGREResult TextureManager::createCudaArray(TextureId &outId, size_t width, size_t height, size_t elementSize,
                                           const TextureDescriptor &desc) {
  ArrayInfo info;
  info.width = width;
  info.height = height;
  info.elementSize = elementSize;
  info.elementType = desc.elementType;
  return createArray(outId, info, desc);
}

VGREResult TextureManager::createCudaArray3D(TextureId &outId, size_t width, size_t height, size_t depth,
                                             size_t elementSize, const TextureDescriptor &desc) {
  if (height == 0 || depth == 0) return VGREResult::ERR_INVALID_VALUE;
  ArrayInfo info;
  info.width = width;
  info.height = height;
  info.depth = depth;
  info.elementSize = elementSize;
  info.elementType = desc.elementType;
  return createArray(outId, info, desc);
}

VGREResult TextureManager::destroyCudaArray(TextureId id) {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  auto it = arrays_.find(id);
  // a level's array goes with its mipmapped array
  if (it == arrays_.end() || it->second.parent) return VGREResult::ERR_INVALID_VALUE;
  for (TextureId level : it->second.levelArrays) {
    arrays_.erase(level);
    textures_.erase(level);
  }
  arrays_.erase(id);
  textures_.erase(id);
  VGRE_LOG_DEBUG("TextureManager", "Destroyed array " + std::to_string(id));
  return VGREResult::SUCCESS;
}

const void *TextureManager::getCudaArrayData(TextureId id) const {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  auto it = arrays_.find(id);
  return it == arrays_.end() ? nullptr : it->second.storage->data + it->second.offset;
}
void *TextureManager::getCudaArrayData(TextureId id) {
  return const_cast<void *>(static_cast<const TextureManager *>(this)->getCudaArrayData(id));
}

bool TextureManager::getCudaArrayInfo(TextureId id, ArrayInfo &out) const {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  auto it = arrays_.find(id);
  if (it == arrays_.end()) return false;
  out = it->second.info;
  return true;
}

bool TextureManager::arrayRegion(TextureId id, size_t x, size_t y, size_t z, size_t width, size_t height, size_t depth,
                                 uint8_t *&data, size_t &pitch, size_t &slice,
                                 std::shared_ptr<const ArrayStorage> &storage, bool &known) const {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  auto it = arrays_.find(id);
  known = it != arrays_.end() && !it->second.info.mipmapped;
  if (!known) return false;
  const ArrayRecord &array = it->second;
  const size_t row = array.info.width * array.info.elementSize, rows = std::max<size_t>(array.info.height, 1);
  const size_t slices = array.info.layers ? array.info.layers : std::max<size_t>(array.info.depth, 1);
  auto fits = [](size_t at, size_t n, size_t of) { return at <= of && n <= of - at; };
  if (!fits(x, width, row) || !fits(y, height, rows) || !fits(z, depth, slices)) return false;
  pitch = row;
  slice = array.info.layers ? array.layerStride : row * rows;
  data = array.storage->data + array.offset + z * slice + y * pitch + x;
  storage = array.storage;
  return true;
}

void PitchedCopy::run() const {
  if (bytes() == 0) return;
  const auto span = [&](size_t pitch, size_t slice) { return (depth - 1) * slice + (height - 1) * pitch + width; };
  if (!srcStorage) residency::hostRange(src, span(srcPitch, srcSlice), false);
  if (!dstStorage) residency::hostRange(dst, span(dstPitch, dstSlice), true);
  size_t row = width, rows = height, slices = depth;
  if (row == srcPitch && row == dstPitch) { row *= rows; rows = 1; }
  if (rows == 1 && row == srcSlice && row == dstSlice) { row *= slices; slices = 1; }
  for (size_t z = 0; z < slices; ++z)
    for (size_t y = 0; y < rows; ++y)
      std::memcpy(dst + z * dstSlice + y * dstPitch, src + z * srcSlice + y * srcPitch, row);
}

} // namespace core
} // namespace vgre
