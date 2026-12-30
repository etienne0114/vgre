#include "vgre/core/texture_manager.h"
#include "vgre/xla/half.h"
#include "vgre/common/logger.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace vgre {
namespace core {

// Forward declaration (defined in texture_manager_lifecycle.cpp)
float cubicWeight(float x);

// The level a fetch at `lod` reads (between two: blend them), after the texture's bias,
// clamp and mip filter.
static float mipLevel(const TextureObject &tex, float lod) {
  lod = std::max(tex.desc.mipMin, std::min(lod + tex.desc.mipBias, tex.desc.mipMax));
  if (!tex.desc.mipLinear) lod = std::floor(lod + 0.5f);
  return std::max(0.0f, std::min(lod, static_cast<float>(tex.mips - 1)));
}


// ── 1D texture fetch (integer coordinate) ──────────────────────────────────
float TextureManager::tex1Dfetch(TextureId id, int x) const {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  auto it = textures_.find(id);
  if (it == textures_.end())
    return 0.0f;

  const auto &tex = it->second;
  double value =
      sampleTexel(tex, x, 0, 0);
  return static_cast<float>(value);
}

// ── 2D texture fetch (floating-point coordinates with interpolation) ──────
float TextureManager::tex2D(TextureId id, float x, float y) const {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  auto it = textures_.find(id);
  if (it == textures_.end())
    return 0.0f;

  const auto &tex = it->second;
  if (tex.mips > 1 && !tex.desc.plainMips()) return tex2DChan(id, x, y, 0);
  int w = static_cast<int>(tex.width);
  int h = static_cast<int>(tex.height);

  float sampleX = x;
  float sampleY = y;
  if (tex.desc.normalizedCoords) {
    sampleX *= static_cast<float>(w);
    sampleY *= static_cast<float>(h);
  }

  if (tex.desc.filterMode == TextureFilterMode::POINT) {
    // Nearest-neighbor sampling
    int ix = static_cast<int>(std::floor(sampleX));
    int iy = static_cast<int>(std::floor(sampleY));

    double value = sampleTexel(tex, ix, iy, 0);
    return static_cast<float>(value);
  }

  // Bilinear helper: bilinear sample at (bx, by) in texel space.
  auto bilinearSample = [&](float bx, float by) -> double {
    float fx = bx - 0.5f;
    float fy = by - 0.5f;
    int x0 = static_cast<int>(std::floor(fx));
    int y0 = static_cast<int>(std::floor(fy));
    float fracX = fx - static_cast<float>(x0);
    float fracY = fy - static_cast<float>(y0);
    double v00 = sampleTexel(tex, x0,     y0,     0);
    double v10 = sampleTexel(tex, x0 + 1, y0,     0);
    double v01 = sampleTexel(tex, x0,     y0 + 1, 0);
    double v11 = sampleTexel(tex, x0 + 1, y0 + 1, 0);
    double top = v00 * (1.0 - fracX) + v10 * fracX;
    double bot = v01 * (1.0 - fracX) + v11 * fracX;
    return top * (1.0 - fracY) + bot * fracY;
  };

  if (tex.desc.filterMode == TextureFilterMode::LINEAR) {
    return static_cast<float>(bilinearSample(sampleX, sampleY));
  }

  if (tex.desc.filterMode == TextureFilterMode::ANISOTROPIC ||
      (tex.desc.filterMode == TextureFilterMode::LINEAR &&
       tex.desc.maxAnisotropy > 1)) {
    // Anisotropic filtering via multi-sample line averaging.
    // Without per-pixel derivative information, we approximate by gathering
    // maxAnisotropy bilinear samples along both U and V axes and averaging them.
    // This reduces aliasing along surfaces viewed at a glancing angle.
    unsigned int N = std::max(1u, std::min(tex.desc.maxAnisotropy, 16u));
    if (N == 1) return static_cast<float>(bilinearSample(sampleX, sampleY));

    // Sample N points along X and N along Y, centred on (sampleX, sampleY).
    // Step is sub-texel: spacing = 1/(N) texels.
    double stepX = 1.0 / static_cast<double>(N);
    double stepY = 1.0 / static_cast<double>(N);

    double accumX = 0.0, accumY = 0.0;
    double startX = sampleX - 0.5 * stepX * static_cast<double>(N - 1);
    double startY = sampleY - 0.5 * stepY * static_cast<double>(N - 1);
    for (unsigned int i = 0; i < N; ++i) {
      accumX += bilinearSample(static_cast<float>(startX + stepX * i), sampleY);
      accumY += bilinearSample(sampleX, static_cast<float>(startY + stepY * i));
    }
    // Blend X-pass and Y-pass evenly.
    return static_cast<float>((accumX + accumY) / (2.0 * N));
  }

  // Bicubic (Catmull-Rom) interpolation - 16 samples (4x4 neighborhood)
  float fx = sampleX - 0.5f;
  float fy = sampleY - 0.5f;
  int x1 = static_cast<int>(std::floor(fx));
  int y1 = static_cast<int>(std::floor(fy));
  float fracX = fx - static_cast<float>(x1);
  float fracY = fy - static_cast<float>(y1);

  auto sample = [&](int sx, int sy) -> double {
    return sampleTexel(tex, sx, sy, 0);
  };

  // Sample 4x4 neighborhood and apply Catmull-Rom weights
  double result = 0.0;
  for (int dy = -1; dy <= 2; dy++) {
    double rowSum = 0.0;
    float wy = cubicWeight(fracY - static_cast<float>(dy));
    for (int dx = -1; dx <= 2; dx++) {
      float wx = cubicWeight(fracX - static_cast<float>(dx));
      rowSum += sample(x1 + dx, y1 + dy) * wx;
    }
    result += rowSum * wy;
  }

  return static_cast<float>(result);
}

// ── 2D texture fetch at explicit LOD (trilinear across mip levels) ──────────
float TextureManager::tex2DLod(TextureId id, float x, float y, float lod) const {
  std::lock_guard<std::recursive_mutex> lock(mutex_);

  auto texIt = textures_.find(id);
  if (texIt == textures_.end()) return 0.0f;
  const auto &tex = texIt->second;

  // Not a mipmapped texture — bilinear sample from base level (no unlock needed,
  // mutex_ is recursive).
  if (!tex.chain || tex.mips <= 1) {
    // Delegate to the regular tex2D logic inline (avoids re-locking the recursive mutex).
    int w = static_cast<int>(tex.width);
    int h = static_cast<int>(tex.height);
    float sx = tex.desc.normalizedCoords ? x * static_cast<float>(w) : x;
    float sy = tex.desc.normalizedCoords ? y * static_cast<float>(h) : y;
    float fx = sx - 0.5f, fy = sy - 0.5f;
    int x0 = static_cast<int>(std::floor(fx));
    int y0 = static_cast<int>(std::floor(fy));
    float fracX = fx - static_cast<float>(x0);
    float fracY = fy - static_cast<float>(y0);
    double v00 = sampleTexel(tex, x0,     y0,     0);
    double v10 = sampleTexel(tex, x0 + 1, y0,     0);
    double v01 = sampleTexel(tex, x0,     y0 + 1, 0);
    double v11 = sampleTexel(tex, x0 + 1, y0 + 1, 0);
    double top = v00 * (1.0 - fracX) + v10 * fracX;
    double bot = v01 * (1.0 - fracX) + v11 * fracX;
    return static_cast<float>(top * (1.0 - fracY) + bot * fracY);
  }

  // Clamp LOD to valid mip range.
  float clampedLod = mipLevel(tex, lod);
  int   level0     = static_cast<int>(std::floor(clampedLod));
  int   level1     = std::min(level0 + 1, static_cast<int>(tex.mips - 1));
  float blend      = clampedLod - static_cast<float>(level0);

  // Bilinear sample from a specific mip level.
  // Pixel coordinates (px, py) are in texel space of the BASE texture; they
  // are divided by 2^level to land in the correct level's texel space.
  auto sampleLevel = [&](int lvl, float bx, float by) -> double {
    size_t lw  = std::max<size_t>(1, tex.width  >> lvl);
    size_t lh  = std::max<size_t>(1, tex.height >> lvl);
    float  fx  = bx - 0.5f;
    float  fy  = by - 0.5f;
    int    x0l = static_cast<int>(std::floor(fx));
    int    y0l = static_cast<int>(std::floor(fy));
    float  frX = fx - static_cast<float>(x0l);
    float  frY = fy - static_cast<float>(y0l);

    const uint8_t *data = static_cast<const uint8_t *>(tex.data) + tex.offsetInBytes +
                          tex.chain->levels[static_cast<size_t>(lvl)].offset;

    auto readPx = [&](int px, int py) -> double {
      px = applyAddressMode(px, static_cast<int>(lw), tex.desc.address(0));
      py = applyAddressMode(py, static_cast<int>(lh), tex.desc.address(1));
      if (px < 0 || py < 0 ||
          static_cast<size_t>(px) >= lw || static_cast<size_t>(py) >= lh)
        return static_cast<double>(tex.desc.borderColor);
      return static_cast<float>(
          readChannel(tex, data + (static_cast<size_t>(py) * lw + static_cast<size_t>(px)) * tex.elementSize, 0));
    };

    double v00 = readPx(x0l,     y0l);
    double v10 = readPx(x0l + 1, y0l);
    double v01 = readPx(x0l,     y0l + 1);
    double v11 = readPx(x0l + 1, y0l + 1);
    double top = v00 * (1.0 - frX) + v10 * frX;
    double bot = v01 * (1.0 - frX) + v11 * frX;
    return top * (1.0 - frY) + bot * frY;
  };

  // Convert input (x,y) to texel coordinates for level0.
  // Normalized: multiply by level-0 dimensions.
  // Non-normalized: coords are in base-level texel space; scale by 1/2^level.
  float scale0 = static_cast<float>(1u << level0); // 2^level0
  float sx0 = tex.desc.normalizedCoords
                   ? x * static_cast<float>(std::max<size_t>(1, tex.width  >> level0))
                   : x / scale0;
  float sy0 = tex.desc.normalizedCoords
                   ? y * static_cast<float>(std::max<size_t>(1, tex.height >> level0))
                   : y / scale0;

  double s0 = sampleLevel(level0, sx0, sy0);

  if (blend < 1e-5f || level0 == level1)
    return static_cast<float>(s0);

  // Sample from the next finer mip level and blend (trilinear).
  float scale1 = static_cast<float>(1u << level1);
  float sx1 = tex.desc.normalizedCoords
                   ? x * static_cast<float>(std::max<size_t>(1, tex.width  >> level1))
                   : x / scale1;
  float sy1 = tex.desc.normalizedCoords
                   ? y * static_cast<float>(std::max<size_t>(1, tex.height >> level1))
                   : y / scale1;

  double s1 = sampleLevel(level1, sx1, sy1);
  return static_cast<float>(s0 * (1.0 - blend) + s1 * blend);
}

float TextureManager::tex1D(TextureId id, float x) const {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  auto it = textures_.find(id);
  if (it == textures_.end())
    return 0.0f;

  const auto &tex = it->second;
  if (tex.mips > 1 && !tex.desc.plainMips()) return tex1DChan(id, x, 0);
  int w = static_cast<int>(tex.width);

  if (tex.desc.normalizedCoords) {
    x *= static_cast<float>(w);
  }

  if (tex.desc.filterMode == TextureFilterMode::POINT) {
    int ix = static_cast<int>(std::floor(x));
    double value = sampleTexel(tex, ix, 0, 0);
    return static_cast<float>(value);
  }

  if (tex.desc.filterMode == TextureFilterMode::LINEAR) {
    // Linear interpolation
    float fx = x - 0.5f;
    int x0 = static_cast<int>(std::floor(fx));
    int x1 = x0 + 1;
    float fracX = fx - static_cast<float>(x0);

    auto sample = [&](int sx) -> double {
      return sampleTexel(tex, sx, 0, 0);
    };

    double v0 = sample(x0);
    double v1 = sample(x1);
    return static_cast<float>(v0 * (1.0 - fracX) + v1 * fracX);
  }

  // Cubic (Catmull-Rom) interpolation - 4 samples
  float fx = x - 0.5f;
  int x1 = static_cast<int>(std::floor(fx));
  int x0 = x1 - 1;
  int x2 = x1 + 1;
  int x3 = x1 + 2;
  float fracX = fx - static_cast<float>(x1);

  auto sample = [&](int sx) -> double {
    return sampleTexel(tex, sx, 0, 0);
  };

  // Apply Catmull-Rom weights
  double v0 = sample(x0) * cubicWeight(fracX + 1.0f);
  double v1 = sample(x1) * cubicWeight(fracX);
  double v2 = sample(x2) * cubicWeight(fracX - 1.0f);
  double v3 = sample(x3) * cubicWeight(fracX - 2.0f);

  return static_cast<float>(v0 + v1 + v2 + v3);
}

// ── Surface write ──────────────────────────────────────────────────────────
// ── SRGB gamma decode helper ──────────────────────────────────────────────────
// Converts a normalised [0,1] sRGB value to linear light per IEC 61966-2-1.
static double srgbToLinear(double v) {
  if (v <= 0.04045) return v / 12.92;
  return std::pow((v + 0.055) / 1.055, 2.4);
}

// ── Type-aware element read ───────────────────────────────────────────────────
// FP16 texels decode with the shared IEEE binary16 codec (zeros, subnormals,
// infinities and NaN included; the previous local decoder mapped exponent field 0
// and 31 as if they were normal, e.g. +0 to 2^-15).
static float halfToFloat(uint16_t h) { return vgre::xla::f16_to_f32(h); }

double TextureManager::readChannel(const TextureObject &tex, const uint8_t *elem, unsigned channel) {
  const size_t bytes = elementTypeBytes(tex.desc.elementType);
  if (channel && (channel + 1) * bytes > tex.elementSize) return 0.0;
  elem += channel * bytes;
  const bool srgb = tex.desc.srgbDecode && channel != 3;   // alpha is linear
  // an integer of largest value `most`: itself, or the number it stands for
  auto number = [&](double v, double most, bool isSigned) {
    if (srgb && !isSigned) v = srgbToLinear(v / most) * most;
    return tex.desc.normalizedRead ? std::max(v / most, -1.0) : v;
  };
  switch (tex.desc.elementType) {
  case TextureElementType::FLOAT32: { float v; std::memcpy(&v, elem, 4); return v; }
  case TextureElementType::FLOAT64: { double v; std::memcpy(&v, elem, 8); return v; }
  case TextureElementType::FP16:    { uint16_t v; std::memcpy(&v, elem, 2); return halfToFloat(v); }
  case TextureElementType::INT8:    { int8_t v; std::memcpy(&v, elem, 1); return number(v, 127.0, true); }
  case TextureElementType::INT16:   { int16_t v; std::memcpy(&v, elem, 2); return number(v, 32767.0, true); }
  case TextureElementType::INT32:   { int32_t v; std::memcpy(&v, elem, 4); return v; }
  case TextureElementType::UINT8:   return number(*elem, 255.0, false);
  case TextureElementType::UINT16:  { uint16_t v; std::memcpy(&v, elem, 2); return number(v, 65535.0, false); }
  case TextureElementType::UINT32:  { uint32_t v; std::memcpy(&v, elem, 4); return v; }
  }
  return 0.0;
}

double TextureManager::readElementValue(const TextureObject &tex, size_t linearIndex) const {
  return readChannel(tex, static_cast<const uint8_t *>(tex.data) + tex.offsetInBytes + linearIndex * tex.elementSize, 0);
}

double TextureManager::readElementAsDouble(TextureId id, int linearIndex) const {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  auto it = textures_.find(id);
  if (it == textures_.end()) return 0.0;

  const auto &tex = it->second;
  size_t totalElements = tex.width * tex.height * tex.depth;
  if (linearIndex < 0 || static_cast<size_t>(linearIndex) >= totalElements)
    return 0.0;

  if (!tex.data) return 0.0;

  return readElementValue(tex, static_cast<size_t>(linearIndex));
}

// ── Read element as float (no internal locking) ──────────────────────────────
float TextureManager::readElementAsFloat(const TextureObject &tex, size_t linearIndex) const {
  size_t totalElements = tex.width * tex.height * tex.depth;
  if (linearIndex >= totalElements)
    return 0.0f;

  if (!tex.data) return 0.0f;

  const uint8_t *base = static_cast<const uint8_t *>(tex.data);
  const uint8_t *elem = base + tex.offsetInBytes + linearIndex * tex.elementSize;

  switch (tex.desc.elementType) {
  case TextureElementType::FLOAT32:
    return *reinterpret_cast<const float *>(elem);
  case TextureElementType::FLOAT64:
    return static_cast<float>(*reinterpret_cast<const double *>(elem));
  case TextureElementType::FP16:
    return halfToFloat(*reinterpret_cast<const uint16_t *>(elem));
  case TextureElementType::INT8:
    return static_cast<float>(*reinterpret_cast<const int8_t *>(elem));
  case TextureElementType::INT16:
    return static_cast<float>(*reinterpret_cast<const int16_t *>(elem));
  case TextureElementType::INT32:
    return static_cast<float>(*reinterpret_cast<const int32_t *>(elem));
  case TextureElementType::UINT8:
    return static_cast<float>(*reinterpret_cast<const uint8_t *>(elem));
  case TextureElementType::UINT16:
    return static_cast<float>(*reinterpret_cast<const uint16_t *>(elem));
  case TextureElementType::UINT32:
    return static_cast<float>(*reinterpret_cast<const uint32_t *>(elem));
  }
  return 0.0f;
}

double TextureManager::sampleTexel(const TextureObject &tex, int x, int y, int z, int layer) const {
  if (tex.width == 0 || tex.height == 0 || tex.depth == 0)
    return tex.desc.borderColor;

  int rx = applyAddressMode(x, static_cast<int>(tex.width), tex.desc.address(0));
  int ry = applyAddressMode(y, static_cast<int>(tex.height), tex.desc.address(1));
  int rz = applyAddressMode(z, static_cast<int>(tex.depth), tex.desc.address(2));

  if (rx < 0 || ry < 0 || rz < 0)
    return tex.desc.borderColor;

  const size_t row = tex.rowBytes();
  return readChannel(tex, static_cast<const uint8_t *>(tex.data) + tex.offsetInBytes +
                              (layer > 0 ? static_cast<size_t>(layer) * tex.layerBytes() : 0) +
                              (static_cast<size_t>(rz) * tex.height + static_cast<size_t>(ry)) * row +
                              static_cast<size_t>(rx) * tex.elementSize, 0);
}

// ── getTextureInfo ────────────────────────────────────────────────────────────
bool TextureManager::snapshotTexture(TextureId id, TextureObject &obj, std::vector<uint8_t> &bytes) const {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  auto it = textures_.find(id);
  if (it == textures_.end() || !it->second.data) return false;
  const TextureObject tex = obj = it->second;
  // every layer (layered and cubemap textures keep them layer-major after the first)
  const size_t layers = std::max(1u, tex.layers), row = tex.width * tex.elementSize, rows = tex.height * tex.depth;
  const uint8_t *src = static_cast<const uint8_t *>(tex.data) + tex.offsetInBytes;
  if (tex.rowBytes() == row && tex.layerBytes() == row * rows) {
    bytes.assign(src, src + row * rows * layers);
  } else {
    bytes.resize(row * rows * layers);
    for (size_t l = 0; l < layers; ++l)
      for (size_t y = 0; y < rows; ++y)
        std::memcpy(bytes.data() + (l * rows + y) * row, src + l * tex.layerBytes() + y * tex.rowBytes(), row);
  }
  obj.rowPitch = obj.layerStride = 0;
  const TextureElementType type = tex.desc.elementType;
  if (tex.desc.normalizedRead && (type == TextureElementType::UINT8 || type == TextureElementType::INT8 ||
                                  type == TextureElementType::UINT16 || type == TextureElementType::INT16)) {
    const size_t channels = tex.elementSize / elementTypeBytes(type), n = bytes.size() / tex.elementSize;
    std::vector<uint8_t> numbers(n * channels * sizeof(float));
    for (size_t i = 0; i < n; ++i)
      for (size_t c = 0; c < channels; ++c) {
        const float v = static_cast<float>(readChannel(tex, bytes.data() + i * tex.elementSize, static_cast<unsigned>(c)));
        std::memcpy(numbers.data() + (i * channels + c) * sizeof(float), &v, sizeof v);
      }
    bytes = std::move(numbers);
    obj.elementSize = channels * sizeof(float);
    obj.desc.elementType = TextureElementType::FLOAT32;
    obj.desc.srgbDecode = false;
  }
  obj.desc.normalizedRead = false;
  return true;
}

bool TextureManager::snapshotMipChain(TextureId id, std::vector<uint8_t> &bytes,
                                      std::vector<size_t> &levelOffsets, size_t &layerStride) const {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  auto it = textures_.find(id);
  if (it == textures_.end() || !it->second.chain || !it->second.desc.plainMips()) return false;
  const TextureObject &tex = it->second;
  const uint8_t *src = static_cast<const uint8_t *>(tex.data) + tex.offsetInBytes;
  const MipLevel &last = tex.chain->levels.back();
  const size_t layer = last.offset + last.width * last.height * last.depth * tex.elementSize;
  bytes.assign(src, src + (std::max(tex.layers, 1u) - 1) * tex.layerBytes() + layer);
  levelOffsets.clear();
  for (const MipLevel &l : tex.chain->levels) levelOffsets.push_back(l.offset);
  layerStride = tex.layers > 1 ? tex.layerBytes() : 0;
  return true;
}

bool TextureManager::surfaceObject(SurfaceId id, SurfaceObject &obj) const {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  auto it = surfaces_.find(id);
  if (it == surfaces_.end()) return false;
  obj = it->second;
  return true;
}

bool TextureManager::getTextureInfo(TextureId id, TextureInfo &out) const {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  auto it = textures_.find(id);
  if (it == textures_.end()) return false;
  const auto &tex = it->second;
  out.width  = tex.width;
  out.height = (tex.height == 0) ? 1 : tex.height;
  out.depth  = (tex.depth  == 0) ? 1 : tex.depth;
  out.channels = std::max(1u, static_cast<unsigned>(tex.elementSize / elementTypeBytes(tex.desc.elementType)));
  out.normalized = tex.desc.normalizedCoords;
  out.layers = std::max(1u, tex.layers);
  out.levels = std::max(1u, tex.mips);
  out.maxAnisotropy = std::max(1u, tex.desc.maxAnisotropy);
  return true;
}

// ── Per-channel tex1D/2D/3D ──────────────────────────────────────────────────
float TextureManager::tex2DChan(TextureId id, float x, float y, unsigned channel) const {
  const float at[3] = {x, y, 0};
  double out[4];
  return channel < 4 && sample(id, 2, false, at, -1, 0.0f, false, out) ? static_cast<float>(out[channel]) : 0.0f;
}

float TextureManager::tex1DChan(TextureId id, float x, unsigned channel) const {
  const float at[3] = {x, 0, 0};
  double out[4];
  return channel < 4 && sample(id, 1, false, at, -1, 0.0f, false, out) ? static_cast<float>(out[channel]) : 0.0f;
}

float TextureManager::tex3DChan(TextureId id, float x, float y, float z,
                                 unsigned channel) const {
  const float at[3] = {x, y, z};
  double out[4];
  return channel < 4 && sample(id, 3, false, at, -1, 0.0f, false, out) ? static_cast<float>(out[channel]) : 0.0f;
}

// ── Layered (array) fetch ────────────────────────────────────────────────────
// The backing data is layer-major: layer × height × width. The layer index is
// exact (clamped to [0,layers)); x/y are addressed + filtered within the layer.

// Sample layer `layer` at pixel-space (sx,sy) with the texture's filter/address
// modes. Shared by tex2DLayered and texCubemap.
float TextureManager::sampleLayer2D(const TextureObject &tex, float sx, float sy, int layer) const {
  const int L = tex.layers > 0 ? static_cast<int>(tex.layers) : 1;
  if (layer < 0) layer = 0; else if (layer >= L) layer = L - 1;
  auto texel = [&](int ix, int iy) -> float { return static_cast<float>(sampleTexel(tex, ix, iy, 0, layer)); };
  if (tex.desc.filterMode == TextureFilterMode::POINT)
    return texel(static_cast<int>(std::floor(sx)), static_cast<int>(std::floor(sy)));
  float fx = sx - 0.5f, fy = sy - 0.5f;
  int x0 = static_cast<int>(std::floor(fx)), y0 = static_cast<int>(std::floor(fy));
  float frX = fx - static_cast<float>(x0), frY = fy - static_cast<float>(y0);
  float top = texel(x0, y0) * (1.0f - frX) + texel(x0 + 1, y0) * frX;
  float bot = texel(x0, y0 + 1) * (1.0f - frX) + texel(x0 + 1, y0 + 1) * frX;
  return top * (1.0f - frY) + bot * frY;
}

float TextureManager::tex2DLayered(TextureId id, float x, float y, int layer) const {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  auto it = textures_.find(id);
  if (it == textures_.end()) return 0.0f;
  const auto &tex = it->second;
  if (tex.mips > 1 && !tex.desc.plainMips()) {
    const float at[3] = {x, y, 0};
    double out[4];
    return sample(id, 2, false, at, std::max(layer, 0), 0.0f, false, out) ? static_cast<float>(out[0]) : 0.0f;
  }
  float sx = tex.desc.normalizedCoords ? x * static_cast<float>(tex.width)  : x;
  float sy = tex.desc.normalizedCoords ? y * static_cast<float>(tex.height) : y;
  return sampleLayer2D(tex, sx, sy, layer);
}

// The direction (x,y,z)'s major axis picks a cube face (0..5: +X,-X,+Y,-Y,+Z,-Z);
// the other two components give the face-local [0,1] coords (standard OpenGL/D3D cube
// mapping). Returns false for a zero direction. Shared by cubemap + cubemap-array.
namespace {
bool cubeFaceCoords(float x, float y, float z, int &face, float &s, float &t) {
  const float ax = std::fabs(x), ay = std::fabs(y), az = std::fabs(z);
  float uc, vc, ma;
  if (ax >= ay && ax >= az) {                 // major axis X
    ma = ax; if (x >= 0.0f) { face = 0; uc = -z; vc = -y; } else { face = 1; uc = z;  vc = -y; }
  } else if (ay >= az) {                       // major axis Y
    ma = ay; if (y >= 0.0f) { face = 2; uc = x;  vc = z;  } else { face = 3; uc = x;  vc = -z; }
  } else {                                      // major axis Z
    ma = az; if (z >= 0.0f) { face = 4; uc = x;  vc = -y; } else { face = 5; uc = -x; vc = -y; }
  }
  if (ma == 0.0f) return false;
  s = 0.5f * (uc / ma + 1.0f);
  t = 0.5f * (vc / ma + 1.0f);
  return true;
}
}  // namespace

// Cubemap: faces stored as layers 0..5, sampled at the face-local coords.
float TextureManager::texCubemap(TextureId id, float x, float y, float z) const {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  auto it = textures_.find(id);
  if (it == textures_.end()) return 0.0f;
  const auto &tex = it->second;
  int face; float s, t;
  if (!cubeFaceCoords(x, y, z, face, s, t)) return tex.desc.borderColor;
  return sampleLayer2D(tex, s * static_cast<float>(tex.width), t * static_cast<float>(tex.height), face);
}

// Cubemap array: cube `arrayLayer`'s face lives at layer arrayLayer*6 + face.
float TextureManager::texCubemapLayered(TextureId id, float x, float y, float z, int arrayLayer) const {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  auto it = textures_.find(id);
  if (it == textures_.end()) return 0.0f;
  const auto &tex = it->second;
  int face; float s, t;
  if (!cubeFaceCoords(x, y, z, face, s, t)) return tex.desc.borderColor;
  return sampleLayer2D(tex, s * static_cast<float>(tex.width), t * static_cast<float>(tex.height),
                       arrayLayer * 6 + face);
}

// Layered + explicit LOD: trilinear across the two nearest mip levels of `layer`.
// Non-mipmapped layered textures clamp to the base level (correct CUDA behavior).
float TextureManager::tex2DLayeredLod(TextureId id, float x, float y, int layer, float lod) const {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  auto it = textures_.find(id);
  if (it == textures_.end()) return 0.0f;
  const auto &tex = it->second;
  const int W = static_cast<int>(tex.width), H = static_cast<int>(tex.height);
  const float nx = tex.desc.normalizedCoords ? x : x / static_cast<float>(W);   // → [0,1]
  const float ny = tex.desc.normalizedCoords ? y : y / static_cast<float>(H);
  if (!tex.chain || tex.mips <= 1) {                                            // base level only
    return sampleLayer2D(tex, nx * static_cast<float>(W), ny * static_cast<float>(H), layer);
  }
  const int nL = static_cast<int>(tex.mips);
  const float clod = mipLevel(tex, lod);
  const int l0 = static_cast<int>(std::floor(clod)), l1 = std::min(l0 + 1, nL - 1);
  const float blend = clod - static_cast<float>(l0);
  int lay = layer; if (lay < 0) lay = 0; else if (lay >= static_cast<int>(tex.layers)) lay = static_cast<int>(tex.layers) - 1;
  auto sampleLvl = [&](int L) -> float {
    TextureObject v = tex;                              // inherit desc / dtype / addressing
    v.offsetInBytes += static_cast<size_t>(lay) * tex.layerBytes() + tex.chain->levels[static_cast<size_t>(L)].offset;
    v.layerStride = 0;
    v.width = std::max(1, W >> L); v.height = std::max(1, H >> L);
    v.layers = 1; v.depth = 1; v.mips = 1;
    return sampleLayer2D(v, nx * static_cast<float>(v.width), ny * static_cast<float>(v.height), 0);
  };
  return sampleLvl(l0) * (1.0f - blend) + sampleLvl(l1) * blend;
}

float TextureManager::tex1DLayered(TextureId id, float x, int layer) const {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  auto it = textures_.find(id);
  if (it == textures_.end()) return 0.0f;
  const auto &tex = it->second;
  const float sx = tex.desc.normalizedCoords ? x * static_cast<float>(tex.width) : x;
  const int L = tex.layers > 0 ? static_cast<int>(tex.layers) : 1;
  layer = std::min(std::max(layer, 0), L - 1);
  auto texel = [&](int ix) { return static_cast<float>(sampleTexel(tex, ix, 0, 0, layer)); };
  if (tex.desc.filterMode == TextureFilterMode::POINT) return texel(static_cast<int>(std::floor(sx)));
  // along x only: a row blended in with weight 0 would turn an infinite texel into a NaN
  const float fx = sx - 0.5f;
  const int x0 = static_cast<int>(std::floor(fx));
  const float frX = fx - static_cast<float>(x0);
  return texel(x0) * (1.0f - frX) + texel(x0 + 1) * frX;
}

bool TextureManager::sample(TextureId id, int dims, bool cube, const float *xyz, int layer, float lod,
                            bool integerCoords, double out[4]) const {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  for (int c = 0; c < 4; ++c) out[c] = 0;
  const auto it = textures_.find(id);
  if (it == textures_.end()) return false;
  const TextureObject &tex = it->second;
  const unsigned channels = std::min(4u, std::max(1u, static_cast<unsigned>(tex.elementSize / elementTypeBytes(tex.desc.elementType))));
  float at[3] = {0, 0, 0};
  bool unit = tex.desc.normalizedCoords;                       // coordinates in [0, 1)
  if (cube) {
    int face = 0;
    if (!cubeFaceCoords(xyz[0], xyz[1], xyz[2], face, at[0], at[1])) {
      for (unsigned c = 0; c < channels; ++c) out[c] = tex.desc.border(c);
      return true;
    }
    layer = std::max(layer, 0) * 6 + face;
    unit = true;
    dims = 2;
  } else for (int i = 0; i < dims; ++i) at[i] = xyz[i];
  const size_t base[3] = {std::max<size_t>(tex.width, 1), std::max<size_t>(tex.height, 1), std::max<size_t>(tex.depth, 1)};
  if (layer >= 0) layer = std::min(layer, static_cast<int>(std::max(1u, tex.layers)) - 1);

  // One level: where its texels are, and the filter over its dimensions.
  auto level = [&](unsigned l, double *to) {
    size_t size[3] = {base[0], base[1], base[2]};
    const uint8_t *data = static_cast<const uint8_t *>(tex.data) + tex.offsetInBytes +
                          (layer > 0 ? static_cast<size_t>(layer) * tex.layerBytes() : 0) + (l ? tex.chain->levels[l].offset : 0);
    for (int d = 0; d < 3; ++d) size[d] = std::max<size_t>(size[d] >> l, 1);
    const size_t row = l ? size[0] * tex.elementSize : tex.rowBytes();
    int lo[3] = {0, 0, 0};
    float part[3] = {0, 0, 0};
    const bool linear = !integerCoords && tex.desc.filterMode != TextureFilterMode::POINT;
    for (int d = 0; d < dims; ++d) {
      float p = at[d];
      if (!integerCoords) p = unit ? p * static_cast<float>(size[d]) : l ? p * static_cast<float>(size[d]) / static_cast<float>(base[d]) : p;
      if (linear) p -= 0.5f;
      lo[d] = static_cast<int>(std::floor(p));
      if (linear) part[d] = p - static_cast<float>(lo[d]);
    }
    auto texel = [&](int dx, int dy, int dz, unsigned c) -> double {
      const int x = applyAddressMode(lo[0] + dx, static_cast<int>(size[0]), tex.desc.address(0));
      const int y = dims > 1 ? applyAddressMode(lo[1] + dy, static_cast<int>(size[1]), tex.desc.address(1)) : 0;
      const int z = dims > 2 ? applyAddressMode(lo[2] + dz, static_cast<int>(size[2]), tex.desc.address(2)) : 0;
      if (x < 0 || y < 0 || z < 0) return tex.desc.border(c);
      return readChannel(tex, data + (static_cast<size_t>(z) * size[1] + static_cast<size_t>(y)) * row + static_cast<size_t>(x) * tex.elementSize, c);
    };
    for (unsigned c = 0; c < channels; ++c) {
      if (!linear) { to[c] = texel(0, 0, 0, c); continue; }
      auto along = [&](int dy, int dz) {
        return static_cast<float>(texel(0, dy, dz, c)) * (1.0f - part[0]) + static_cast<float>(texel(1, dy, dz, c)) * part[0];
      };
      auto plane = [&](int dz) { return dims > 1 ? along(0, dz) * (1.0f - part[1]) + along(1, dz) * part[1] : along(0, dz); };
      to[c] = dims > 2 ? plane(0) * (1.0f - part[2]) + plane(1) * part[2] : plane(0);
    }
  };
  lod = tex.mips > 1 && tex.chain ? mipLevel(tex, lod) : 0.0f;
  const unsigned l0 = static_cast<unsigned>(lod);
  const float blend = lod - static_cast<float>(l0);
  level(l0, out);
  if (blend > 0.0f) {
    double next[4] = {0, 0, 0, 0};
    level(std::min(l0 + 1, tex.mips - 1), next);
    for (int c = 0; c < 4; ++c) out[c] = static_cast<float>(out[c]) * (1.0f - blend) + static_cast<float>(next[c]) * blend;
  }
  return true;
}

bool TextureManager::gather(TextureId id, bool cube, const float *xyz, int layer, unsigned channel, double out[4]) const {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  const auto it = textures_.find(id);
  if (it == textures_.end()) return false;
  const TextureObject &tex = it->second;
  float x = xyz[0], y = xyz[1];
  if (cube) {
    int face = 0;
    if (!cubeFaceCoords(xyz[0], xyz[1], xyz[2], face, x, y)) {
      for (int i = 0; i < 4; ++i) out[i] = tex.desc.border(channel);
      return true;
    }
    layer = std::max(layer, 0) * 6 + face;
  }
  layer = std::max(0, std::min(layer, static_cast<int>(std::max(1u, tex.layers)) - 1));
  const bool unit = cube || tex.desc.normalizedCoords;
  const int w = static_cast<int>(tex.width), h = static_cast<int>(std::max<size_t>(tex.height, 1));
  const float sx = (unit ? x * static_cast<float>(w) : x) - 0.5f, sy = (unit ? y * static_cast<float>(h) : y) - 0.5f;
  const int x0 = static_cast<int>(std::floor(sx)), y0 = static_cast<int>(std::floor(sy));
  const uint8_t *data = static_cast<const uint8_t *>(tex.data) + tex.offsetInBytes + static_cast<size_t>(layer) * tex.layerBytes();
  static const int kOrder[4][2] = {{0, 1}, {1, 1}, {1, 0}, {0, 0}};
  for (int i = 0; i < 4; ++i) {
    const int px = applyAddressMode(x0 + kOrder[i][0], w, tex.desc.address(0));
    const int py = applyAddressMode(y0 + kOrder[i][1], h, tex.desc.address(1));
    out[i] = px < 0 || py < 0 ? tex.desc.border(channel)
                              : readChannel(tex, data + static_cast<size_t>(py) * tex.rowBytes() + static_cast<size_t>(px) * tex.elementSize, channel);
  }
  return true;
}

} // namespace core
} // namespace vgre
