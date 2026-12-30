#ifndef VGRE_CORE_TEXTURE_MANAGER_H
#define VGRE_CORE_TEXTURE_MANAGER_H

#include "vgre/common/error_codes.h"
#include "vgre/common/types.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace vgre {
namespace core {

// ── Texture addressing and filter modes ────────────────────────────────────
enum class TextureAddressMode : uint8_t { CLAMP, WRAP, MIRROR, BORDER };

enum class TextureFilterMode : uint8_t { POINT, LINEAR, CUBIC, ANISOTROPIC };

// ── Texture element types ──────────────────────────────────────────────────
enum class TextureElementType : uint8_t {
  FLOAT32,
  FLOAT64,
  FP16,
  INT8,
  INT16,
  INT32,
  UINT8,
  UINT16,
  UINT32
};

// ── Texture descriptor ─────────────────────────────────────────────────────
struct TextureDescriptor {
  TextureAddressMode addressMode = TextureAddressMode::CLAMP;
  TextureFilterMode filterMode = TextureFilterMode::POINT;
  TextureElementType elementType = TextureElementType::FLOAT32;
  bool normalizedCoords = false;
  float borderColor = 0.0f;
  // Anisotropic filtering: 1 = disabled; 2–16 = max anisotropy ratio.
  // Effective when filterMode == ANISOTROPIC (or LINEAR with maxAnisotropy > 1).
  unsigned int maxAnisotropy = 1;
  // SRGB gamma decoding: when true, UINT8/UINT16 texels are decoded from
  // sRGB (gamma ≈ 2.2) to linear light before filtering (CU_TRSF_SRGB).
  bool srgbDecode = false;
};

// ── Resource view descriptor ───────────────────────────────────────────────
struct ResourceViewDescriptor {
  TextureElementType format;
  size_t width;
  size_t height;
  size_t depth;
  size_t offsetInBytes = 0;
  unsigned int firstMipmapLevel = 0;
  unsigned int lastMipmapLevel = 0;
  unsigned int firstLayer = 0;
  unsigned int lastLayer = 0;
};

// ── Texture object ─────────────────────────────────────────────────────────
using TextureId = uint64_t;

struct TextureObject {
  TextureId id = 0;
  const void *data = nullptr; // Pointer to underlying memory
  size_t offsetInBytes = 0;   // Offset into data for views
  size_t width = 0;           // Width in elements
  size_t height = 0;          // Height in elements (1 for 1D textures)
  size_t depth = 0;           // Depth in elements (1 for 1D/2D textures)
  size_t elementSize = 0;     // Size per element in bytes
  unsigned int layers = 1;    // Number of layers for array textures
  unsigned int mips = 1;      // Number of mipmap levels
  TextureDescriptor desc;
};

// ── Surface object ─────────────────────────────────────────────────────────
using SurfaceId = uint64_t;

struct SurfaceObject {
  SurfaceId id = 0;
  void *data = nullptr; // Writable memory
  size_t width = 0;
  size_t height = 0;
  size_t elementSize = 0;
  TextureElementType elementType = TextureElementType::FLOAT32;
};

// ── Texture Manager ────────────────────────────────────────────────────────
// Provides CUDA-compatible texture/surface memory APIs with CPU-side
// bilinear interpolation and configurable addressing modes.
class TextureManager {
public:
  TextureManager();
  ~TextureManager();

  // ── Texture object lifecycle ─────────────────────────────────────────────
  VGREResult createTexture(TextureId &outId, const void *data, size_t width,
                           size_t height, size_t elementSize,
                           const TextureDescriptor &desc,
                           unsigned int layers = 1);

  // Create a view of an existing texture with a different format/size/offset
  VGREResult createTextureView(TextureId &outId, TextureId baseTextureId,
                               const ResourceViewDescriptor &viewDesc,
                               const TextureDescriptor &texDesc);

  VGREResult destroyTexture(TextureId id);

  // ── Surface object lifecycle ─────────────────────────────────────────────
  VGREResult createSurface(SurfaceId &outId, void *data, size_t width,
                           size_t height, size_t elementSize,
                           TextureElementType elementType = TextureElementType::FLOAT32);
  VGREResult destroySurface(SurfaceId id);

  // ── Texture fetch operations ─────────────────────────────────────────────
  // 1D integer-coordinate fetch (like tex1Dfetch)
  float tex1Dfetch(TextureId id, int x) const;

  // 1D texture fetch with optional interpolation (like tex1D)
  float tex1D(TextureId id, float x) const;

  // 2D floating-point fetch with optional interpolation (like tex2D)
  float tex2D(TextureId id, float x, float y) const;

  // 2D fetch at an explicit LOD (mip level) with trilinear blending.
  // lod=0.0 samples the base level; lod=1.0 samples level 1; fractional
  // values blend between adjacent levels (trilinear filtering).
  // Falls back to bilinear on level 0 when the texture is not mipmapped.
  // Only float32 mip data is supported (matches generateMipmaps()).
  float tex2DLod(TextureId id, float x, float y, float lod) const;

  // 3D floating-point fetch with optional trilinear interpolation (like tex3D)
  float tex3D(TextureId id, float x, float y, float z) const;

  // ── Type-aware fetch operations ───────────────────────────────────────────
  // Read a single element as double (supports all element types)
  double readElementAsDouble(TextureId id, int linearIndex) const;
  
  // Read a single element as float from the raw data pointer based on its descriptor type
  float readElementAsFloat(const TextureObject &tex, size_t linearIndex) const;

  // ── Surface write operations ─────────────────────────────────────────────
  VGREResult surf2Dwrite(SurfaceId id, float value, int x, int y);
  VGREResult surf2Dread(SurfaceId id, float &value, int x, int y) const;

  // ── Queries ──────────────────────────────────────────────────────────────
  size_t getTextureCount() const;
  size_t getSurfaceCount() const;

  // Returns dimensions and channel count for PTX txq instructions.
  // channels = elementSize / base-type-size for packed vector textures (e.g. float4 → 4).
  struct TextureInfo {
    size_t   width    = 0;
    size_t   height   = 0;
    size_t   depth    = 0;
    unsigned channels = 1; // 1 for scalar; 2/3/4 for packed float2/float3/float4
    bool     normalized = false; // coordinates in [0, 1)
  };
  bool getTextureInfo(TextureId id, TextureInfo &out) const;

  // What a PTX `tex` instruction reads: every channel at once, for any element type,
  // with the texture's filter in all its dimensions. `dims` coordinates (3, a direction,
  // for a cubemap); layer < 0: not a layered texture; lod 0: the base level;
  // integerCoords: texel indices, never filtered. Missing channels are 0. False for an
  // unknown texture.
  bool sample(TextureId id, int dims, bool cube, const float *xyz, int layer, float lod,
              bool integerCoords, double out[4]) const;
  // `tld4`: channel `channel` of the four texels a bilinear fetch at (x, y) would blend,
  // in the hardware's order: (0,1), (1,1), (1,0), (0,0).
  bool gather(TextureId id, float x, float y, unsigned channel, double out[4]) const;

  // Per-channel 2D/1D/3D fetch for PTX tex.*.v2/v4 instructions.
  // channel is zero-based; one the texture does not have reads 0.
  float tex2DChan(TextureId id, float x, float y, unsigned channel) const;
  float tex1DChan(TextureId id, float x, unsigned channel) const;
  float tex3DChan(TextureId id, float x, float y, float z, unsigned channel) const;

  // Layered (array) texture fetch: sample layer `layer` (clamped to [0,layers)) at
  // the given coords. The backing data is laid out layer-major (layer × H × W).
  // Interpolation/addressing apply within a layer; the layer index is exact.
  float tex1DLayered(TextureId id, float x, int layer) const;
  float tex2DLayered(TextureId id, float x, float y, int layer) const;

  // Cubemap fetch: `x,y,z` is a direction vector. The major axis selects one of the
  // six faces (stored as layers 0..5: +X,-X,+Y,-Y,+Z,-Z), and the other two
  // components give the face-local coords. Bilinear within the face.
  float texCubemap(TextureId id, float x, float y, float z) const;

  // Cubemap-array fetch: cube `arrayLayer`'s face is stored as layer arrayLayer*6+face
  // (so an A-cube array is A*6 layers). Same direction→face mapping as texCubemap.
  float texCubemapLayered(TextureId id, float x, float y, float z, int arrayLayer) const;

  // ── 3D Texture creation (explicit depth) ─────────────────────────────────
  VGREResult createTexture3D(TextureId &outId, const void *data,
                             size_t width, size_t height, size_t depth,
                             size_t elementSize, const TextureDescriptor &desc);

  // ── cudaArray lifecycle (owns backing memory) ────────────────────────────
  // Allocates a managed memory block and wraps it as a texture for sampling.
  VGREResult createCudaArray(TextureId &outId, size_t width, size_t height,
                             size_t elementSize, const TextureDescriptor &desc);
  VGREResult createCudaArray3D(TextureId &outId, size_t width, size_t height,
                               size_t depth, size_t elementSize,
                               const TextureDescriptor &desc);
  VGREResult destroyCudaArray(TextureId id);
  // Returns raw pointer to the cudaArray's owned backing memory for memcpy.
  void *getCudaArrayData(TextureId id);
  const void *getCudaArrayData(TextureId id) const;

  // ── cudaArrayGetInfo support ─────────────────────────────────────────────
  struct ArrayInfo {
    size_t width       = 0;
    size_t height      = 0;
    size_t depth       = 0;
    size_t elementSize = 0;
    TextureElementType elementType = TextureElementType::FLOAT32;
  };
  // Returns false if id is not a valid cudaArray.
  bool getCudaArrayInfo(TextureId id, ArrayInfo &out) const;

  // ── Mipmapped array (cudaMipmappedArray) ────────────────────────────────
  // Allocates a full mip chain for a 2D float32 texture.
  // mipLevels == 0 means auto-generate: floor(log2(max(width, height))) + 1.
  // Level 0 is the full-resolution base; each subsequent level is halved.
  // The mip chain is stored contiguously in ownedArrays_; level offsets are
  // stored in mipmapLevelOffsets_ for fast access.
  // Sampling via tex2D() uses mip level 0 (CUDA default when no LOD is given).
  // Use tex2DLod() to sample a specific mip level with trilinear blending.
  VGREResult createMipmappedArray(TextureId &outId, size_t width, size_t height,
                                  size_t elementSize, unsigned int mipLevels,
                                  const TextureDescriptor &desc);

  // Generate mip levels from level 0 data (box filter, power-of-2 downscale).
  // Must be called after filling level 0 via getCudaArrayData() + memcpy.
  VGREResult generateMipmaps(TextureId id);

  // Returns a pointer to the start of a specific mip level's data.
  void *getMipmapLevelData(TextureId id, unsigned int level);
  const void *getMipmapLevelData(TextureId id, unsigned int level) const;

  // ── Mipmapped LAYERED array (cudaArrayLayered | cudaArrayMipmapped) ──────
  // `layers` layers, each a full `mipLevels` mip chain (layer-major: layer L is a
  // contiguous chain, level offsets shared across layers). Fill a (layer,level)
  // face via getMipmappedLayeredLevelData, then sample with tex2DLayeredLod.
  VGREResult createMipmappedLayeredArray(TextureId &outId, size_t width, size_t height,
                                         size_t elementSize, unsigned int mipLevels,
                                         unsigned int layers, const TextureDescriptor &desc);
  void *getMipmappedLayeredLevelData(TextureId id, unsigned int layer, unsigned int level);

  // Sample layer `layer` at explicit LOD `lod` (trilinear across the two nearest mip
  // levels of that layer). Non-mipmapped textures clamp to the base level.
  float tex2DLayeredLod(TextureId id, float x, float y, int layer, float lod) const;

  // A consistent copy of a texture's descriptor and its texels (width·height·depth
  // elements of elementSize bytes from data + offsetInBytes), for a backend that
  // samples it elsewhere (the Vulkan tier uploads the bytes). False if unknown or empty.
  bool snapshotTexture(TextureId id, TextureObject &obj, std::vector<uint8_t> &bytes) const;
  // A mipmapped texture's whole mip chain (every layer's), its level byte offsets and
  // (layered) per-layer byte stride; false if `id` has no mip chain.
  bool snapshotMipChain(TextureId id, std::vector<uint8_t> &bytes, std::vector<size_t> &levelOffsets,
                        size_t &layerStride) const;
  // A surface's descriptor (its data pointer is the writable memory); false if unknown.
  bool surfaceObject(SurfaceId id, SurfaceObject &obj) const;

  // ── Singleton ────────────────────────────────────────────────────────────
  static TextureManager &instance();

private:
  // Address mode helper: translates coordinates based on addressing mode
  int applyAddressMode(int coord, int size, TextureAddressMode mode) const;

  std::unordered_map<TextureId, TextureObject> textures_;
  std::unordered_map<SurfaceId, SurfaceObject> surfaces_;
  // Backing memory owned by cudaArray / mipmapped-array lifecycle
  std::unordered_map<TextureId, std::vector<uint8_t>> ownedArrays_;
  // Per-texture mip-level byte offsets within ownedArrays_ (index 0 = base).
  std::unordered_map<TextureId, std::vector<size_t>> mipmapLevelOffsets_;
  // Per-texture byte stride between layers of a mipmapped LAYERED array.
  std::unordered_map<TextureId, size_t> mipmapLayerStride_;
  mutable std::recursive_mutex mutex_;
  TextureId nextTextureId_ = 1;
  SurfaceId nextSurfaceId_ = 1;

  // ── Helpers ─────────────────────────────────────────────────────────────
  double readElementValue(const TextureObject &tex,
                          size_t linearIndex) const;
  double sampleTexel(const TextureObject &tex, int x, int y, int z) const;
  // Channel `channel` of an element, 0 past its last one.
  double readChannel(const TextureObject &tex, size_t linearIndex, unsigned channel) const;
  // Bilinear/point sample of layer `layer` at pixel-space (sx,sy). Shared by the
  // layered and cubemap fetches (the backing data is layer-major, layer × H × W).
  float  sampleLayer2D(const TextureObject &tex, float sx, float sy, int layer) const;
};

} // namespace core
} // namespace vgre

#endif // VGRE_CORE_TEXTURE_MANAGER_H
