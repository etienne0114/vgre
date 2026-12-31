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

inline size_t elementTypeBytes(TextureElementType t) {
  switch (t) {
  case TextureElementType::FLOAT64: return 8;
  case TextureElementType::FP16: case TextureElementType::INT16: case TextureElementType::UINT16: return 2;
  case TextureElementType::INT8: case TextureElementType::UINT8: return 1;
  default: return 4;
  }
}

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
  // 8- and 16-bit integers read as numbers in [0, 1] or [-1, 1] (cudaReadModeNormalizedFloat).
  bool normalizedRead = false;

  // addressMode and borderColor hold for every dimension and channel, unless these say
  // otherwise: the modes of y and z, the border of channels 1 to 3.
  bool perDimension = false;
  TextureAddressMode addressYZ[2] = {TextureAddressMode::CLAMP, TextureAddressMode::CLAMP};
  bool perChannelBorder = false;
  float borderRest[3] = {0.0f, 0.0f, 0.0f};

  // Mipmapped textures: the level read is the one asked for plus the bias, within the
  // clamp; between two levels it blends them (LINEAR) or takes the nearer one (POINT).
  bool mipLinear = true;
  float mipBias = 0.0f;
  float mipMin = 0.0f;
  float mipMax = 1.0e30f;

  TextureAddressMode address(int dim) const {
    return dim > 0 && perDimension ? addressYZ[dim - 1] : addressMode;
  }
  float border(unsigned channel) const {
    return channel > 0 && channel < 4 && perChannelBorder ? borderRest[channel - 1] : borderColor;
  }
  // One address mode for all dimensions and one border for all channels.
  bool uniform() const {
    return (!perDimension || (addressYZ[0] == addressMode && addressYZ[1] == addressMode)) &&
           (!perChannelBorder || (borderRest[0] == borderColor && borderRest[1] == borderColor && borderRest[2] == borderColor));
  }
  bool plainMips() const { return mipLinear && mipBias == 0.0f && mipMin <= 0.0f && mipMax >= 1.0e6f; }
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
  unsigned int channels = 1;
};

// ── Arrays (cudaArray_t, cudaMipmappedArray_t) ─────────────────────────────
// The bytes behind an array: its own, or part of memory imported from elsewhere. Mip
// levels, texture objects and copies in flight share them.
struct ArrayStorage {
  std::vector<uint8_t> owned;
  uint8_t *data = nullptr;
  size_t bytes = 0;
  std::shared_ptr<void> external;   // keeps imported memory mapped
};

struct MipLevel {
  size_t offset = 0;                // from the first byte of the layer
  size_t width = 0, height = 0, depth = 0;
};
struct MipChain {
  std::vector<MipLevel> levels;     // levels[0].offset is 0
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
  size_t rowPitch = 0;        // Bytes from row to row (0: rows are adjacent)
  size_t layerStride = 0;     // Bytes from layer to layer (0: layers are adjacent)
  std::shared_ptr<const MipChain> chain;        // where the levels are, if there are several
  std::shared_ptr<const ArrayStorage> storage;  // a texture over an array keeps its bytes

  size_t rowBytes() const { return rowPitch ? rowPitch : width * elementSize; }
  size_t layerBytes() const { return layerStride ? layerStride : rowBytes() * height * depth; }
  // Sampled as the GPU code generators do: one address mode, one border, and mip levels (if
  // it has several) with neither bias nor clamp.
  bool plain() const { return desc.uniform() && (mips <= 1 || desc.plainMips()); }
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
  size_t depth = 1;           // 3-D surfaces
  unsigned int layers = 1;    // layered surfaces
  size_t layerStride = 0;     // Bytes from layer to layer (0: layers are adjacent)
  std::shared_ptr<const ArrayStorage> storage;
};

// ── A pitched copy, in bytes ───────────────────────────────────────────────
// What every 2-D, 3-D and array copy of the runtime and driver APIs comes down to: `depth`
// slices of `height` rows of `width` bytes. It owns what it needs to run later, on a
// stream or in a graph.
struct PitchedCopy {
  const uint8_t *src = nullptr;
  uint8_t *dst = nullptr;
  size_t srcPitch = 0, srcSlice = 0, dstPitch = 0, dstSlice = 0;
  size_t width = 0, height = 0, depth = 0;
  std::shared_ptr<const ArrayStorage> srcStorage, dstStorage;

  size_t bytes() const { return width * height * depth; }
  bool sameAs(const PitchedCopy &o) const {
    return src == o.src && dst == o.dst && srcPitch == o.srcPitch && srcSlice == o.srcSlice && dstPitch == o.dstPitch &&
           dstSlice == o.dstSlice && width == o.width && height == o.height && depth == o.depth;
  }
  void run() const;           // brings back what a GPU holds of the source, then copies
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
                           unsigned int layers = 1, size_t rowPitch = 0);

  // Create a view of an existing texture with a different format/size/offset
  VGREResult createTextureView(TextureId &outId, TextureId baseTextureId,
                               const ResourceViewDescriptor &viewDesc,
                               const TextureDescriptor &texDesc);

  VGREResult destroyTexture(TextureId id);

  // ── Surface object lifecycle ─────────────────────────────────────────────
  VGREResult createSurface(SurfaceId &outId, void *data, size_t width,
                           size_t height, size_t elementSize,
                           TextureElementType elementType = TextureElementType::FLOAT32);
  // A surface over an array (every slice or layer of it).
  VGREResult createArraySurface(SurfaceId &outId, TextureId array);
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
    unsigned layers = 1;
    unsigned levels = 1;
    unsigned maxAnisotropy = 1;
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
  // in the hardware's order: (0,1), (1,1), (1,0), (0,0). Of a layer (>= 0) of a layered
  // texture, or of the cubemap face the direction xyz points at.
  bool gather(TextureId id, bool cube, const float *xyz, int layer, unsigned channel, double out[4]) const;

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

  // ── Arrays, as the CUDA API describes them ───────────────────────────────
  struct ArrayInfo {
    size_t width = 0;                // in elements
    size_t height = 0;               // 0: 1-D
    size_t depth = 0;                // slices of a 3-D array; 0 otherwise
    unsigned layers = 0;             // 0: not layered (a cubemap has 6)
    unsigned levels = 1;             // mip levels
    size_t elementSize = 0;
    TextureElementType elementType = TextureElementType::FLOAT32;
    bool normalized = false;         // a normalized-integer format: always read as float
    bool mipmapped = false;          // the handle is a mipmapped array's
    unsigned flags = 0;              // the creation flags
    size_t bytes = 0;                // all layers and levels
  };
  // Creates an array (or a mipmapped one: info.mipmapped, info.levels). Its storage is its
  // own unless `memory` is given: then it is the `memoryBytes` at `memory`, which `keep`
  // keeps valid. An array can also be sampled by its own id, with `desc`.
  VGREResult createArray(TextureId &outId, const ArrayInfo &info, const TextureDescriptor &desc,
                         void *memory = nullptr, size_t memoryBytes = 0,
                         std::shared_ptr<void> keep = nullptr);
  // The array of one level of a mipmapped array: the same bytes; it lives as long.
  VGREResult arrayLevel(TextureId mipmapped, unsigned int level, TextureId &outId);
  // Returns false if id is not a valid cudaArray.
  bool getCudaArrayInfo(TextureId id, ArrayInfo &out) const;
  // A texture object over an array: its own object, with its own sampling state. A view
  // reinterprets the elements or takes some of the layers and levels.
  VGREResult createArrayTexture(TextureId &outId, TextureId array, const TextureDescriptor &desc,
                                const ResourceViewDescriptor *view = nullptr);
  // Where a copy of `width` bytes × `height` rows × `depth` slices (or layers) at byte x,
  // row y and slice z of an array goes. False if the array is unknown (`known`) or too small.
  bool arrayRegion(TextureId id, size_t x, size_t y, size_t z, size_t width, size_t height, size_t depth,
                   uint8_t *&data, size_t &pitch, size_t &slice, std::shared_ptr<const ArrayStorage> &storage,
                   bool &known) const;

  // ── Mipmapped array (cudaMipmappedArray) ────────────────────────────────
  // Allocates a full mip chain for a 2D float32 texture.
  // mipLevels == 0 means auto-generate: floor(log2(max(width, height))) + 1.
  // Level 0 is the full-resolution base; each subsequent level is halved.
  // The mip chain is stored contiguously.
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
  // samples it elsewhere (the Vulkan tier uploads the bytes): rows and layers adjacent, and
  // integers a normalized read turns into numbers already floats. False if unknown or empty.
  bool snapshotTexture(TextureId id, TextureObject &obj, std::vector<uint8_t> &bytes) const;
  // A mipmapped texture's whole mip chain (every layer's), its level byte offsets and
  // (layered) per-layer byte stride; false if `id` has no mip chain, or its levels are not
  // blended in the plain way (a bias, a clamp, the nearest level).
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
  struct ArrayRecord {
    ArrayInfo info;
    std::shared_ptr<ArrayStorage> storage;
    size_t offset = 0;                      // of the first byte in the storage
    size_t layerStride = 0;
    std::shared_ptr<const MipChain> chain;  // one entry per level
    std::vector<TextureId> levelArrays;     // of a mipmapped array, created on demand
    TextureId parent = 0;                   // of a level's array: the mipmapped array
  };
  std::unordered_map<TextureId, ArrayRecord> arrays_;
  static TextureObject arrayTexture(const ArrayRecord &array, const TextureDescriptor &desc);
  mutable std::recursive_mutex mutex_;
  TextureId nextTextureId_ = 1;
  SurfaceId nextSurfaceId_ = 1;

  // ── Helpers ─────────────────────────────────────────────────────────────
  double readElementValue(const TextureObject &tex, size_t linearIndex) const;
  // Texel (x, y, z) of layer `layer` of the base level, with the address modes applied.
  double sampleTexel(const TextureObject &tex, int x, int y, int z, int layer = 0) const;
  // Channel `channel` of the element at `elem`, as the descriptor reads it; 0 past its last.
  static double readChannel(const TextureObject &tex, const uint8_t *elem, unsigned channel);
  // Bilinear/point sample of layer `layer` at pixel-space (sx,sy). Shared by the
  // layered and cubemap fetches (the backing data is layer-major, layer × H × W).
  float  sampleLayer2D(const TextureObject &tex, float sx, float sy, int layer) const;
};

} // namespace core
} // namespace vgre

#endif // VGRE_CORE_TEXTURE_MANAGER_H
