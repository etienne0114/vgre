// CUDA Driver API: arrays, texture and surface objects, and the texture and surface
// references of modules (a reference holds an object over what is bound to it).

#include "vgre/core/device_residency.h"
#include "vgre/core/texture_manager.h"
#include "cuda_driver_internal.h"

#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <string>

using Api = vgre::api::CUDAInterceptor;
using ArrayInfo = vgre::core::TextureManager::ArrayInfo;
using vgre::api::cudaChannelFormatDesc;

namespace {

Api &api() { return Api::instance(); }

bool arrayInfo(CUarray array, bool mipmapped, ArrayInfo &info) {
  return vgre::core::TextureManager::instance().getCudaArrayInfo(array, info) && info.mipmapped == mipmapped;
}

// The driver format of a channel description channelFormat() accepts.
void driverFormat(const cudaChannelFormatDesc &d, CUarray_format &format, unsigned int &channels) {
  using namespace vgre::api;
  if (d.f >= cudaChannelFormatKindUnsignedNormalized8X1 && d.f <= cudaChannelFormatKindSignedNormalized16X1 + 2) {
    const int which = d.f - cudaChannelFormatKindUnsignedNormalized8X1;
    format = static_cast<CUarray_format>(CU_AD_FORMAT_UNORM_INT8X1 + which);
    channels = 1u << (which % 3);
    return;
  }
  channels = d.w ? 4 : d.y ? 2 : 1;
  if (d.f == cudaChannelFormatKindFloat) format = d.x == 16 ? CU_AD_FORMAT_HALF : CU_AD_FORMAT_FLOAT;
  else {
    const int size = d.x == 8 ? 0 : d.x == 16 ? 1 : 2;
    format = static_cast<CUarray_format>((d.f == cudaChannelFormatKindSigned ? CU_AD_FORMAT_SIGNED_INT8 : CU_AD_FORMAT_UNSIGNED_INT8) + size);
  }
}

}  // namespace

extern "C" {

CUresult vgreChannelDesc(CUarray_format format, unsigned int channels, cudaChannelFormatDesc &desc) {
  using namespace vgre::api;
  const int f = static_cast<int>(format);
  if (f >= CU_AD_FORMAT_UNORM_INT8X1 && f <= CU_AD_FORMAT_SNORM_INT16X4) {
    const int which = f - CU_AD_FORMAT_UNORM_INT8X1;
    const unsigned n = 1u << (which % 3);
    if (channels != n) return CUDA_ERROR_INVALID_VALUE;
    const int bits = (which / 3) % 2 ? 16 : 8;
    desc = {bits, n > 1 ? bits : 0, n > 2 ? bits : 0, n > 2 ? bits : 0, cudaChannelFormatKindUnsignedNormalized8X1 + which};
    return CUDA_SUCCESS;
  }
  int bits = 0, kind = 0;
  switch (format) {
  case CU_AD_FORMAT_UNSIGNED_INT8:  bits = 8;  kind = cudaChannelFormatKindUnsigned; break;
  case CU_AD_FORMAT_UNSIGNED_INT16: bits = 16; kind = cudaChannelFormatKindUnsigned; break;
  case CU_AD_FORMAT_UNSIGNED_INT32: bits = 32; kind = cudaChannelFormatKindUnsigned; break;
  case CU_AD_FORMAT_SIGNED_INT8:    bits = 8;  kind = cudaChannelFormatKindSigned; break;
  case CU_AD_FORMAT_SIGNED_INT16:   bits = 16; kind = cudaChannelFormatKindSigned; break;
  case CU_AD_FORMAT_SIGNED_INT32:   bits = 32; kind = cudaChannelFormatKindSigned; break;
  case CU_AD_FORMAT_HALF:           bits = 16; kind = cudaChannelFormatKindFloat; break;
  case CU_AD_FORMAT_FLOAT:          bits = 32; kind = cudaChannelFormatKindFloat; break;
  default:
    // CU_AD_FORMAT_UNORM_INT_101010_2; the BC, P0xx, NV12, … formats
    return f == 0x50 || (f >= 0x91 && f <= 0xb5) ? CUDA_ERROR_NOT_SUPPORTED : CUDA_ERROR_INVALID_VALUE;
  }
  if (channels != 1 && channels != 2 && channels != 4) return CUDA_ERROR_INVALID_VALUE;
  desc = {bits, channels > 1 ? bits : 0, channels > 2 ? bits : 0, channels > 2 ? bits : 0, kind};
  return CUDA_SUCCESS;
}

// ── Arrays ───────────────────────────────────────────────────────────────────

CUresult cuArray3DCreate(CUarray *pHandle, const CUDA_ARRAY3D_DESCRIPTOR *desc) {
  if (!pHandle || !desc) return CUDA_ERROR_INVALID_VALUE;
  cudaChannelFormatDesc channels;
  if (auto err = vgreChannelDesc(desc->Format, desc->NumChannels, channels)) return err;
  // the two APIs' creation flags have the same values
  return toCU(api().createArray(pHandle, channels, {desc->Width, desc->Height, desc->Depth}, 1, false, desc->Flags));
}

CUresult cuArrayCreate(CUarray *pHandle, const CUDA_ARRAY_DESCRIPTOR *desc) {
  if (!desc) return CUDA_ERROR_INVALID_VALUE;
  const CUDA_ARRAY3D_DESCRIPTOR d{desc->Width, desc->Height, 0, desc->Format, desc->NumChannels, 0};
  return cuArray3DCreate(pHandle, &d);
}

CUresult cuArrayDestroy(CUarray hArray) {
  ArrayInfo info;
  if (!arrayInfo(hArray, false, info)) return CUDA_ERROR_INVALID_HANDLE;
  return toCU(api().freeArray(hArray));
}

CUresult cuArray3DGetDescriptor(CUDA_ARRAY3D_DESCRIPTOR *desc, CUarray hArray) {
  ArrayInfo info;
  if (!desc) return CUDA_ERROR_INVALID_VALUE;
  if (!arrayInfo(hArray, false, info)) return CUDA_ERROR_INVALID_HANDLE;
  *desc = {info.width, info.height, info.layers ? info.layers : info.depth, CU_AD_FORMAT_FLOAT, 1, info.flags};
  driverFormat(Api::channelDesc(info), desc->Format, desc->NumChannels);
  return CUDA_SUCCESS;
}

CUresult cuArrayGetDescriptor(CUDA_ARRAY_DESCRIPTOR *desc, CUarray hArray) {
  CUDA_ARRAY3D_DESCRIPTOR d;
  if (!desc) return CUDA_ERROR_INVALID_VALUE;
  if (auto err = cuArray3DGetDescriptor(&d, hArray)) return err;
  *desc = {d.Width, d.Height, d.Format, d.NumChannels};
  return CUDA_SUCCESS;
}

CUresult cuMipmappedArrayCreate(CUmipmappedArray *pHandle, const CUDA_ARRAY3D_DESCRIPTOR *desc, unsigned int numMipmapLevels) {
  if (!pHandle || !desc) return CUDA_ERROR_INVALID_VALUE;
  cudaChannelFormatDesc channels;
  if (auto err = vgreChannelDesc(desc->Format, desc->NumChannels, channels)) return err;
  return toCU(api().createArray(pHandle, channels, {desc->Width, desc->Height, desc->Depth}, numMipmapLevels, true, desc->Flags));
}

CUresult cuMipmappedArrayDestroy(CUmipmappedArray hMipmappedArray) {
  ArrayInfo info;
  if (!arrayInfo(hMipmappedArray, true, info)) return CUDA_ERROR_INVALID_HANDLE;
  return toCU(api().freeArray(hMipmappedArray));
}

CUresult cuMipmappedArrayGetLevel(CUarray *pLevelArray, CUmipmappedArray hMipmappedArray, unsigned int level) {
  ArrayInfo info;
  if (!pLevelArray) return CUDA_ERROR_INVALID_VALUE;
  if (!arrayInfo(hMipmappedArray, true, info)) return CUDA_ERROR_INVALID_HANDLE;
  vgre::core::TextureId id = 0;
  if (vgre::core::TextureManager::instance().arrayLevel(hMipmappedArray, level, id) != vgre::VGREResult::SUCCESS)
    return CUDA_ERROR_INVALID_VALUE;
  *pLevelArray = id;
  return CUDA_SUCCESS;
}

// The runtime API's answers: the structs are the same, and so are the handles.
struct cudaArrayMemoryRequirements;
struct cudaArraySparseProperties;
vgre::api::cudaError_t cudaArrayGetMemoryRequirements(cudaArrayMemoryRequirements *, CUarray, int);
vgre::api::cudaError_t cudaMipmappedArrayGetMemoryRequirements(cudaArrayMemoryRequirements *, CUmipmappedArray, int);
vgre::api::cudaError_t cudaArrayGetSparseProperties(cudaArraySparseProperties *, CUarray);
vgre::api::cudaError_t cudaMipmappedArrayGetSparseProperties(cudaArraySparseProperties *, CUmipmappedArray);
vgre::api::cudaError_t cudaArrayGetPlane(CUarray *, CUarray, unsigned int);

CUresult cuArrayGetMemoryRequirements(cudaArrayMemoryRequirements *memoryRequirements, CUarray array, CUdevice device) {
  return toCU(cudaArrayGetMemoryRequirements(memoryRequirements, array, device));
}
CUresult cuMipmappedArrayGetMemoryRequirements(cudaArrayMemoryRequirements *memoryRequirements, CUmipmappedArray mipmap,
                                               CUdevice device) {
  return toCU(cudaMipmappedArrayGetMemoryRequirements(memoryRequirements, mipmap, device));
}
CUresult cuArrayGetSparseProperties(cudaArraySparseProperties *sparseProperties, CUarray array) {
  return toCU(cudaArrayGetSparseProperties(sparseProperties, array));
}
CUresult cuMipmappedArrayGetSparseProperties(cudaArraySparseProperties *sparseProperties, CUmipmappedArray mipmap) {
  return toCU(cudaMipmappedArrayGetSparseProperties(sparseProperties, mipmap));
}
CUresult cuArrayGetPlane(CUarray *pPlaneArray, CUarray hArray, unsigned int planeIdx) {
  return toCU(cudaArrayGetPlane(pPlaneArray, hArray, planeIdx));
}

// ── Texture and surface objects ──────────────────────────────────────────────

struct CUDA_RESOURCE_DESC {
  int resType;                 // CUresourcetype: the values of cudaResourceType
  union {
    struct { CUarray hArray; } array;
    struct { CUmipmappedArray hMipmappedArray; } mipmap;
    struct {
      CUdeviceptr devPtr;
      CUarray_format format;
      unsigned int numChannels;
      size_t sizeInBytes;
    } linear;
    struct {
      CUdeviceptr devPtr;
      CUarray_format format;
      unsigned int numChannels;
      size_t width;
      size_t height;
      size_t pitchInBytes;
    } pitch2D;
    struct { int reserved[32]; } reserved;
  } res;
  unsigned int flags;
};

struct CUDA_TEXTURE_DESC {
  int addressMode[3];
  int filterMode;
  unsigned int flags;          // CU_TRSF_*
  unsigned int maxAnisotropy;
  int mipmapFilterMode;
  float mipmapLevelBias;
  float minMipmapLevelClamp;
  float maxMipmapLevelClamp;
  float borderColor[4];
  int reserved[12];
};

using CUDA_RESOURCE_VIEW_DESC = Api::CUDA_RESOURCE_VIEW_DESC;
using CUtexObject = Api::cudaTextureObject_t;
using CUsurfObject = Api::cudaSurfaceObject_t;

static constexpr unsigned int CU_TRSF_READ_AS_INTEGER             = 0x01;
static constexpr unsigned int CU_TRSF_NORMALIZED_COORDINATES      = 0x02;
static constexpr unsigned int CU_TRSF_SRGB                        = 0x10;
static constexpr unsigned int CU_TRSF_DISABLE_TRILINEAR_OPTIMIZATION = 0x20;
static constexpr unsigned int CU_TRSF_SEAMLESS_CUBEMAP            = 0x40;
static constexpr unsigned int CU_TRSF_ALL                         = 0x73;

extern "C++" {   // overloads
static CUresult runtimeDesc(const CUDA_RESOURCE_DESC &d, Api::cudaResourceDesc &out) {
  out = {};
  out.resType = d.resType;
  if (d.flags) return CUDA_ERROR_INVALID_VALUE;
  switch (d.resType) {
  case Api::cudaResourceTypeArray: out.res.array.array = d.res.array.hArray; return CUDA_SUCCESS;
  case Api::cudaResourceTypeMipmappedArray: out.res.mipmap.mipmap = d.res.mipmap.hMipmappedArray; return CUDA_SUCCESS;
  case Api::cudaResourceTypeLinear:
    out.res.linear.devPtr = d.res.linear.devPtr;
    out.res.linear.sizeInBytes = d.res.linear.sizeInBytes;
    return vgreChannelDesc(d.res.linear.format, d.res.linear.numChannels, out.res.linear.desc);
  case Api::cudaResourceTypePitch2D:
    out.res.pitch2D.devPtr = d.res.pitch2D.devPtr;
    out.res.pitch2D.width = d.res.pitch2D.width;
    out.res.pitch2D.height = d.res.pitch2D.height;
    out.res.pitch2D.pitchInBytes = d.res.pitch2D.pitchInBytes;
    return vgreChannelDesc(d.res.pitch2D.format, d.res.pitch2D.numChannels, out.res.pitch2D.desc);
  default: return CUDA_ERROR_INVALID_VALUE;
  }
}

static void driverDesc(const Api::cudaResourceDesc &d, CUDA_RESOURCE_DESC &out) {
  std::memset(&out, 0, sizeof out);
  out.resType = d.resType;
  switch (d.resType) {
  case Api::cudaResourceTypeArray: out.res.array.hArray = d.res.array.array; break;
  case Api::cudaResourceTypeMipmappedArray: out.res.mipmap.hMipmappedArray = d.res.mipmap.mipmap; break;
  case Api::cudaResourceTypeLinear:
    out.res.linear.devPtr = d.res.linear.devPtr;
    out.res.linear.sizeInBytes = d.res.linear.sizeInBytes;
    driverFormat(d.res.linear.desc, out.res.linear.format, out.res.linear.numChannels);
    break;
  default:
    out.res.pitch2D.devPtr = d.res.pitch2D.devPtr;
    out.res.pitch2D.width = d.res.pitch2D.width;
    out.res.pitch2D.height = d.res.pitch2D.height;
    out.res.pitch2D.pitchInBytes = d.res.pitch2D.pitchInBytes;
    driverFormat(d.res.pitch2D.desc, out.res.pitch2D.format, out.res.pitch2D.numChannels);
  }
}

static Api::cudaTextureDesc runtimeDesc(const CUDA_TEXTURE_DESC &d) {
  Api::cudaTextureDesc t{};
  for (int i = 0; i < 3; ++i) t.addressMode[i] = d.addressMode[i];
  t.filterMode = d.filterMode;
  // the driver's default is to read 8- and 16-bit integers as numbers
  t.readMode = d.flags & CU_TRSF_READ_AS_INTEGER ? 0 : 1;
  t.sRGB = (d.flags & CU_TRSF_SRGB) != 0;
  for (int i = 0; i < 4; ++i) t.borderColor[i] = d.borderColor[i];
  t.normalizedCoords = (d.flags & CU_TRSF_NORMALIZED_COORDINATES) != 0;
  t.maxAnisotropy = d.maxAnisotropy;
  t.mipmapFilterMode = d.mipmapFilterMode;
  t.mipmapLevelBias = d.mipmapLevelBias;
  t.minMipmapLevelClamp = d.minMipmapLevelClamp;
  t.maxMipmapLevelClamp = d.maxMipmapLevelClamp;
  t.disableTrilinearOptimization = (d.flags & CU_TRSF_DISABLE_TRILINEAR_OPTIMIZATION) != 0;
  t.seamlessCubemap = (d.flags & CU_TRSF_SEAMLESS_CUBEMAP) != 0;
  return t;
}

static CUDA_TEXTURE_DESC driverDesc(const Api::cudaTextureDesc &t) {
  CUDA_TEXTURE_DESC d{};
  for (int i = 0; i < 3; ++i) d.addressMode[i] = t.addressMode[i];
  d.filterMode = t.filterMode;
  d.flags = (t.readMode ? 0 : CU_TRSF_READ_AS_INTEGER) | (t.sRGB ? CU_TRSF_SRGB : 0) |
            (t.normalizedCoords ? CU_TRSF_NORMALIZED_COORDINATES : 0) |
            (t.disableTrilinearOptimization ? CU_TRSF_DISABLE_TRILINEAR_OPTIMIZATION : 0) |
            (t.seamlessCubemap ? CU_TRSF_SEAMLESS_CUBEMAP : 0);
  for (int i = 0; i < 4; ++i) d.borderColor[i] = t.borderColor[i];
  d.maxAnisotropy = t.maxAnisotropy;
  d.mipmapFilterMode = t.mipmapFilterMode;
  d.mipmapLevelBias = t.mipmapLevelBias;
  d.minMipmapLevelClamp = t.minMipmapLevelClamp;
  d.maxMipmapLevelClamp = t.maxMipmapLevelClamp;
  return d;
}
}  // extern "C++"

CUresult cuTexObjectCreate(CUtexObject *pTexObject, const CUDA_RESOURCE_DESC *pResDesc,
                           const CUDA_TEXTURE_DESC *pTexDesc, const CUDA_RESOURCE_VIEW_DESC *pResViewDesc) {
  if (!pTexObject || !pResDesc || !pTexDesc || (pTexDesc->flags & ~CU_TRSF_ALL)) return CUDA_ERROR_INVALID_VALUE;
  Api::cudaResourceDesc res;
  if (auto err = runtimeDesc(*pResDesc, res)) return err;
  const auto tex = runtimeDesc(*pTexDesc);
  return toCU(api().createTextureObject(pTexObject, &res, &tex, pResViewDesc));
}

CUresult cuTexObjectDestroy(CUtexObject texObject) { return toCU(api().destroyTextureObject(texObject)); }

CUresult cuTexObjectGetResourceDesc(CUDA_RESOURCE_DESC *pResDesc, CUtexObject texObject) {
  Api::ObjectDescs d;
  if (!pResDesc || !api().textureObjectDescs(texObject, d)) return CUDA_ERROR_INVALID_VALUE;
  driverDesc(d.res, *pResDesc);
  return CUDA_SUCCESS;
}
CUresult cuTexObjectGetTextureDesc(CUDA_TEXTURE_DESC *pTexDesc, CUtexObject texObject) {
  Api::ObjectDescs d;
  if (!pTexDesc || !api().textureObjectDescs(texObject, d)) return CUDA_ERROR_INVALID_VALUE;
  *pTexDesc = driverDesc(d.tex);
  return CUDA_SUCCESS;
}
CUresult cuTexObjectGetResourceViewDesc(CUDA_RESOURCE_VIEW_DESC *pResViewDesc, CUtexObject texObject) {
  Api::ObjectDescs d;
  if (!pResViewDesc || !api().textureObjectDescs(texObject, d) || !d.hasView) return CUDA_ERROR_INVALID_VALUE;
  *pResViewDesc = d.view;
  return CUDA_SUCCESS;
}

CUresult cuSurfObjectCreate(CUsurfObject *pSurfObject, const CUDA_RESOURCE_DESC *pResDesc) {
  if (!pSurfObject || !pResDesc) return CUDA_ERROR_INVALID_VALUE;
  Api::cudaResourceDesc res;
  if (auto err = runtimeDesc(*pResDesc, res)) return err;
  return toCU(api().createSurfaceObject(pSurfObject, &res));
}

CUresult cuSurfObjectDestroy(CUsurfObject surfObject) { return toCU(api().destroySurfaceObject(surfObject)); }

CUresult cuSurfObjectGetResourceDesc(CUDA_RESOURCE_DESC *pResDesc, CUsurfObject surfObject) {
  Api::ObjectDescs d;
  if (!pResDesc || !api().surfaceObjectDescs(surfObject, d)) return CUDA_ERROR_INVALID_VALUE;
  driverDesc(d.res, *pResDesc);
  return CUDA_SUCCESS;
}

// ── Texture and surface references ───────────────────────────────────────────
// A reference of a module is the 8 bytes of its .texref or .surfref variable: they hold the
// object its kernels then sample. Each change makes the object anew.

struct CUtexref_st {
  CUDA_RESOURCE_DESC res{};
  CUDA_TEXTURE_DESC tex{};
  CUarray_format format = CU_AD_FORMAT_FLOAT;
  int channels = 1;
  bool bound = false;
  CUtexObject object = 0;
  void *variable = nullptr;

  CUtexref_st() {
    for (int &m : tex.addressMode) m = 1;   // clamp
    tex.maxAnisotropy = 1;
  }
  ~CUtexref_st() { if (object) api().destroyTextureObject(object); }

  CUresult update() {
    if (!bound) return CUDA_SUCCESS;
    if (res.resType == Api::cudaResourceTypeLinear) {
      res.res.linear.format = format;
      res.res.linear.numChannels = static_cast<unsigned int>(channels);
    }
    CUtexObject next = 0;
    if (auto err = cuTexObjectCreate(&next, &res, &tex, nullptr)) return err;
    if (object) api().destroyTextureObject(object);
    object = next;
    if (variable) {
      VGRE_HOST_ARGS(variable);
      std::memcpy(variable, &object, sizeof object);
    }
    return CUDA_SUCCESS;
  }
  // Binds `r`; what was bound before stays if it cannot be sampled.
  CUresult bind(const CUDA_RESOURCE_DESC &r) {
    const CUDA_RESOURCE_DESC before = res;
    const bool was = bound;
    res = r;
    bound = true;
    const CUresult err = update();
    if (err) { res = before; bound = was; }
    return err;
  }
};
struct CUsurfref_st {
  CUarray array = 0;
  CUsurfObject object = 0;
  void *variable = nullptr;
  ~CUsurfref_st() { if (object) api().destroySurfaceObject(object); }
};
using CUtexref = CUtexref_st *;
using CUsurfref = CUsurfref_st *;

struct ModuleReferences {
  std::map<std::string, std::unique_ptr<CUtexref_st>> textures;
  std::map<std::string, std::unique_ptr<CUsurfref_st>> surfaces;
};
static std::mutex g_refMutex;
static std::map<CUmodule, ModuleReferences> &moduleReferences() {
  static auto *all = new std::map<CUmodule, ModuleReferences>;   // outlives the texture manager's users
  return *all;
}

void vgreReleaseModuleReferences(CUmodule module) {
  std::lock_guard<std::mutex> lock(g_refMutex);
  moduleReferences().erase(module);
}

void *vgre_lookup_symbol(void *handle, const char *name, size_t *size);

extern "C++" {
template <class Ref>
static CUresult moduleReference(Ref **out, CUmodule module, const char *name,
                                std::map<std::string, std::unique_ptr<Ref>> ModuleReferences::*which) {
  if (!out || !module || !name) return CUDA_ERROR_INVALID_VALUE;
  size_t size = 0;
  void *variable = vgre_lookup_symbol(module, name, &size);
  if (!variable || size != sizeof(uint64_t)) return CUDA_ERROR_NOT_FOUND;
  std::lock_guard<std::mutex> lock(g_refMutex);
  auto &ref = (moduleReferences()[module].*which)[name];
  if (!ref) {
    ref = std::make_unique<Ref>();
    ref->variable = variable;
  }
  *out = ref.get();
  return CUDA_SUCCESS;
}
}

CUresult cuModuleGetTexRef(CUtexref *pTexRef, CUmodule hmod, const char *name) {
  return moduleReference(pTexRef, hmod, name, &ModuleReferences::textures);
}
CUresult cuModuleGetSurfRef(CUsurfref *pSurfRef, CUmodule hmod, const char *name) {
  return moduleReference(pSurfRef, hmod, name, &ModuleReferences::surfaces);
}

CUresult cuTexRefCreate(CUtexref *pTexRef) {
  if (!pTexRef) return CUDA_ERROR_INVALID_VALUE;
  *pTexRef = new CUtexref_st();
  return CUDA_SUCCESS;
}
CUresult cuTexRefDestroy(CUtexref hTexRef) {
  if (!hTexRef || hTexRef->variable) return CUDA_ERROR_INVALID_VALUE;   // a module's goes with it
  delete hTexRef;
  return CUDA_SUCCESS;
}

CUresult cuTexRefSetArray(CUtexref hTexRef, CUarray hArray, unsigned int Flags) {
  ArrayInfo info;
  if (!hTexRef || Flags != 1 /* CU_TRSA_OVERRIDE_FORMAT */) return CUDA_ERROR_INVALID_VALUE;
  if (!arrayInfo(hArray, false, info)) return CUDA_ERROR_INVALID_HANDLE;
  CUDA_RESOURCE_DESC r{};
  r.resType = Api::cudaResourceTypeArray;
  r.res.array.hArray = hArray;
  if (auto err = hTexRef->bind(r)) return err;
  unsigned int channels = 1;
  driverFormat(Api::channelDesc(info), hTexRef->format, channels);
  hTexRef->channels = static_cast<int>(channels);
  return CUDA_SUCCESS;
}
CUresult cuTexRefSetMipmappedArray(CUtexref hTexRef, CUmipmappedArray hMipmappedArray, unsigned int Flags) {
  ArrayInfo info;
  if (!hTexRef || Flags != 1) return CUDA_ERROR_INVALID_VALUE;
  if (!arrayInfo(hMipmappedArray, true, info)) return CUDA_ERROR_INVALID_HANDLE;
  CUDA_RESOURCE_DESC r{};
  r.resType = Api::cudaResourceTypeMipmappedArray;
  r.res.mipmap.hMipmappedArray = hMipmappedArray;
  if (auto err = hTexRef->bind(r)) return err;
  unsigned int channels = 1;
  driverFormat(Api::channelDesc(info), hTexRef->format, channels);
  hTexRef->channels = static_cast<int>(channels);
  return CUDA_SUCCESS;
}
CUresult cuTexRefSetAddress(size_t *ByteOffset, CUtexref hTexRef, CUdeviceptr dptr, size_t bytes) {
  if (!hTexRef) return CUDA_ERROR_INVALID_VALUE;
  if (ByteOffset) *ByteOffset = 0;   // memory at any address can be fetched from
  CUDA_RESOURCE_DESC r{};
  r.resType = Api::cudaResourceTypeLinear;
  r.res.linear.devPtr = dptr;
  r.res.linear.sizeInBytes = bytes;
  return hTexRef->bind(r);
}
CUresult cuTexRefSetAddress2D(CUtexref hTexRef, const CUDA_ARRAY_DESCRIPTOR *desc, CUdeviceptr dptr, size_t Pitch) {
  if (!hTexRef || !desc) return CUDA_ERROR_INVALID_VALUE;
  CUDA_RESOURCE_DESC r{};
  r.resType = Api::cudaResourceTypePitch2D;
  r.res.pitch2D = {dptr, desc->Format, desc->NumChannels, desc->Width, desc->Height, Pitch};
  if (auto err = hTexRef->bind(r)) return err;
  hTexRef->format = desc->Format;
  hTexRef->channels = static_cast<int>(desc->NumChannels);
  return CUDA_SUCCESS;
}

CUresult cuTexRefSetFormat(CUtexref hTexRef, CUarray_format fmt, int NumPackedComponents) {
  cudaChannelFormatDesc channels;
  if (!hTexRef || NumPackedComponents < 0) return CUDA_ERROR_INVALID_VALUE;
  if (auto err = vgreChannelDesc(fmt, static_cast<unsigned int>(NumPackedComponents), channels)) return err;
  hTexRef->format = fmt;
  hTexRef->channels = NumPackedComponents;
  return hTexRef->update();
}
CUresult cuTexRefSetAddressMode(CUtexref hTexRef, int dim, int am) {
  if (!hTexRef || dim < 0 || dim > 2 || am < 0 || am > 3) return CUDA_ERROR_INVALID_VALUE;
  hTexRef->tex.addressMode[dim] = am;
  return hTexRef->update();
}
CUresult cuTexRefSetFilterMode(CUtexref hTexRef, int fm) {
  if (!hTexRef || fm < 0 || fm > 1) return CUDA_ERROR_INVALID_VALUE;
  hTexRef->tex.filterMode = fm;
  return hTexRef->update();
}
CUresult cuTexRefSetMipmapFilterMode(CUtexref hTexRef, int fm) {
  if (!hTexRef || fm < 0 || fm > 1) return CUDA_ERROR_INVALID_VALUE;
  hTexRef->tex.mipmapFilterMode = fm;
  return hTexRef->update();
}
CUresult cuTexRefSetMipmapLevelBias(CUtexref hTexRef, float bias) {
  if (!hTexRef) return CUDA_ERROR_INVALID_VALUE;
  hTexRef->tex.mipmapLevelBias = bias;
  return hTexRef->update();
}
CUresult cuTexRefSetMipmapLevelClamp(CUtexref hTexRef, float minMipmapLevelClamp, float maxMipmapLevelClamp) {
  if (!hTexRef) return CUDA_ERROR_INVALID_VALUE;
  hTexRef->tex.minMipmapLevelClamp = minMipmapLevelClamp;
  hTexRef->tex.maxMipmapLevelClamp = maxMipmapLevelClamp;
  return hTexRef->update();
}
CUresult cuTexRefSetMaxAnisotropy(CUtexref hTexRef, unsigned int maxAniso) {
  if (!hTexRef) return CUDA_ERROR_INVALID_VALUE;
  hTexRef->tex.maxAnisotropy = maxAniso;
  return hTexRef->update();
}
CUresult cuTexRefSetBorderColor(CUtexref hTexRef, float *pBorderColor) {
  VGRE_HOST_ARGS(pBorderColor);
  if (!hTexRef || !pBorderColor) return CUDA_ERROR_INVALID_VALUE;
  std::memcpy(hTexRef->tex.borderColor, pBorderColor, sizeof hTexRef->tex.borderColor);
  return hTexRef->update();
}
CUresult cuTexRefSetFlags(CUtexref hTexRef, unsigned int Flags) {
  if (!hTexRef || (Flags & ~CU_TRSF_ALL)) return CUDA_ERROR_INVALID_VALUE;
  hTexRef->tex.flags = Flags;
  return hTexRef->update();
}

CUresult cuTexRefGetAddress(CUdeviceptr *pdptr, CUtexref hTexRef) {
  if (!pdptr || !hTexRef || !hTexRef->bound) return CUDA_ERROR_INVALID_VALUE;
  const auto &r = hTexRef->res;
  if (r.resType != Api::cudaResourceTypeLinear && r.resType != Api::cudaResourceTypePitch2D) return CUDA_ERROR_INVALID_VALUE;
  *pdptr = r.resType == Api::cudaResourceTypeLinear ? r.res.linear.devPtr : r.res.pitch2D.devPtr;
  return CUDA_SUCCESS;
}
CUresult cuTexRefGetArray(CUarray *phArray, CUtexref hTexRef) {
  if (!phArray || !hTexRef || !hTexRef->bound || hTexRef->res.resType != Api::cudaResourceTypeArray)
    return CUDA_ERROR_INVALID_VALUE;
  *phArray = hTexRef->res.res.array.hArray;
  return CUDA_SUCCESS;
}
CUresult cuTexRefGetMipmappedArray(CUmipmappedArray *phMipmappedArray, CUtexref hTexRef) {
  if (!phMipmappedArray || !hTexRef || !hTexRef->bound || hTexRef->res.resType != Api::cudaResourceTypeMipmappedArray)
    return CUDA_ERROR_INVALID_VALUE;
  *phMipmappedArray = hTexRef->res.res.mipmap.hMipmappedArray;
  return CUDA_SUCCESS;
}
CUresult cuTexRefGetFormat(CUarray_format *pFormat, int *pNumChannels, CUtexref hTexRef) {
  if (!pFormat || !hTexRef) return CUDA_ERROR_INVALID_VALUE;
  *pFormat = hTexRef->format;
  if (pNumChannels) *pNumChannels = hTexRef->channels;
  return CUDA_SUCCESS;
}
CUresult cuTexRefGetAddressMode(int *pam, CUtexref hTexRef, int dim) {
  if (!pam || !hTexRef || dim < 0 || dim > 2) return CUDA_ERROR_INVALID_VALUE;
  *pam = hTexRef->tex.addressMode[dim];
  return CUDA_SUCCESS;
}
CUresult cuTexRefGetFilterMode(int *pfm, CUtexref hTexRef) {
  if (!pfm || !hTexRef) return CUDA_ERROR_INVALID_VALUE;
  *pfm = hTexRef->tex.filterMode;
  return CUDA_SUCCESS;
}
CUresult cuTexRefGetMipmapFilterMode(int *pfm, CUtexref hTexRef) {
  if (!pfm || !hTexRef) return CUDA_ERROR_INVALID_VALUE;
  *pfm = hTexRef->tex.mipmapFilterMode;
  return CUDA_SUCCESS;
}
CUresult cuTexRefGetMipmapLevelBias(float *pbias, CUtexref hTexRef) {
  if (!pbias || !hTexRef) return CUDA_ERROR_INVALID_VALUE;
  *pbias = hTexRef->tex.mipmapLevelBias;
  return CUDA_SUCCESS;
}
CUresult cuTexRefGetMipmapLevelClamp(float *pminMipmapLevelClamp, float *pmaxMipmapLevelClamp, CUtexref hTexRef) {
  if (!pminMipmapLevelClamp || !pmaxMipmapLevelClamp || !hTexRef) return CUDA_ERROR_INVALID_VALUE;
  *pminMipmapLevelClamp = hTexRef->tex.minMipmapLevelClamp;
  *pmaxMipmapLevelClamp = hTexRef->tex.maxMipmapLevelClamp;
  return CUDA_SUCCESS;
}
CUresult cuTexRefGetMaxAnisotropy(int *pmaxAniso, CUtexref hTexRef) {
  if (!pmaxAniso || !hTexRef) return CUDA_ERROR_INVALID_VALUE;
  *pmaxAniso = static_cast<int>(hTexRef->tex.maxAnisotropy);
  return CUDA_SUCCESS;
}
CUresult cuTexRefGetBorderColor(float *pBorderColor, CUtexref hTexRef) {
  if (!pBorderColor || !hTexRef) return CUDA_ERROR_INVALID_VALUE;
  std::memcpy(pBorderColor, hTexRef->tex.borderColor, sizeof hTexRef->tex.borderColor);
  return CUDA_SUCCESS;
}
CUresult cuTexRefGetFlags(unsigned int *pFlags, CUtexref hTexRef) {
  if (!pFlags || !hTexRef) return CUDA_ERROR_INVALID_VALUE;
  *pFlags = hTexRef->tex.flags;
  return CUDA_SUCCESS;
}

CUresult cuSurfRefSetArray(CUsurfref hSurfRef, CUarray hArray, unsigned int Flags) {
  if (!hSurfRef || Flags) return CUDA_ERROR_INVALID_VALUE;
  CUDA_RESOURCE_DESC r{};
  r.resType = Api::cudaResourceTypeArray;
  r.res.array.hArray = hArray;
  CUsurfObject next = 0;
  if (auto err = cuSurfObjectCreate(&next, &r)) return err;
  if (hSurfRef->object) api().destroySurfaceObject(hSurfRef->object);
  hSurfRef->object = next;
  hSurfRef->array = hArray;
  VGRE_HOST_ARGS(hSurfRef->variable);
  std::memcpy(hSurfRef->variable, &next, sizeof next);
  return CUDA_SUCCESS;
}
CUresult cuSurfRefGetArray(CUarray *phArray, CUsurfref hSurfRef) {
  if (!phArray || !hSurfRef || !hSurfRef->array) return CUDA_ERROR_INVALID_VALUE;
  *phArray = hSurfRef->array;
  return CUDA_SUCCESS;
}

// The names cuda.h gives them.
CUresult cuArrayCreate_v2(CUarray *a, const CUDA_ARRAY_DESCRIPTOR *d) { return cuArrayCreate(a, d); }
CUresult cuArrayGetDescriptor_v2(CUDA_ARRAY_DESCRIPTOR *d, CUarray a) { return cuArrayGetDescriptor(d, a); }
CUresult cuArray3DCreate_v2(CUarray *a, const CUDA_ARRAY3D_DESCRIPTOR *d) { return cuArray3DCreate(a, d); }
CUresult cuArray3DGetDescriptor_v2(CUDA_ARRAY3D_DESCRIPTOR *d, CUarray a) { return cuArray3DGetDescriptor(d, a); }
CUresult cuTexRefSetAddress_v2(size_t *o, CUtexref r, CUdeviceptr p, size_t n) { return cuTexRefSetAddress(o, r, p, n); }
CUresult cuTexRefSetAddress2D_v3(CUtexref r, const CUDA_ARRAY_DESCRIPTOR *d, CUdeviceptr p, size_t n) { return cuTexRefSetAddress2D(r, d, p, n); }
CUresult cuTexRefGetAddress_v2(CUdeviceptr *p, CUtexref r) { return cuTexRefGetAddress(p, r); }

} // extern "C"
