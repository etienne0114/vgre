// CUDA Driver API internal shared types and helpers.
#pragma once

#include "vgre/api/cuda_interceptor.h"
#include "vgre/common/elf_reader.h"
#include "vgre/core/runtime_engine.h"
// VgreTMADescriptor is a C++ type (contains templates indirectly) — include
// outside any extern "C" block so templates are compiled with C++ linkage.
#include "vgre/compiler/wmma_emulation.h"
#include <cstring>

// CUtensorMap is layout-identical to VgreTMADescriptor (128 bytes).
// PTX emulation code casts TMA descriptor pointers directly to VgreTMADescriptor*.
using CUtensorMap = VgreTMADescriptor;

// TMA data-type codes (from CUDA Driver API)
enum CUtensorMapDataType {
    CU_TENSOR_MAP_DATA_TYPE_UINT8    = 0,
    CU_TENSOR_MAP_DATA_TYPE_UINT16   = 1,
    CU_TENSOR_MAP_DATA_TYPE_UINT32   = 2,
    CU_TENSOR_MAP_DATA_TYPE_INT32    = 3,
    CU_TENSOR_MAP_DATA_TYPE_UINT64   = 4,
    CU_TENSOR_MAP_DATA_TYPE_INT64    = 5,
    CU_TENSOR_MAP_DATA_TYPE_FLOAT16  = 6,
    CU_TENSOR_MAP_DATA_TYPE_FLOAT32  = 7,
    CU_TENSOR_MAP_DATA_TYPE_FLOAT64  = 8,
    CU_TENSOR_MAP_DATA_TYPE_BFLOAT16 = 9,
    CU_TENSOR_MAP_DATA_TYPE_FLOAT32_FTZ  = 10,
    CU_TENSOR_MAP_DATA_TYPE_TFLOAT32     = 11,
    CU_TENSOR_MAP_DATA_TYPE_TFLOAT32_FTZ = 12,
};

// TMA interleave / swizzle / l2promotion / oobfill (opaque to CPU emulation)
enum CUtensorMapInterleave   { CU_TENSOR_MAP_INTERLEAVE_NONE = 0 };
enum CUtensorMapSwizzle      { CU_TENSOR_MAP_SWIZZLE_NONE = 0 };
enum CUtensorMapL2promotion  { CU_TENSOR_MAP_L2_PROMOTION_NONE = 0 };
enum CUtensorMapFloatOOBfill { CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE = 0 };

extern "C" {

// Basic CUDA Driver API types
using CUdevice = int;
using CUcontext = vgre::api::Context*;
using CUstream = vgre::api::cudaStream_t;
using CUevent = vgre::core::Event*;
using CUmodule = vgre::api::CUmodule;
using CUfunction = vgre::api::CUfunction;
using CUdeviceptr = void*;
using CUresult = int;
using CUarray = vgre::api::cudaArray_t;           // an opaque handle: a TextureManager id
using CUmipmappedArray = vgre::api::cudaArray_t;
using CUlinkState = void*;  // opaque handle to CUlinkStateImpl

// CUDA memory types
enum CUmemorytype {
  CU_MEMORYTYPE_HOST = 1,
  CU_MEMORYTYPE_DEVICE = 2,
  CU_MEMORYTYPE_ARRAY = 3,
  CU_MEMORYTYPE_UNIFIED = 4
};

#define VGRE_CUDRV_ERROR(name, value, message) [[maybe_unused]] static constexpr CUresult name = value;
#include "vgre/api/cuda_errors.def"

// The two APIs share their error numbers; a runtime code the driver does not have is "unknown".
[[maybe_unused]] static CUresult toCU(vgre::api::cudaError_t err) {
  switch (err) {
#define VGRE_CUDRV_ERROR(name, value, message) case value: return name;
#include "vgre/api/cuda_errors.def"
  case vgre::api::cudaErrorInvalidDeviceFunction:
    return CUDA_ERROR_INVALID_HANDLE;
  case vgre::api::cudaErrorInvalidSymbol:
    return CUDA_ERROR_NOT_FOUND;
  case vgre::api::cudaErrorInvalidPitchValue:
  case vgre::api::cudaErrorInvalidChannelDescriptor:
  case vgre::api::cudaErrorInvalidMemcpyDirection:
  case vgre::api::cudaErrorInvalidFilterSetting:
    return CUDA_ERROR_INVALID_VALUE;
  default:
    return CUDA_ERROR_UNKNOWN;
  }
}

// ── Arrays, as cuda.h describes them ─────────────────────────────────────────

enum CUarray_format : int {
    CU_AD_FORMAT_UNSIGNED_INT8  = 0x01,
    CU_AD_FORMAT_UNSIGNED_INT16 = 0x02,
    CU_AD_FORMAT_UNSIGNED_INT32 = 0x03,
    CU_AD_FORMAT_SIGNED_INT8    = 0x08,
    CU_AD_FORMAT_SIGNED_INT16   = 0x09,
    CU_AD_FORMAT_SIGNED_INT32   = 0x0a,
    CU_AD_FORMAT_HALF           = 0x10,
    CU_AD_FORMAT_FLOAT          = 0x20,
    CU_AD_FORMAT_UNORM_INT8X1   = 0xc0,   // X2, X4 follow; then 16-bit, then both SNORM
    CU_AD_FORMAT_SNORM_INT16X4  = 0xcb,
};

struct CUDA_ARRAY_DESCRIPTOR {
    size_t Width;
    size_t Height;
    CUarray_format Format;
    unsigned int NumChannels;
};
struct CUDA_ARRAY3D_DESCRIPTOR {
    size_t Width;
    size_t Height;
    size_t Depth;
    CUarray_format Format;
    unsigned int NumChannels;
    unsigned int Flags;
};

// The runtime API's channel description of a driver format. CUDA_ERROR_NOT_SUPPORTED for
// the block-compressed, video and 10-bit formats, CUDA_ERROR_INVALID_VALUE for no format.
CUresult vgreChannelDesc(CUarray_format format, unsigned int channels, vgre::api::cudaChannelFormatDesc &desc);

// Frees the texture and surface references cuModuleGetTexRef / cuModuleGetSurfRef made.
void vgreReleaseModuleReferences(CUmodule module);

// ── Copies ───────────────────────────────────────────────────────────────────

struct CUDA_MEMCPY3D {
  size_t srcXInBytes, srcY, srcZ;
  size_t srcLOD;
  CUmemorytype srcMemoryType;
  const void *srcHost;
  CUdeviceptr srcDevice;
  CUarray srcArray;
  void *srcContext;         // CUDA_MEMCPY3D: reserved0; CUDA_MEMCPY3D_PEER: a CUcontext
  size_t srcPitch;
  size_t srcHeight;
  size_t dstXInBytes, dstY, dstZ;
  size_t dstLOD;
  CUmemorytype dstMemoryType;
  void *dstHost;
  CUdeviceptr dstDevice;
  CUarray dstArray;
  void *dstContext;
  size_t dstPitch;
  size_t dstHeight;
  size_t WidthInBytes;
  size_t Height;
  size_t Depth;
};
using CUDA_MEMCPY3D_PEER = CUDA_MEMCPY3D;   // every context's memory is in one address space
static_assert(sizeof(CUDA_MEMCPY3D) == 200, "cuda.h's struct");

} // extern "C"

// The runtime API's description of the same copy, and back.
CUresult vgreRuntimeCopy(const CUDA_MEMCPY3D *p, vgre::api::cudaMemcpy3DParms &out);
CUDA_MEMCPY3D vgreDriverCopy(const vgre::api::cudaMemcpy3DParms &p);

// ── Memory operations of a stream ────────────────────────────────────────────

union CUstreamBatchMemOpParams {
  int operation;   // 1, 4: wait for 32, 64 bits; 2, 5: write them; 3: flush remote writes; 6: barrier
  struct {
    int operation;
    CUdeviceptr address;
    union { unsigned int value; unsigned long long value64; };
    unsigned int flags;
    CUdeviceptr alias;
  } value;
  unsigned long long pad[6];
};
static_assert(sizeof(CUstreamBatchMemOpParams) == 48, "cuda.h's union");

struct CUDA_BATCH_MEM_OP_NODE_PARAMS {
  CUcontext ctx;
  unsigned int count;
  CUstreamBatchMemOpParams *paramArray;
  unsigned int flags;
};
// A graph node of them, which keeps a copy. All are checked before any is run.
CUresult vgreBatchMemOpNode(const CUDA_BATCH_MEM_OP_NODE_PARAMS *params, vgre::core::GraphNode &out);
CUresult vgreBatchMemOpNodeParams(const vgre::core::GraphNode &node, CUDA_BATCH_MEM_OP_NODE_PARAMS &out);
