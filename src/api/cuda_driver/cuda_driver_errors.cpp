// CUDA Driver API — error strings, profiler

#include "vgre/core/device_residency.h"
#include "cuda_driver_internal.h"
#include "vgre/advanced/runtime_profiler.h"
#include "vgre/api/vgre_c_api.h"
#include "vgre/common/logger.h"
#include <string>

extern "C" {

CUresult cuGetErrorName(CUresult error, const char **pStr) {
  if (!pStr) return CUDA_ERROR_INVALID_VALUE;
  switch (error) {
#define VGRE_CUDRV_ERROR(name, value, message) case value: *pStr = #name; return CUDA_SUCCESS;
#include "vgre/api/cuda_errors.def"
    default: *pStr = nullptr; return CUDA_ERROR_INVALID_VALUE;
  }
}

CUresult cuGetErrorString(CUresult error, const char **pStr) {
  if (!pStr) return CUDA_ERROR_INVALID_VALUE;
  switch (error) {
#define VGRE_CUDRV_ERROR(name, value, message) case value: *pStr = message; return CUDA_SUCCESS;
#include "vgre/api/cuda_errors.def"
    default: *pStr = nullptr; return CUDA_ERROR_INVALID_VALUE;
  }
}

CUresult cuProfilerStart(void) {
  VGRE_HOST_ACCESS();
  auto &prof = vgre::advanced::RuntimeProfiler::instance();
  prof.setEnabled(true);
  const char *dumpPath = vgre_get_config("VGRE_PROFILER_DUMP");
  VGRE_LOG_INFO("CUDriver", std::string("cuProfilerStart(): profiling enabled") +
                (dumpPath && dumpPath[0] ? std::string(" (dump=") + dumpPath + ")" : ""));
  return CUDA_SUCCESS;
}

CUresult cuProfilerStop(void) {
  VGRE_HOST_ACCESS();
  auto &prof = vgre::advanced::RuntimeProfiler::instance();
  prof.setEnabled(false);
  const char *dumpPath = vgre_get_config("VGRE_PROFILER_DUMP");
  if (dumpPath && dumpPath[0]) {
    prof.exportToFile(std::string(dumpPath));
    VGRE_LOG_INFO("CUDriver", std::string("cuProfilerStop(): profiler dumped to ") + dumpPath);
  } else {
    VGRE_LOG_INFO("CUDriver", "cuProfilerStop(): profiling disabled");
  }
  return CUDA_SUCCESS;
}

} // extern "C"
