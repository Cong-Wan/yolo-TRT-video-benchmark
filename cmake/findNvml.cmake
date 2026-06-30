#[[
Author: wilbur
Version: 1.0
Date: 2026-06-27
Description: 查找 NVML 头文件 (nvml.h) 与库 (libnvidia-ml.so)，找不到则配置失败。
]]

include(FindPackageHandleStandardArgs)

find_path(NVML_INCLUDE_DIR
    NAMES nvml.h
    HINTS /usr/local/cuda-12.6/targets/x86_64-linux/include
    NO_DEFAULT_PATH)

find_library(NVML_LIBRARY
    NAMES nvidia-ml
    HINTS /usr/lib/x86_64-linux-gnu
    NO_DEFAULT_PATH)

find_package_handle_standard_args(NVML
    REQUIRED_VARS NVML_INCLUDE_DIR NVML_LIBRARY)

if(NVML_FOUND AND NOT TARGET NVML::NVML)
    add_library(NVML::NVML UNKNOWN IMPORTED)
    set_target_properties(NVML::NVML PROPERTIES
        IMPORTED_LOCATION "${NVML_LIBRARY}"
        INTERFACE_INCLUDE_DIRECTORIES "${NVML_INCLUDE_DIR}")
endif()

mark_as_advanced(NVML_INCLUDE_DIR NVML_LIBRARY)
