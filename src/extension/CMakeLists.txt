# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
#
# OpenVINO runtime extension (src/extension).
#
# In-tree:     cmake -S <openvino> -B build -DENABLE_OV_RUNTIME_EXTENSION=ON
# Standalone:  cmake -S <openvino>/src/extension -B build_ext \
#                    -DOpenVINODeveloperPackage_DIR=<ov install>/developer_package/cmake
#
# The library depends on OpenVINO only (openvino::runtime + dev API headers); OpenVINO never depends on it.

cmake_minimum_required(VERSION 3.16)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(openvino_runtime_extension LANGUAGES CXX)
    if(NOT DEFINED CMAKE_CXX_STANDARD)
        set(CMAKE_CXX_STANDARD 20)
    endif()
    set(OV_EXT_STANDALONE ON)
    find_package(OpenVINODeveloperPackage REQUIRED)
else()
    set(OV_EXT_STANDALONE OFF)
endif()

find_package(Python3 REQUIRED COMPONENTS Interpreter)

set(TARGET_NAME openvino_runtime_extension)
set(OV_EXT_ROOT ${CMAKE_CURRENT_SOURCE_DIR})

if(DEFINED OpenVINO_VERSION AND NOT OpenVINO_VERSION STREQUAL "")
    set(OV_EXT_VERSION "${OpenVINO_VERSION}")
else()
    set(OV_EXT_VERSION "unknown")
endif()

#
# Sources
#
set(OV_EXT_SOURCES
    ${OV_EXT_ROOT}/src/extension_entry.cpp
    ${OV_EXT_ROOT}/src/ops/ve1/ext_scale_add.cpp
    ${OV_EXT_ROOT}/src/ops/ve1/block_sparse_attention.cpp
    ${OV_EXT_ROOT}/src/ops/ve1/draft_block_mask.cpp
    ${OV_EXT_ROOT}/src/gpu/gpu_runtime_kernel_extension.cpp
    ${OV_EXT_ROOT}/src/gpu/providers/ext_scale_add_provider.cpp
    ${OV_EXT_ROOT}/src/gpu/providers/block_sparse_attention_provider.cpp
    ${OV_EXT_ROOT}/src/gpu/providers/draft_block_mask_provider.cpp
    ${OV_EXT_ROOT}/src/gpu/passes/fuse_scale_add.cpp)
set(OV_EXT_HEADERS
    ${OV_EXT_ROOT}/include/openvino/op/extension/ve1/ext_scale_add.hpp
    ${OV_EXT_ROOT}/include/openvino/op/extension/ve1/block_sparse_attention.hpp
    ${OV_EXT_ROOT}/include/openvino/op/extension/ve1/draft_block_mask.hpp
    ${OV_EXT_ROOT}/src/ops/legacy_alias.hpp
    ${OV_EXT_ROOT}/src/ops/common/block_sparse_attention_shape_inference.hpp
    ${OV_EXT_ROOT}/src/ops/common/draft_block_mask_shape_inference.hpp
    ${OV_EXT_ROOT}/src/ops/common/shape_infer_utils.hpp
    ${OV_EXT_ROOT}/src/ops/reference/block_sparse_attention.hpp
    ${OV_EXT_ROOT}/src/ops/reference/draft_block_mask.hpp
    ${OV_EXT_ROOT}/src/gpu/gpu_runtime_kernel_extension.hpp
    ${OV_EXT_ROOT}/src/gpu/providers/attribute_collector.hpp
    ${OV_EXT_ROOT}/src/gpu/providers/cm_provider_utils.hpp
    ${OV_EXT_ROOT}/src/gpu/providers/ext_scale_add_provider.hpp
    ${OV_EXT_ROOT}/src/gpu/providers/block_sparse_attention_provider.hpp
    ${OV_EXT_ROOT}/src/gpu/providers/draft_block_mask_provider.hpp
    ${OV_EXT_ROOT}/src/gpu/passes/fuse_scale_add.hpp)

#
# Kernel sources -> self-contained C++ strings (+ content hash)
#
set(OV_EXT_KERNELS
    ${OV_EXT_ROOT}/src/gpu/kernels/ocl/ext_scale_add.cl
    ${OV_EXT_ROOT}/src/gpu/kernels/cm/block_sparse_attention_prefill.cm
    ${OV_EXT_ROOT}/src/gpu/kernels/cm/block_sparse_attention_prefill_multisource.cm
    ${OV_EXT_ROOT}/src/gpu/kernels/cm/block_sparse_attention_decode.cm
    ${OV_EXT_ROOT}/src/gpu/kernels/cm/block_sparse_attention_decode_finalization.cm
    ${OV_EXT_ROOT}/src/gpu/kernels/cm/block_sparse_attention_cache_write.cm
    ${OV_EXT_ROOT}/src/gpu/kernels/cm/draft_block_mask_pool.cm
    ${OV_EXT_ROOT}/src/gpu/kernels/cm/draft_block_mask_score_softmax.cm
    ${OV_EXT_ROOT}/src/gpu/kernels/cm/draft_block_mask_topk_mask.cm)
set(OV_EXT_KERNEL_INCLUDE_DIRS
    ${OV_EXT_ROOT}/src/gpu/kernels/cm/include)
set(OV_EXT_GENERATED_DIR ${CMAKE_CURRENT_BINARY_DIR}/generated)
set(OV_EXT_EMBEDDED_HEADER ${OV_EXT_GENERATED_DIR}/embedded_kernels.hpp)

set(embed_include_args)
foreach(dir IN LISTS OV_EXT_KERNEL_INCLUDE_DIRS)
    list(APPEND embed_include_args --include-dir ${dir})
endforeach()
# Private kernel headers (explicit list, no GLOB). They are inlined into the embedded sources.
set(OV_EXT_KERNEL_HEADERS
    ${OV_EXT_ROOT}/src/gpu/kernels/cm/include/rtext_bsa_attention_layout.hpp
    ${OV_EXT_ROOT}/src/gpu/kernels/cm/include/rtext_cm_attention_common.hpp
    ${OV_EXT_ROOT}/src/gpu/kernels/cm/include/rtext_cm_int8_kv_decode.hpp
    ${OV_EXT_ROOT}/src/gpu/kernels/cm/include/rtext_cm_sdpa_common.hpp)
# Every source and header of the library contributes to kernels::sources_hash (GpuExtensionBinder::content_hash),
# so GPU compiled models cached with another version of the passes / providers are recompiled.
set(embed_hash_args)
foreach(file IN LISTS OV_EXT_SOURCES OV_EXT_HEADERS)
    list(APPEND embed_hash_args --hash-file ${file})
endforeach()

add_custom_command(
    OUTPUT ${OV_EXT_EMBEDDED_HEADER}
    COMMAND ${Python3_EXECUTABLE} ${OV_EXT_ROOT}/cmake/embed_kernels.py
            --out ${OV_EXT_EMBEDDED_HEADER}
            --namespace ov::op::extension::gpu::kernels
            ${embed_include_args}
            ${embed_hash_args}
            ${OV_EXT_KERNELS}
    DEPENDS ${OV_EXT_ROOT}/cmake/embed_kernels.py ${OV_EXT_KERNELS} ${OV_EXT_KERNEL_HEADERS} ${OV_EXT_SOURCES} ${OV_EXT_HEADERS}
    COMMENT "Embedding runtime extension kernels"
    VERBATIM)
add_custom_target(${TARGET_NAME}_kernels DEPENDS ${OV_EXT_EMBEDDED_HEADER})

#
# Library
#
add_library(${TARGET_NAME} MODULE ${OV_EXT_SOURCES})
add_dependencies(${TARGET_NAME} ${TARGET_NAME}_kernels)

target_include_directories(${TARGET_NAME} PRIVATE
    ${OV_EXT_ROOT}/include
    ${OV_EXT_ROOT}/src
    ${OV_EXT_ROOT}/src/gpu
    ${OV_EXT_GENERATED_DIR})

target_link_libraries(${TARGET_NAME} PRIVATE openvino::runtime openvino::runtime::dev)

target_compile_definitions(${TARGET_NAME} PRIVATE OV_RUNTIME_EXTENSION_VERSION="${OV_EXT_VERSION}")

set_target_properties(${TARGET_NAME} PROPERTIES
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON)

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    # Export only ov_create_runtime_extensions and do not record unused dependencies (e.g. TBB from the dev targets).
    target_link_options(${TARGET_NAME} PRIVATE
        "LINKER:--version-script=${OV_EXT_ROOT}/cmake/version_script.map"
        "LINKER:--as-needed"
        "LINKER:--no-undefined")
    set_property(TARGET ${TARGET_NAME} APPEND PROPERTY LINK_DEPENDS ${OV_EXT_ROOT}/cmake/version_script.map)
endif()

# The library is placed in <dir of libopenvino>/openvino_extensions so that ov::Core discovers it automatically.
if(OV_EXT_STANDALONE)
    set(OV_EXT_OUTPUT_DIR ${CMAKE_BINARY_DIR}/openvino_extensions)
else()
    set(OV_EXT_OUTPUT_DIR $<TARGET_FILE_DIR:openvino>/openvino_extensions)
endif()
set_target_properties(${TARGET_NAME} PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY ${OV_EXT_OUTPUT_DIR}
    RUNTIME_OUTPUT_DIRECTORY ${OV_EXT_OUTPUT_DIR})

if(COMMAND ov_add_clang_format_target)
    ov_add_clang_format_target(${TARGET_NAME}_clang FOR_TARGETS ${TARGET_NAME})
endif()

#
# Install: separate component, no exported link target
#
if(OV_EXT_STANDALONE)
    set(OV_EXT_INSTALL_DIR lib/openvino_extensions)
elseif(DEFINED OV_CPACK_PLUGINSDIR)
    set(OV_EXT_INSTALL_DIR ${OV_CPACK_PLUGINSDIR}/openvino_extensions)
else()
    set(OV_EXT_INSTALL_DIR runtime/lib/openvino_extensions)
endif()
install(TARGETS ${TARGET_NAME}
        LIBRARY DESTINATION ${OV_EXT_INSTALL_DIR} COMPONENT runtime_extension EXCLUDE_FROM_ALL
        RUNTIME DESTINATION ${OV_EXT_INSTALL_DIR} COMPONENT runtime_extension EXCLUDE_FROM_ALL)

if(ENABLE_TESTS OR OV_EXT_STANDALONE)
    add_subdirectory(tests)
endif()
