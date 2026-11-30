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
# Sources: derived from the directory layout, so a new file needs no edit here. CONFIGURE_DEPENDS re-runs the glob at
# build time and regenerates the build system when a file is added or removed.
#
file(GLOB_RECURSE OV_EXT_SOURCES CONFIGURE_DEPENDS ${OV_EXT_ROOT}/src/*.cpp)
file(GLOB_RECURSE OV_EXT_KERNELS CONFIGURE_DEPENDS ${OV_EXT_ROOT}/src/gpu/*/kernels/ocl/*.cl ${OV_EXT_ROOT}/src/gpu/*/kernels/cm/*.cm)
# Private kernel headers (e.g. src/gpu/ve1/kernels/cm/include) are inlined into the kernels that include them. They are
# part of src/, so they contribute to kernels::sources_hash as well.
file(GLOB_RECURSE OV_EXT_KERNEL_HEADERS CONFIGURE_DEPENDS ${OV_EXT_ROOT}/src/gpu/*/kernels/*/include/*.hpp)
set(embed_include_args)
foreach(header IN LISTS OV_EXT_KERNEL_HEADERS)
    get_filename_component(header_dir ${header} DIRECTORY)
    list(APPEND embed_include_dirs ${header_dir})
endforeach()
list(REMOVE_DUPLICATES embed_include_dirs)
foreach(dir IN LISTS embed_include_dirs)
    list(APPEND embed_include_args --include-dir ${dir})
endforeach()
# Every file of the library (sources, headers, kernels) contributes to kernels::sources_hash.
file(GLOB_RECURSE OV_EXT_HASH_INPUTS CONFIGURE_DEPENDS ${OV_EXT_ROOT}/src/* ${OV_EXT_ROOT}/include/*)

#
# Kernel sources -> self-contained C++ strings (+ content hash)
#
set(OV_EXT_GENERATED_DIR ${CMAKE_CURRENT_BINARY_DIR}/generated)
set(OV_EXT_EMBEDDED_HEADER ${OV_EXT_GENERATED_DIR}/embedded_kernels.hpp)

# kernels::sources_hash is part of the provider content_hash: GPU compiled models cached with another version of the
# passes / providers are recompiled. embed_kernels.py hashes every file under src/ and include/ (relative path and
# content, in sorted order), so a file that is included by a source but not otherwise listed is covered as well.

add_custom_command(
    OUTPUT ${OV_EXT_EMBEDDED_HEADER}
    COMMAND ${Python3_EXECUTABLE} ${OV_EXT_ROOT}/cmake/embed_kernels.py
            --out ${OV_EXT_EMBEDDED_HEADER}
            --namespace ov::op::extension::gpu::kernels
            ${embed_include_args}
            --hash-dir ${OV_EXT_ROOT}/src
            --hash-dir ${OV_EXT_ROOT}/include
            ${OV_EXT_KERNELS}
    DEPENDS ${OV_EXT_ROOT}/cmake/embed_kernels.py ${OV_EXT_HASH_INPUTS}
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

# In-tree the library is built into <dir of libopenvino>/openvino_extensions. It is never loaded implicitly:
# load it with ov::Core::add_extension() (e.g. benchmark_app -extensions <path>).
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

#
# Checks (ctest -L OV_EXT): op completeness, dependency red lines and the sources_hash coverage test.
#
if(OV_EXT_STANDALONE)
    enable_testing()
endif()
add_test(NAME ov_ext_op_completeness
         COMMAND ${Python3_EXECUTABLE} ${OV_EXT_ROOT}/tools/check_op_completeness.py)
add_test(NAME ov_ext_purity_ext_includes
         COMMAND ${Python3_EXECUTABLE} ${OV_EXT_ROOT}/tools/check_purity.py --ext-includes --no-version-ifs)
add_test(NAME ov_ext_purity_ov_tree
         COMMAND ${Python3_EXECUTABLE} ${OV_EXT_ROOT}/tools/check_purity.py --ov-tree)
add_test(NAME ov_ext_embed_kernels_hash
         COMMAND ${Python3_EXECUTABLE} ${OV_EXT_ROOT}/tools/test_embed_kernels.py)
set_tests_properties(ov_ext_op_completeness ov_ext_purity_ext_includes ov_ext_purity_ov_tree ov_ext_embed_kernels_hash
                     PROPERTIES LABELS OV_EXT)

if(ENABLE_TESTS OR OV_EXT_STANDALONE)
    add_subdirectory(tests)
endif()
