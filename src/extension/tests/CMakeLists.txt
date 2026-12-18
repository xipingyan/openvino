# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
#

if(NOT TARGET gtest_main)
    message(STATUS "runtime extension tests are skipped: gtest_main target is not available")
    return()
endif()

#
# Protocol mocks: libraries that follow or violate the C ABI handshake (mocks/protocol)
#
# CONCURRENT, SYMLINK and PINNED are extra well-formed libraries with their own counters, so that the tests of the registry
# that assert "phase 2 ran exactly once" hold whatever the order of the tests (each starts with create_calls == 0).
set(OV_EXT_MOCK_KINDS OK OV_NEXT_MINOR OV_PREV_MAJOR OV_PREV_RELEASE ABI_MAJOR ABI_MINOR TOOLCHAIN SMALL_STRUCT
    PRE_RELEASE_CREATE_ONLY QUERY_ONLY CREATE_FAIL LEGACY CONCURRENT SYMLINK PINNED)

set(OV_EXT_MOCK_TARGETS)

# The previous release N-1 that mocks/sdk_prev stands for (see mocks/sdk_prev/README.md; placeholder until the real tag exists).
set(OV_EXT_PREV_RELEASE_VERSION_DEFINITIONS OV_EXT_PREV_RELEASE_MAJOR=2026 OV_EXT_PREV_RELEASE_MINOR=3 OV_EXT_PREV_RELEASE_PATCH=0)
foreach(kind IN LISTS OV_EXT_MOCK_KINDS)
    string(TOLOWER ${kind} kind_lower)
    set(mock_target ov_runtime_ext_mock_${kind_lower})
    add_library(${mock_target} MODULE ${CMAKE_CURRENT_SOURCE_DIR}/mocks/protocol/mock_extension.cpp)
    # Every mock reports a distinct extension_name, so that a well-formed library never collides with another one (the
    # duplicate-name mocks below report the same name on purpose).
    target_compile_definitions(${mock_target} PRIVATE
        MOCK_KIND_${kind}
        MOCK_EXTENSION_NAME="ov_runtime_ext_mock_${kind_lower}"
        ${OV_EXT_PREV_RELEASE_VERSION_DEFINITIONS})
    target_link_libraries(${mock_target} PRIVATE openvino::runtime openvino::core::dev)
    set_target_properties(${mock_target} PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/mocks
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/mocks)
    list(APPEND OV_EXT_MOCK_TARGETS ${mock_target})
endforeach()

#
# Duplicate-name mocks: the same extension library built twice as two different files (two different inodes), which is
# what a Windows installation with two copies of the same DLL in different directories, or a copied library on Linux,
# looks like. Both report the same extension_name, the registry must refuse the second one (see test_handshake.cpp).
#
set(OV_EXT_DUPLICATE_NAME_MOCKS)
foreach(suffix IN ITEMS a b)
    set(dup_target ov_runtime_ext_mock_duplicate_${suffix})
    set(dup_output ov_runtime_ext_mock_duplicate_${suffix})
    add_library(${dup_target} MODULE ${CMAKE_CURRENT_SOURCE_DIR}/mocks/protocol/mock_extension.cpp)
    target_compile_definitions(${dup_target} PRIVATE
        MOCK_KIND_OK
        MOCK_EXTENSION_NAME="ov_runtime_ext_mock_duplicate")
    target_link_libraries(${dup_target} PRIVATE openvino::runtime openvino::core::dev)
    set_target_properties(${dup_target} PROPERTIES
        OUTPUT_NAME ${dup_output}
        LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/mocks
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/mocks)
    list(APPEND OV_EXT_MOCK_TARGETS ${dup_target})
    list(APPEND OV_EXT_DUPLICATE_NAME_MOCKS ${dup_target})
endforeach()

#
# Complex mock: a legitimate extension with multi-input / multi-output / multi-stage GPU operations and a plugin pass
# (mocks/complex, loaded with mock_library("pair"))
#
set(pair_target ov_runtime_ext_mock_pair)
add_library(${pair_target} MODULE ${CMAKE_CURRENT_SOURCE_DIR}/mocks/complex/pair_extension.cpp)
target_link_libraries(${pair_target} PRIVATE openvino::runtime openvino::runtime::dev)
set_target_properties(${pair_target} PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/mocks
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/mocks)
list(APPEND OV_EXT_MOCK_TARGETS ${pair_target})

#
# Functional tests: consume the extension like any OpenVINO user (IR, plugins) and
# depend on OpenVINO only. They must not include or compile extension sources.
#
set(TEST_TARGET ov_runtime_extension_tests)
add_executable(${TEST_TARGET}
    ${CMAKE_CURRENT_SOURCE_DIR}/test_utils.hpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_attributes_helper.hpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_handshake.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_discovery.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_public_op.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_lifecycle.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_loaders.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_multi_io.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_derived_op_gpu.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_ext_scale_add_gpu.cpp)

target_link_libraries(${TEST_TARGET} PRIVATE gtest_main openvino::runtime openvino::runtime::dev openvino::util)
add_dependencies(${TEST_TARGET} ${TARGET_NAME} ${OV_EXT_MOCK_TARGETS})

target_compile_definitions(${TEST_TARGET} PRIVATE
    ${OV_EXT_PREV_RELEASE_VERSION_DEFINITIONS}
    OV_EXT_LIBRARY_PATH="$<TARGET_FILE:${TARGET_NAME}>"
    OV_EXT_LIBRARY_SONAME="$<TARGET_SONAME_FILE_NAME:${TARGET_NAME}>"
    OV_EXT_DUPLICATE_A_PATH="$<TARGET_FILE:ov_runtime_ext_mock_duplicate_a>"
    OV_EXT_DUPLICATE_B_PATH="$<TARGET_FILE:ov_runtime_ext_mock_duplicate_b>"
    OV_EXT_MOCK_DIR="${CMAKE_CURRENT_BINARY_DIR}/mocks"
    OV_EXT_MOCK_PREFIX="${CMAKE_SHARED_MODULE_PREFIX}"
    OV_EXT_MOCK_SUFFIX="${CMAKE_SHARED_MODULE_SUFFIX}")

install(TARGETS ${TEST_TARGET} RUNTIME DESTINATION tests COMPONENT tests EXCLUDE_FROM_ALL)

#
# Developer API test (UT-DEVAPI): uses the developer API header and links the library like a consumer outside this
# repository does (openvino::runtime::extension); it compiles no extension source and does not use the dev API of OpenVINO.
#
set(DEVAPI_TEST_TARGET ov_runtime_extension_devapi_tests)
add_executable(${DEVAPI_TEST_TARGET} ${CMAKE_CURRENT_SOURCE_DIR}/test_dev_api.cpp)
target_link_libraries(${DEVAPI_TEST_TARGET} PRIVATE gtest_main openvino::runtime::extension)
target_compile_definitions(${DEVAPI_TEST_TARGET} PRIVATE OV_EXT_LIBRARY_PATH="$<TARGET_FILE:${TARGET_NAME}>")
install(TARGETS ${DEVAPI_TEST_TARGET} RUNTIME DESTINATION tests COMPONENT tests EXCLUDE_FROM_ALL)

#
# Header tests (UT-HDR): every developer API header compiles on its own, with the OpenVINO public headers and the include
# directory of the developer API only (no src/, no OpenVINO dev API).
#
file(GLOB_RECURSE OV_EXT_DEV_API_HEADERS CONFIGURE_DEPENDS ${OV_EXT_ROOT}/include/openvino/extension/dev/*.hpp)
set(OV_EXT_HDR_SOURCES)
foreach(header IN LISTS OV_EXT_DEV_API_HEADERS)
    file(RELATIVE_PATH header_rel ${OV_EXT_ROOT}/include ${header})
    string(MAKE_C_IDENTIFIER ${header_rel} header_id)
    set(header_source ${CMAKE_CURRENT_BINARY_DIR}/header_tests/${header_id}.cpp)
    file(WRITE ${header_source} "#include \"${header_rel}\"\n")
    list(APPEND OV_EXT_HDR_SOURCES ${header_source})
endforeach()
add_library(${TARGET_NAME}_header_tests OBJECT ${OV_EXT_HDR_SOURCES})
target_include_directories(${TARGET_NAME}_header_tests PRIVATE ${OV_EXT_ROOT}/include)
target_link_libraries(${TARGET_NAME}_header_tests PRIVATE openvino::runtime)
# Consumer view: the library symbols are imported (OPENVINO_RUNTIME_EXTENSION_EXPORTS is not defined).

#
# Unit tests: white-box tests of the extension implementation (no GPU, no extension library required). They link the
# OBJECT library with the implementation (the same objects as the shared library) and not the shared library, so that a
# process contains one copy of the operation, provider and pass code.
#
set(UNIT_TEST_TARGET ov_runtime_extension_unit_tests)
add_executable(${UNIT_TEST_TARGET}
    ${CMAKE_CURRENT_SOURCE_DIR}/test_provider_logic.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_spi_binding.cpp)

target_link_libraries(${UNIT_TEST_TARGET} PRIVATE gtest_main ${OBJS_TARGET})
add_dependencies(${UNIT_TEST_TARGET} ${TARGET_NAME}_kernels ${TARGET_NAME}_header_tests)

install(TARGETS ${UNIT_TEST_TARGET} RUNTIME DESTINATION tests COMPONENT tests EXCLUDE_FROM_ALL)

#
# N-1 mock (UT-N1): the same extension sources and the same white-box tests, compiled against the frozen SPI of the
# previous release (mocks/sdk_prev). The snapshot directory comes first in the include path, so the SPI headers are the
# frozen ones while every other header is still the one of this tree. See mocks/sdk_prev/README.md for the limits.
#
set(SDK_PREV_INCLUDE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/mocks/sdk_prev/include)
set(PREV_OBJS_TARGET ${TARGET_NAME}_prev_objs)
add_library(${PREV_OBJS_TARGET} OBJECT ${OV_EXT_IMPL_SOURCES})
add_dependencies(${PREV_OBJS_TARGET} ${TARGET_NAME}_kernels)
target_include_directories(${PREV_OBJS_TARGET} BEFORE PUBLIC ${SDK_PREV_INCLUDE_DIR})
target_include_directories(${PREV_OBJS_TARGET} PUBLIC
    ${OV_EXT_ROOT}/include
    ${OV_EXT_ROOT}/src
    ${OV_EXT_ROOT}/src/gpu
    ${OV_EXT_GENERATED_DIR})
target_link_libraries(${PREV_OBJS_TARGET} PUBLIC openvino::runtime openvino::runtime::dev)
target_compile_definitions(${PREV_OBJS_TARGET} PUBLIC OPENVINO_RUNTIME_EXTENSION_EXPORTS)
target_compile_definitions(${PREV_OBJS_TARGET} PRIVATE ${OV_EXT_VERSION_DEFINITION})
set_target_properties(${PREV_OBJS_TARGET} PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON)

set(PREV_TEST_TARGET ov_runtime_extension_prev_spi_tests)
add_executable(${PREV_TEST_TARGET}
    ${CMAKE_CURRENT_SOURCE_DIR}/test_provider_logic.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_spi_binding.cpp)
target_include_directories(${PREV_TEST_TARGET} BEFORE PRIVATE ${SDK_PREV_INCLUDE_DIR})
target_link_libraries(${PREV_TEST_TARGET} PRIVATE gtest_main ${PREV_OBJS_TARGET})
install(TARGETS ${PREV_TEST_TARGET} RUNTIME DESTINATION tests COMPONENT tests EXCLUDE_FROM_ALL)
