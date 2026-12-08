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
set(OV_EXT_MOCK_KINDS OK OV_NEXT_MINOR OV_PREV_MAJOR ABI_MAJOR ABI_MINOR TOOLCHAIN SMALL_STRUCT ENTRY_ERROR LEGACY)
set(OV_EXT_MOCK_TARGETS)
foreach(kind IN LISTS OV_EXT_MOCK_KINDS)
    string(TOLOWER ${kind} kind_lower)
    set(mock_target ov_runtime_ext_mock_${kind_lower})
    add_library(${mock_target} MODULE ${CMAKE_CURRENT_SOURCE_DIR}/mocks/protocol/mock_extension.cpp)
    target_compile_definitions(${mock_target} PRIVATE MOCK_KIND_${kind})
    target_link_libraries(${mock_target} PRIVATE openvino::runtime)
    set_target_properties(${mock_target} PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/mocks
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/mocks)
    list(APPEND OV_EXT_MOCK_TARGETS ${mock_target})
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
# Functional tests: consume the extension like any OpenVINO user (IR, ov::create_op dev API, plugins) and
# depend on OpenVINO only. They must not include or compile extension sources.
#
set(TEST_TARGET ov_runtime_extension_tests)
add_executable(${TEST_TARGET}
    ${CMAKE_CURRENT_SOURCE_DIR}/test_utils.hpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_handshake.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_discovery.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_public_op.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_lifecycle.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_multi_io.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_derived_op_gpu.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_flashvsr_model_smoke.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_ext_scale_add_gpu.cpp)

target_link_libraries(${TEST_TARGET} PRIVATE gtest_main openvino::runtime openvino::runtime::dev openvino::util)
add_dependencies(${TEST_TARGET} ${TARGET_NAME} ${OV_EXT_MOCK_TARGETS})

target_compile_definitions(${TEST_TARGET} PRIVATE
    OV_EXT_LIBRARY_PATH="$<TARGET_FILE:${TARGET_NAME}>"
    OV_EXT_MOCK_DIR="${CMAKE_CURRENT_BINARY_DIR}/mocks"
    OV_EXT_MOCK_PREFIX="${CMAKE_SHARED_MODULE_PREFIX}"
    OV_EXT_MOCK_SUFFIX="${CMAKE_SHARED_MODULE_SUFFIX}")

install(TARGETS ${TEST_TARGET} RUNTIME DESTINATION tests COMPONENT tests EXCLUDE_FROM_ALL)

#
# Unit tests: white-box tests of the extension sources (no GPU, no extension library required).
#
set(UNIT_TEST_TARGET ov_runtime_extension_unit_tests)
add_executable(${UNIT_TEST_TARGET}
    ${CMAKE_CURRENT_SOURCE_DIR}/test_provider_logic.cpp
    ${OV_EXT_ROOT}/src/ops/ve1/ext_scale_add.cpp
    ${OV_EXT_ROOT}/src/gpu/ve1/providers/ext_scale_add_provider.cpp
    ${OV_EXT_ROOT}/src/gpu/ve1/passes/fuse_scale_add.cpp
    ${OV_EXT_ROOT}/src/gpu/ve1/passes/fuse_scale_add_relu.cpp)

target_include_directories(${UNIT_TEST_TARGET} PRIVATE
    ${OV_EXT_ROOT}/include
    ${OV_EXT_ROOT}/src
    ${OV_EXT_ROOT}/src/gpu
    ${OV_EXT_GENERATED_DIR})

target_link_libraries(${UNIT_TEST_TARGET} PRIVATE gtest_main openvino::runtime openvino::runtime::dev)
add_dependencies(${UNIT_TEST_TARGET} ${TARGET_NAME}_kernels)

install(TARGETS ${UNIT_TEST_TARGET} RUNTIME DESTINATION tests COMPONENT tests EXCLUDE_FROM_ALL)

#
# FlashVSR operation tests: they build models with the ve1 BlockSparseAttention / DraftBlockMask classes and compare
# the GPU result with the reference implementation, so they compile the operation sources (white-box) and load the
# extension library for the GPU provider.
#
set(FLASHVSR_TEST_TARGET ov_runtime_extension_flashvsr_tests)
add_executable(${FLASHVSR_TEST_TARGET}
    ${CMAKE_CURRENT_SOURCE_DIR}/test_utils.hpp
    ${CMAKE_CURRENT_SOURCE_DIR}/flashvsr_test_utils.hpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_flashvsr_ops.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_flashvsr_ops_gpu.cpp
    ${OV_EXT_ROOT}/src/ops/ve1/block_sparse_attention.cpp
    ${OV_EXT_ROOT}/src/ops/ve1/draft_block_mask.cpp)

target_include_directories(${FLASHVSR_TEST_TARGET} PRIVATE
    ${OV_EXT_ROOT}/include
    ${OV_EXT_ROOT}/src)

target_link_libraries(${FLASHVSR_TEST_TARGET} PRIVATE gtest_main openvino::runtime openvino::runtime::dev openvino::util)
add_dependencies(${FLASHVSR_TEST_TARGET} ${TARGET_NAME})

target_compile_definitions(${FLASHVSR_TEST_TARGET} PRIVATE
    OV_EXT_LIBRARY_PATH="$<TARGET_FILE:${TARGET_NAME}>"
    OV_EXT_MOCK_DIR="${CMAKE_CURRENT_BINARY_DIR}/mocks"
    OV_EXT_MOCK_PREFIX="${CMAKE_SHARED_MODULE_PREFIX}"
    OV_EXT_MOCK_SUFFIX="${CMAKE_SHARED_MODULE_SUFFIX}")

install(TARGETS ${FLASHVSR_TEST_TARGET} RUNTIME DESTINATION tests COMPONENT tests EXCLUDE_FROM_ALL)
