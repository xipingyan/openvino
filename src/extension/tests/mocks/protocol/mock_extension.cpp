// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// Mock runtime extension libraries for the two-phase C ABI handshake tests. One library per MOCK_KIND_* definition.
//
// Owner of the observations of the registry calls of this library (libopenvino has no access to the objects of the
// library):
//  - the number of phase 2 calls and phase 2 calls after the first failure;
//  - the number of payload destructions.
// The counters live in the anonymous namespace of each mock .so, so every mock library has its own counters: the test
// executable reads them back through the ov_runtime_ext_mock_* accessors of the library under test.

#include <atomic>
#include <cstring>

#include "openvino/core/extension.hpp"
#include "openvino/core/extension_abi.h"
#include "openvino/core/runtime_extension.hpp"
#include "openvino/core/version.hpp"

#ifndef MOCK_EXTENSION_NAME
#    define MOCK_EXTENSION_NAME "mock_extension"
#endif

namespace {

std::atomic<uint32_t> g_create_calls{0};
std::atomic<uint32_t> g_create_calls_after_failure{0};
std::atomic<uint32_t> g_destroy_count{0};
std::atomic<bool> g_create_failed{false};

class DummyExtension : public ov::Extension {};

void mock_destroy_payload(void* payload) noexcept {
    delete static_cast<ov::detail::RuntimeExtensionPayload*>(payload);
    ++g_destroy_count;
}

void count_create_call() noexcept {
    ++g_create_calls;
    if (g_create_failed.load()) {
        ++g_create_calls_after_failure;
    }
}

#if !defined(MOCK_KIND_LEGACY) && !defined(MOCK_KIND_PRE_RELEASE_CREATE_ONLY)

int32_t mock_query_impl(OvRuntimeExtensionInfo* info) noexcept {
    if (!info) {
        return OV_EXT_STATUS_INVALID_ARGUMENT;
    }
    const uint32_t host_size = info->struct_size;
    if (host_size < static_cast<uint32_t>(OV_RUNTIME_EXTENSION_INFO_PREFIX_SIZE)) {
        return OV_EXT_STATUS_STRUCT_SIZE_TOO_SMALL;
    }
    std::memset(info, 0, host_size < sizeof(OvRuntimeExtensionInfo) ? host_size : sizeof(OvRuntimeExtensionInfo));
    const uint32_t written = host_size < sizeof(OvRuntimeExtensionInfo) ? host_size
                                                                       : static_cast<uint32_t>(sizeof(
                                                                             OvRuntimeExtensionInfo));
    info->struct_size = written;
    info->abi_major = OV_RUNTIME_EXTENSION_ABI_MAJOR;
    info->abi_minor = OV_RUNTIME_EXTENSION_ABI_MINOR;
    if (written < static_cast<uint32_t>(OV_RUNTIME_EXTENSION_INFO_PREFIX_SIZE)) {
        return OV_EXT_STATUS_OK;
    }
    info->ov_version_major = OPENVINO_VERSION_MAJOR;
    info->ov_version_minor = OPENVINO_VERSION_MINOR;
    info->ov_version_patch = OPENVINO_VERSION_PATCH;
    if (written < static_cast<uint32_t>(OV_RUNTIME_EXTENSION_INFO_V1_0_SIZE)) {
        return OV_EXT_STATUS_OK;
    }
    info->toolchain_abi_flags = ov_runtime_extension_current_toolchain_flags();
    info->compiler_id = ov_runtime_extension_current_compiler_id();
    info->capability_flags = OV_EXT_CAP_OPS;
    info->reserved = 0u;
    info->extension_name = MOCK_EXTENSION_NAME;
    info->extension_version = "0.0.0";
#    if defined(MOCK_KIND_OV_NEXT_MINOR)
    info->ov_version_minor += 1;
#    elif defined(MOCK_KIND_OV_PREV_MAJOR)
    info->ov_version_major -= 1;
#    elif defined(MOCK_KIND_OV_PREV_RELEASE)
    // A library built for the previous release N-1 (see mocks/sdk_prev/README.md).
    info->ov_version_major = OV_EXT_PREV_RELEASE_MAJOR;
    info->ov_version_minor = OV_EXT_PREV_RELEASE_MINOR;
    info->ov_version_patch = OV_EXT_PREV_RELEASE_PATCH;
#    elif defined(MOCK_KIND_ABI_MAJOR)
    info->abi_major += 1;
#    elif defined(MOCK_KIND_ABI_MINOR)
    info->abi_minor += 1;
#    elif defined(MOCK_KIND_TOOLCHAIN)
    info->toolchain_abi_flags ^= OV_EXT_TOOLCHAIN_DEBUG_CRT_MASK;
#    elif defined(MOCK_KIND_SMALL_STRUCT)
    info->struct_size = 16;
#    endif
    return OV_EXT_STATUS_OK;
}

#endif

#if !defined(MOCK_KIND_LEGACY)

int32_t mock_create_impl(OvRuntimeExtensionPayload* payload) noexcept {
    if (!payload || payload->struct_size < OV_RUNTIME_EXTENSION_PAYLOAD_V1_0_SIZE) {
        return OV_EXT_STATUS_STRUCT_SIZE_TOO_SMALL;
    }
    try {
        auto* created = new ov::detail::RuntimeExtensionPayload{{std::make_shared<DummyExtension>()}};
        payload->struct_size = static_cast<uint32_t>(sizeof(OvRuntimeExtensionPayload));
        payload->reserved = 0u;
        payload->extension_payload = created;
        payload->extension_count = created->extensions.size();
        payload->get_extension = [](void* raw, size_t index) noexcept -> void* {
            auto* typed = static_cast<ov::detail::RuntimeExtensionPayload*>(raw);
            return index < typed->extensions.size() ? typed->extensions[index].get() : nullptr;
        };
        payload->destroy_payload = &mock_destroy_payload;
        return OV_EXT_STATUS_OK;
    } catch (...) {
        return OV_EXT_STATUS_INTERNAL_ERROR;
    }
}

#endif

}  // namespace

/// Number of calls of the phase 2 entry point of this process (the registry calls it once per module).
OPENVINO_EXTENSION_C_API uint32_t ov_runtime_ext_mock_create_calls() {
    return g_create_calls.load();
}

/// Number of calls of the phase 2 entry point that happened after the first failed one (must stay 0).
OPENVINO_EXTENSION_C_API uint32_t ov_runtime_ext_mock_create_calls_after_failure() {
    return g_create_calls_after_failure.load();
}

/// Number of payload destructions performed by this library.
OPENVINO_EXTENSION_C_API int ov_runtime_ext_mock_destroy_count() {
    return g_destroy_count.load();
}

#if defined(MOCK_KIND_LEGACY)

OPENVINO_CREATE_EXTENSIONS(std::vector<ov::Extension::Ptr>({std::make_shared<DummyExtension>()}));

#elif defined(MOCK_KIND_PRE_RELEASE_CREATE_ONLY)

// A library built against the first, single-phase (pre-release) runtime extension ABI.
OPENVINO_EXTENSION_C_API int32_t ov_create_runtime_extensions(OvRuntimeExtensionPayload* payload) noexcept {
    count_create_call();
    return payload ? mock_create_impl(payload) : OV_EXT_STATUS_INVALID_ARGUMENT;
}

#elif defined(MOCK_KIND_QUERY_ONLY)

// An incomplete library: it identifies itself but cannot provide any extension.
OPENVINO_EXTENSION_C_API int32_t ov_query_runtime_extension(OvRuntimeExtensionInfo* info) noexcept {
    return mock_query_impl(info);
}

#elif defined(MOCK_KIND_CREATE_FAIL)

// A library whose phase 2 always fails: the registry pins it first, so phase 2 must run exactly once in the process
// and every later load must report the cached error.
OPENVINO_EXTENSION_C_API int32_t ov_query_runtime_extension(OvRuntimeExtensionInfo* info) noexcept {
    return mock_query_impl(info);
}

OPENVINO_EXTENSION_C_API int32_t ov_create_runtime_extensions(OvRuntimeExtensionPayload*) noexcept {
    count_create_call();
    g_create_failed = true;
    return OV_EXT_STATUS_INTERNAL_ERROR;
}

/// Outcome of the handshake the test expects for this library.
OPENVINO_EXTENSION_C_API uint32_t ov_runtime_ext_mock_expected_create_calls() {
    return 1u;
}

#else

// A well-formed two-phase library, optionally violating one of the handshake checks.
OPENVINO_EXTENSION_C_API int32_t ov_query_runtime_extension(OvRuntimeExtensionInfo* info) noexcept {
    return mock_query_impl(info);
}

OPENVINO_EXTENSION_C_API int32_t ov_create_runtime_extensions(OvRuntimeExtensionPayload* payload) noexcept {
    count_create_call();
    return payload ? mock_create_impl(payload) : OV_EXT_STATUS_INVALID_ARGUMENT;
}

#endif
