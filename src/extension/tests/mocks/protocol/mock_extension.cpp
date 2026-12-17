// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// Mock runtime extension libraries for the C ABI handshake tests. One library per MOCK_KIND_* definition.

#include <atomic>

#include "openvino/core/extension.hpp"
#include "openvino/core/extension_abi.h"
#include "openvino/core/runtime_extension.hpp"
#include "openvino/core/version.hpp"

namespace {

std::atomic<int> g_destroy_count{0};

class DummyExtension : public ov::Extension {};

void* mock_get(void* payload, size_t index) noexcept {
    auto* typed = static_cast<ov::detail::RuntimeExtensionPayload*>(payload);
    return index < typed->extensions.size() ? typed->extensions[index].get() : nullptr;
}

void mock_destroy(void* payload) noexcept {
    delete static_cast<ov::detail::RuntimeExtensionPayload*>(payload);
    ++g_destroy_count;
}

}  // namespace

/// Number of payload destructions performed by this library (used to check the RAII cleanup on failures).
OPENVINO_EXTENSION_C_API int ov_runtime_ext_mock_destroy_count() {
    return g_destroy_count.load();
}

#if defined(MOCK_KIND_LEGACY)

OPENVINO_CREATE_EXTENSIONS(std::vector<ov::Extension::Ptr>({std::make_shared<DummyExtension>()}));

#else

OPENVINO_EXTENSION_C_API int32_t ov_create_runtime_extensions(OvRuntimeExtensionManifest* m) noexcept {
    if (!m || m->struct_size < OV_RUNTIME_EXTENSION_MANIFEST_V1_0_SIZE) {
        return OV_EXT_STATUS_STRUCT_SIZE_TOO_SMALL;
    }
#    if defined(MOCK_KIND_ENTRY_ERROR)
    return OV_EXT_STATUS_INTERNAL_ERROR;
#    else
    auto* payload = new ov::detail::RuntimeExtensionPayload{{std::make_shared<DummyExtension>()}};
    m->struct_size = static_cast<uint32_t>(sizeof(OvRuntimeExtensionManifest));
    m->abi_major = OV_RUNTIME_EXTENSION_ABI_MAJOR;
    m->abi_minor = OV_RUNTIME_EXTENSION_ABI_MINOR;
    m->ov_version_major = OPENVINO_VERSION_MAJOR;
    m->ov_version_minor = OPENVINO_VERSION_MINOR;
    m->ov_version_patch = OPENVINO_VERSION_PATCH;
    m->toolchain_abi_flags = ov_runtime_extension_current_toolchain_flags();
    m->compiler_id = ov_runtime_extension_current_compiler_id();
    m->extension_name = "mock_extension";
    m->extension_version = "0.0.0";
    m->extension_payload = payload;
    m->extension_count = payload->extensions.size();
    m->get_extension = &mock_get;
    m->destroy_payload = &mock_destroy;
#        if defined(MOCK_KIND_OV_NEXT_MINOR)
    m->ov_version_minor += 1;
#        elif defined(MOCK_KIND_OV_PREV_MAJOR)
    m->ov_version_major -= 1;
#        elif defined(MOCK_KIND_OV_PREV_RELEASE)
    // A library built for the previous release N-1 (see mocks/sdk_prev/README.md).
    m->ov_version_major = OV_EXT_PREV_RELEASE_MAJOR;
    m->ov_version_minor = OV_EXT_PREV_RELEASE_MINOR;
    m->ov_version_patch = OV_EXT_PREV_RELEASE_PATCH;
#        elif defined(MOCK_KIND_ABI_MAJOR)
    m->abi_major += 1;
#        elif defined(MOCK_KIND_ABI_MINOR)
    m->abi_minor += 1;
#        elif defined(MOCK_KIND_TOOLCHAIN)
    m->toolchain_abi_flags ^= OV_EXT_TOOLCHAIN_DEBUG_CRT_MASK;
#        elif defined(MOCK_KIND_SMALL_STRUCT)
    m->struct_size = 16;
#        endif
    return OV_EXT_STATUS_OK;
#    endif
}

#endif
