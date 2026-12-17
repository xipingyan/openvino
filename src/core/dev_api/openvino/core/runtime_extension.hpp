// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

/**
 * @brief Helpers to export a runtime extension library through the C ABI handshake.
 * @file runtime_extension.hpp
 */

#pragma once

#include <new>
#include <vector>

#include "openvino/core/extension.hpp"
#include "openvino/core/extension_abi.h"
#include "openvino/core/version.hpp"

namespace ov::detail {

/**
 * @brief Payload allocated and destroyed inside the runtime extension library.
 */
struct RuntimeExtensionPayload {
    std::vector<ov::Extension::Ptr> extensions;
};

}  // namespace ov::detail

/**
 * @brief Generates the `ov_create_runtime_extensions` entry point of a runtime extension library.
 *
 * @param ext_name    Static string with the extension library name.
 * @param ext_version Static string with the extension library version.
 * @param ...         Initializer of std::vector<ov::Extension::Ptr> (a list of extensions or an expression
 *                    returning the vector).
 *
 * Usage:
 * @code
 * OPENVINO_CREATE_RUNTIME_EXTENSIONS("my_extension", "1.0.0",
 *     std::make_shared<ov::OpExtension<MyOp>>(),
 *     std::make_shared<MyKernelProvider>())
 * @endcode
 */
#define OPENVINO_CREATE_RUNTIME_EXTENSIONS(ext_name, ext_version, ...)                                                 \
    extern "C" {                                                                                                       \
    static void* ov_detail_runtime_ext_get(void* payload, size_t index) noexcept {                                     \
        if (!payload) {                                                                                                \
            return nullptr;                                                                                            \
        }                                                                                                              \
        auto* typed = static_cast<::ov::detail::RuntimeExtensionPayload*>(payload);                                    \
        if (index >= typed->extensions.size()) {                                                                       \
            return nullptr;                                                                                            \
        }                                                                                                              \
        return typed->extensions[index].get();                                                                         \
    }                                                                                                                  \
    static void ov_detail_runtime_ext_destroy(void* payload) noexcept {                                                \
        delete static_cast<::ov::detail::RuntimeExtensionPayload*>(payload);                                           \
    }                                                                                                                  \
    }                                                                                                                  \
    OPENVINO_EXTENSION_C_API int32_t ov_create_runtime_extensions(OvRuntimeExtensionManifest* out_manifest) noexcept;  \
    OPENVINO_EXTENSION_C_API int32_t ov_create_runtime_extensions(OvRuntimeExtensionManifest* out_manifest) noexcept { \
        if (!out_manifest) {                                                                                           \
            return OV_EXT_STATUS_INVALID_ARGUMENT;                                                                     \
        }                                                                                                              \
        if (out_manifest->struct_size < OV_RUNTIME_EXTENSION_MANIFEST_V1_0_SIZE) {                                     \
            return OV_EXT_STATUS_STRUCT_SIZE_TOO_SMALL;                                                                \
        }                                                                                                              \
        try {                                                                                                          \
            auto* payload = new ::ov::detail::RuntimeExtensionPayload{std::vector<::ov::Extension::Ptr>{__VA_ARGS__}}; \
            /* min(host size, own size): fields beyond the size passed by the host are never written */                \
            out_manifest->struct_size = out_manifest->struct_size < sizeof(OvRuntimeExtensionManifest)                 \
                                            ? out_manifest->struct_size                                                \
                                            : static_cast<uint32_t>(sizeof(OvRuntimeExtensionManifest));               \
            out_manifest->abi_major = OV_RUNTIME_EXTENSION_ABI_MAJOR;                                                  \
            out_manifest->abi_minor = OV_RUNTIME_EXTENSION_ABI_MINOR;                                                  \
            out_manifest->ov_version_major = static_cast<uint32_t>(OPENVINO_VERSION_MAJOR);                            \
            out_manifest->ov_version_minor = static_cast<uint32_t>(OPENVINO_VERSION_MINOR);                            \
            out_manifest->ov_version_patch = static_cast<uint32_t>(OPENVINO_VERSION_PATCH);                            \
            out_manifest->toolchain_abi_flags = ov_runtime_extension_current_toolchain_flags();                        \
            out_manifest->compiler_id = ov_runtime_extension_current_compiler_id();                                    \
            out_manifest->extension_name = (ext_name);                                                                 \
            out_manifest->extension_version = (ext_version);                                                           \
            out_manifest->extension_payload = payload;                                                                 \
            out_manifest->extension_count = payload->extensions.size();                                                \
            out_manifest->get_extension = &ov_detail_runtime_ext_get;                                                  \
            out_manifest->destroy_payload = &ov_detail_runtime_ext_destroy;                                            \
            return OV_EXT_STATUS_OK;                                                                                   \
        } catch (const std::bad_alloc&) {                                                                              \
            return OV_EXT_STATUS_ALLOC_FAILED;                                                                         \
        } catch (...) {                                                                                                \
            return OV_EXT_STATUS_INTERNAL_ERROR;                                                                       \
        }                                                                                                              \
    }
