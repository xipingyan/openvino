// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
#pragma once

#include "openvino/core/extension.hpp"
#include "openvino/core/extension_abi.h"
#include "openvino/core/visibility.hpp"
#include "openvino/util/file_util.hpp"
#include "openvino/util/shared_object.hpp"

namespace ov {
namespace detail {

class OPENVINO_API SOExtension : public Extension {
public:
    virtual ~SOExtension() override;

    SOExtension(const Extension::Ptr& ext, const std::shared_ptr<void>& so) : m_ext(ext), m_so(so) {}

    const Extension::Ptr& extension() const;

    const std::shared_ptr<void> shared_object() const;

private:
    Extension::Ptr m_ext;
    std::shared_ptr<void> m_so;
};

inline std::filesystem::path resolve_extension_path(const std::filesystem::path& path) {
    try {
        auto absolute_path = std::filesystem::absolute(std::filesystem::weakly_canonical(path));
        return ov::util::file_exists(absolute_path) ? absolute_path : path;
    } catch (const std::runtime_error&) {
        return path;
    }
}

/**
 * @brief Validates a runtime extension manifest against host parameters.
 * Exposed separately so that version/toolchain combinations can be unit tested without rebuilding OpenVINO.
 * @throws ov::Exception if the manifest is not acceptable.
 */
OPENVINO_API void validate_runtime_extension_manifest(const OvRuntimeExtensionManifest& manifest,
                                                      uint32_t host_abi_major,
                                                      uint32_t host_abi_minor,
                                                      uint32_t host_ov_major,
                                                      uint32_t host_ov_minor,
                                                      uint32_t compat_prev_ov_major,
                                                      uint32_t compat_prev_ov_minor,
                                                      uint32_t expected_toolchain_flags);

/**
 * @brief Returns true if the library exports the runtime extension entry point (`ov_create_runtime_extensions`).
 */
OPENVINO_API bool has_runtime_extension_entry(const std::shared_ptr<void>& so);

/**
 * @brief Loads extensions from a runtime extension library through the C ABI handshake.
 * On success the library is pinned for the process lifetime (never unloaded).
 * @throws ov::Exception if the entry point is missing or the handshake fails.
 */
OPENVINO_API std::vector<Extension::Ptr> load_runtime_extensions(std::shared_ptr<void>& so);

/**
 * @brief Loads extensions from a library. Runtime extension libraries (with `ov_create_runtime_extensions`)
 * go through the handshake and any failure is reported; otherwise the legacy `create_extensions` entry is used.
 */
OPENVINO_API std::vector<Extension::Ptr> load_extensions(std::shared_ptr<void>& so);

inline std::vector<Extension::Ptr> load_extensions(const std::filesystem::path& path) {
    const auto resolved_path = resolve_extension_path(path);
    auto so = ov::util::load_shared_object(resolved_path);
    return load_extensions(so);
}

}  // namespace detail
}  // namespace ov
