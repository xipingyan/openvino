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

    SOExtension(const Extension::Ptr& ext,
                const std::shared_ptr<void>& so,
                const void* runtime_module_base = nullptr)
        : m_ext(ext),
          m_so(so),
          m_runtime_module_base(runtime_module_base) {}

    const Extension::Ptr& extension() const;

    const std::shared_ptr<void> shared_object() const;

    /**
     * @brief Canonical OS module base of the runtime extension library the extension was created by, or nullptr for
     * every other library (legacy `create_extensions` entry, an extension object added directly).
     */
    const void* runtime_module_base() const noexcept {
        return m_runtime_module_base;
    }

private:
    Extension::Ptr m_ext;
    std::shared_ptr<void> m_so;
    const void* m_runtime_module_base = nullptr;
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
 * @brief Validates the phase 1 result of a runtime extension library against host parameters.
 * The checks run in this order and never read beyond the size declared by the library: frozen prefix -> ABI major/minor
 * -> full ABI 1.0 size -> toolchain flags -> OpenVINO major/minor -> extension name/version.
 * Exposed separately so that version/toolchain combinations can be unit tested without rebuilding OpenVINO.
 * @throws ov::Exception if the info is not acceptable.
 */
OPENVINO_API void validate_runtime_extension_info(const OvRuntimeExtensionInfo& info,
                                                  uint32_t host_abi_major,
                                                  uint32_t host_abi_minor,
                                                  uint32_t host_ov_major,
                                                  uint32_t host_ov_minor,
                                                  uint32_t expected_toolchain_flags);

/**
 * @brief Returns true if the library exports at least one runtime extension entry point
 * (`ov_query_runtime_extension` or `ov_create_runtime_extensions`).
 */
OPENVINO_API bool has_runtime_extension_entry(const std::shared_ptr<void>& so);

/**
 * @brief Loads extensions from a runtime extension library through the two-phase C ABI handshake.
 * The library is registered in the process-wide runtime extension registry: `ov_query_runtime_extension` and
 * `ov_create_runtime_extensions` are executed at most once per process and module, and the library is pinned for the
 * process lifetime (never unloaded).
 * @throws ov::Exception if the entry points are incomplete or the handshake fails.
 */
OPENVINO_API std::vector<Extension::Ptr> load_runtime_extensions(std::shared_ptr<void>& so);

/**
 * @brief Loads extensions from a library. Runtime extension libraries go through the two-phase handshake and any
 * failure is reported; otherwise the legacy `create_extensions` entry is used.
 */
OPENVINO_API std::vector<Extension::Ptr> load_extensions(std::shared_ptr<void>& so);

/**
 * @brief Loads extensions from a library file: the single path shared by ov::Core::add_extension(path) and every other
 * loader. A file that cannot be loaded is reported with the historical "Cannot find entry point to the extension
 * library" diagnostic; runtime extension handshake failures are reported as is.
 */
OPENVINO_API std::vector<Extension::Ptr> load_extensions(const std::filesystem::path& path);

}  // namespace detail
}  // namespace ov
