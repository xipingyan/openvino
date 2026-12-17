// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/core/so_extension.hpp"

#include <cstddef>
#include <sstream>
#include <type_traits>

#include "openvino/core/except.hpp"
#include "openvino/core/version.hpp"

// The manifest prefix and the ABI 1.0 size are frozen (see extension_abi.h): the host must be able to read the
// version fields of a library built against any OpenVINO release.
static_assert(std::is_standard_layout<OvRuntimeExtensionManifest>::value, "Manifest must be standard layout");
static_assert(offsetof(OvRuntimeExtensionManifest, struct_size) == 0 &&
                  offsetof(OvRuntimeExtensionManifest, abi_major) == 4 &&
                  offsetof(OvRuntimeExtensionManifest, abi_minor) == 8 &&
                  offsetof(OvRuntimeExtensionManifest, ov_version_major) == 12 &&
                  offsetof(OvRuntimeExtensionManifest, ov_version_minor) == 16 &&
                  offsetof(OvRuntimeExtensionManifest, ov_version_patch) == 20,
              "The first six manifest fields are frozen");
static_assert(sizeof(decltype(OvRuntimeExtensionManifest::struct_size)) == 4 &&
                  sizeof(decltype(OvRuntimeExtensionManifest::abi_major)) == 4 &&
                  sizeof(decltype(OvRuntimeExtensionManifest::abi_minor)) == 4 &&
                  sizeof(decltype(OvRuntimeExtensionManifest::ov_version_major)) == 4 &&
                  sizeof(decltype(OvRuntimeExtensionManifest::ov_version_minor)) == 4 &&
                  sizeof(decltype(OvRuntimeExtensionManifest::ov_version_patch)) == 4,
              "The first six manifest fields are 32-bit");
static_assert(sizeof(void*) != 8 || OV_RUNTIME_EXTENSION_MANIFEST_V1_0_SIZE == 80,
              "The ABI 1.0 manifest size is frozen");

ov::detail::SOExtension::~SOExtension() {
    m_ext.reset();
}

const ov::Extension::Ptr& ov::detail::SOExtension::extension() const {
    return m_ext;
}

const std::shared_ptr<void> ov::detail::SOExtension::shared_object() const {
    return m_so;
}

namespace {

std::string to_hex(uint32_t value) {
    std::ostringstream ss;
    ss << "0x" << std::hex << value;
    return ss.str();
}

std::string manifest_name(const OvRuntimeExtensionManifest& manifest) {
    return manifest.extension_name ? std::string(manifest.extension_name) : std::string("<unnamed>");
}

void* find_runtime_entry(const std::shared_ptr<void>& so) {
    try {
        return ov::util::get_symbol(so, OV_RUNTIME_EXTENSION_ENTRY_NAME);
    } catch (const std::runtime_error&) {
        return nullptr;
    }
}

}  // namespace

void ov::detail::validate_runtime_extension_manifest(const OvRuntimeExtensionManifest& manifest,
                                                     uint32_t host_abi_major,
                                                     uint32_t host_abi_minor,
                                                     uint32_t host_ov_major,
                                                     uint32_t host_ov_minor,
                                                     uint32_t compat_prev_ov_major,
                                                     uint32_t compat_prev_ov_minor,
                                                     uint32_t expected_toolchain_flags) {
    OPENVINO_ASSERT(manifest.struct_size >= OV_RUNTIME_EXTENSION_MANIFEST_V1_0_SIZE,
                    "Runtime extension manifest is too small: ",
                    manifest.struct_size,
                    " < ",
                    OV_RUNTIME_EXTENSION_MANIFEST_V1_0_SIZE);
    // Pointers of the manifest are only trusted once the ABI major version is known to match: a different major may
    // change the layout.
    OPENVINO_ASSERT(manifest.abi_major == host_abi_major && manifest.abi_minor <= host_abi_minor,
                    "Runtime extension C ABI ",
                    manifest.abi_major,
                    ".",
                    manifest.abi_minor,
                    " is not supported by OpenVINO C ABI ",
                    host_abi_major,
                    ".",
                    host_abi_minor);
    const auto name = manifest_name(manifest);
    OPENVINO_ASSERT(manifest.toolchain_abi_flags == expected_toolchain_flags,
                    "Runtime extension '",
                    name,
                    "' was built with an incompatible C++ toolchain: flags ",
                    to_hex(manifest.toolchain_abi_flags),
                    " (compiler id ",
                    manifest.compiler_id,
                    ") vs OpenVINO flags ",
                    to_hex(expected_toolchain_flags));
    const bool same_version = manifest.ov_version_major == host_ov_major && manifest.ov_version_minor == host_ov_minor;
    const bool prev_window = compat_prev_ov_major != 0u && manifest.ov_version_major == compat_prev_ov_major &&
                             manifest.ov_version_minor == compat_prev_ov_minor;
    OPENVINO_ASSERT(same_version || prev_window,
                    "Runtime extension '",
                    name,
                    "' was built for OpenVINO ",
                    manifest.ov_version_major,
                    ".",
                    manifest.ov_version_minor,
                    ".",
                    manifest.ov_version_patch,
                    " but is loaded into OpenVINO ",
                    host_ov_major,
                    ".",
                    host_ov_minor,
                    ". Rebuild the extension from the sources matching this OpenVINO release.");
    OPENVINO_ASSERT(manifest.extension_name != nullptr && manifest.extension_version != nullptr,
                    "Runtime extension manifest has no name or version");
    if (manifest.extension_count > 0) {
        OPENVINO_ASSERT(manifest.extension_payload != nullptr && manifest.get_extension != nullptr &&
                            manifest.destroy_payload != nullptr,
                        "Runtime extension '",
                        name,
                        "' manifest has an incomplete payload");
        for (size_t i = 0; i < manifest.extension_count; ++i) {
            OPENVINO_ASSERT(manifest.get_extension(manifest.extension_payload, i) != nullptr,
                            "Runtime extension '",
                            name,
                            "' returned a null extension at index ",
                            i);
        }
    }
}

bool ov::detail::has_runtime_extension_entry(const std::shared_ptr<void>& so) {
    return find_runtime_entry(so) != nullptr;
}

std::vector<ov::Extension::Ptr> ov::detail::load_runtime_extensions(std::shared_ptr<void>& so) {
    OPENVINO_ASSERT(so != nullptr, "Cannot load runtime extensions from a null library handle");
    void* entry_symbol = find_runtime_entry(so);
    OPENVINO_ASSERT(entry_symbol != nullptr,
                    "Library does not export the runtime extension entry point '",
                    OV_RUNTIME_EXTENSION_ENTRY_NAME,
                    "'");
    auto entry = reinterpret_cast<ov_create_runtime_extensions_fn>(entry_symbol);

    OvRuntimeExtensionManifest manifest{};
    manifest.struct_size = static_cast<uint32_t>(sizeof(manifest));
    const int32_t status = entry(&manifest);
    OPENVINO_ASSERT(status == OV_EXT_STATUS_OK, "Runtime extension entry point failed with status ", status);
    // Never touch payload pointers before the size is known to be valid.
    OPENVINO_ASSERT(manifest.struct_size >= OV_RUNTIME_EXTENSION_MANIFEST_V1_0_SIZE,
                    "Runtime extension manifest is too small: ",
                    manifest.struct_size);

    // From now on the payload must be released on any failure.
    struct PayloadGuard {
        OvRuntimeExtensionManifest* manifest;
        bool armed = true;
        ~PayloadGuard() {
            if (armed && manifest->extension_payload && manifest->destroy_payload) {
                manifest->destroy_payload(manifest->extension_payload);
            }
        }
    } guard{&manifest};

    validate_runtime_extension_manifest(manifest,
                                        OV_RUNTIME_EXTENSION_ABI_MAJOR,
                                        OV_RUNTIME_EXTENSION_ABI_MINOR,
                                        OPENVINO_VERSION_MAJOR,
                                        OPENVINO_VERSION_MINOR,
                                        OV_RUNTIME_EXTENSION_COMPAT_PREV_OV_MAJOR,
                                        OV_RUNTIME_EXTENSION_COMPAT_PREV_OV_MINOR,
                                        ov_runtime_extension_current_toolchain_flags());

    // Runtime extensions are never unloaded: nodes, models and compiled models created from their code
    // may outlive every ov::Core instance.
    try {
        ov::util::pin_shared_object(entry_symbol);
    } catch (const std::runtime_error& e) {
        OPENVINO_THROW("Cannot pin runtime extension '", manifest_name(manifest), "': ", e.what());
    }

    // The library is pinned, so the deleter does not need to keep it loaded: the SOExtension wrappers below are the
    // only holders of the library handle.
    std::shared_ptr<void> payload_owner;
    if (manifest.extension_payload) {
        payload_owner = std::shared_ptr<void>(manifest.extension_payload,
                                              [destroy = manifest.destroy_payload](void* payload) noexcept {
                                                  if (payload && destroy) {
                                                      destroy(payload);
                                                  }
                                              });
    }
    guard.armed = false;

    std::vector<ov::Extension::Ptr> so_extensions;
    so_extensions.reserve(manifest.extension_count);
    for (size_t i = 0; i < manifest.extension_count; ++i) {
        auto* raw = static_cast<ov::Extension*>(manifest.get_extension(manifest.extension_payload, i));
        ov::Extension::Ptr aliased(payload_owner, raw);
        so_extensions.emplace_back(std::make_shared<SOExtension>(aliased, so));
    }
    return so_extensions;
}

std::vector<ov::Extension::Ptr> ov::detail::load_extensions(std::shared_ptr<void>& so) {
    if (has_runtime_extension_entry(so)) {
        // A runtime extension never falls back to the legacy entry point: handshake failures are reported.
        return load_runtime_extensions(so);
    }
    using CreateFunction = void(std::vector<Extension::Ptr>&);
    std::vector<Extension::Ptr> extensions;
    void* create_extensions = nullptr;
    try {
        create_extensions = ov::util::get_symbol(so, "create_extensions");
    } catch (const std::runtime_error& e) {
        OPENVINO_THROW("Cannot add extension. Cannot find entry point to the extension library. This error happened: ",
                       e.what());
    }
    reinterpret_cast<CreateFunction*>(create_extensions)(extensions);

    std::vector<Extension::Ptr> so_extensions;
    so_extensions.reserve(extensions.size());
    for (auto&& ex : extensions) {
        so_extensions.emplace_back(std::make_shared<SOExtension>(ex, so));
    }
    return so_extensions;
}
