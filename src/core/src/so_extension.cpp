// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/core/so_extension.hpp"

#include <cstddef>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include "openvino/core/except.hpp"
#include "openvino/core/version.hpp"

// The info prefix and the ABI 1.0 sizes are frozen (see extension_abi.h): the host must be able to read the version
// fields of a library built against any OpenVINO release.
static_assert(std::is_standard_layout<OvRuntimeExtensionInfo>::value, "Info must be standard layout");
static_assert(std::is_standard_layout<OvRuntimeExtensionPayload>::value, "Payload must be standard layout");
static_assert(offsetof(OvRuntimeExtensionInfo, struct_size) == 0 &&
                  offsetof(OvRuntimeExtensionInfo, abi_major) == 4 &&
                  offsetof(OvRuntimeExtensionInfo, abi_minor) == 8 &&
                  offsetof(OvRuntimeExtensionInfo, ov_version_major) == 12 &&
                  offsetof(OvRuntimeExtensionInfo, ov_version_minor) == 16 &&
                  offsetof(OvRuntimeExtensionInfo, ov_version_patch) == 20,
              "The first six info fields are frozen");
static_assert(sizeof(decltype(OvRuntimeExtensionInfo::struct_size)) == 4 &&
                  sizeof(decltype(OvRuntimeExtensionInfo::abi_major)) == 4 &&
                  sizeof(decltype(OvRuntimeExtensionInfo::abi_minor)) == 4 &&
                  sizeof(decltype(OvRuntimeExtensionInfo::ov_version_major)) == 4 &&
                  sizeof(decltype(OvRuntimeExtensionInfo::ov_version_minor)) == 4 &&
                  sizeof(decltype(OvRuntimeExtensionInfo::ov_version_patch)) == 4,
              "The first six info fields are 32-bit");
static_assert(OV_RUNTIME_EXTENSION_INFO_PREFIX_SIZE == 24, "The frozen info prefix is 24 bytes");
static_assert(sizeof(void*) != 8 || (OV_RUNTIME_EXTENSION_INFO_V1_0_SIZE == 56 &&
                                     OV_RUNTIME_EXTENSION_PAYLOAD_V1_0_SIZE == 40),
              "The ABI 1.0 info and payload sizes are frozen");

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

std::string info_name(const OvRuntimeExtensionInfo& info) {
    return info.extension_name ? std::string(info.extension_name) : std::string("<unnamed>");
}

/**
 * @brief Returns the address of a symbol of the library, or nullptr if the library does not export it.
 */
void* find_entry(const std::shared_ptr<void>& so, const char* name) {
    try {
        return ov::util::get_symbol(so, name);
    } catch (const std::runtime_error&) {
        return nullptr;
    }
}

constexpr const char* kPreReleaseAbiMessage =
    "Cannot load runtime extension: library was built against a pre-release runtime-extension ABI; rebuild against the "
    "current OpenVINO SDK";

}  // namespace

void ov::detail::validate_runtime_extension_info(const OvRuntimeExtensionInfo& info,
                                                 uint32_t host_abi_major,
                                                 uint32_t host_abi_minor,
                                                 uint32_t host_ov_major,
                                                 uint32_t host_ov_minor,
                                                 uint32_t expected_toolchain_flags) {
    // Nothing beyond the size declared by the library is read.
    OPENVINO_ASSERT(info.struct_size >= OV_RUNTIME_EXTENSION_INFO_PREFIX_SIZE,
                    "Runtime extension info is too small: ",
                    info.struct_size,
                    " < ",
                    OV_RUNTIME_EXTENSION_INFO_PREFIX_SIZE);
    // The remaining fields are only trusted once the ABI major version is known to match: a different major may change
    // the layout.
    OPENVINO_ASSERT(info.abi_major == host_abi_major && info.abi_minor <= host_abi_minor,
                    "Runtime extension C ABI ",
                    info.abi_major,
                    ".",
                    info.abi_minor,
                    " is not supported by OpenVINO C ABI ",
                    host_abi_major,
                    ".",
                    host_abi_minor);
    OPENVINO_ASSERT(info.struct_size >= OV_RUNTIME_EXTENSION_INFO_V1_0_SIZE,
                    "Runtime extension info is too small for ABI ",
                    host_abi_major,
                    ".",
                    host_abi_minor,
                    ": ",
                    info.struct_size,
                    " < ",
                    OV_RUNTIME_EXTENSION_INFO_V1_0_SIZE);
    const auto name = info_name(info);
    OPENVINO_ASSERT(info.toolchain_abi_flags == expected_toolchain_flags,
                    "Runtime extension '",
                    name,
                    "' was built with an incompatible C++ toolchain: flags ",
                    to_hex(info.toolchain_abi_flags),
                    " (compiler id ",
                    info.compiler_id,
                    ") vs OpenVINO flags ",
                    to_hex(expected_toolchain_flags));
    OPENVINO_ASSERT(info.ov_version_major == host_ov_major && info.ov_version_minor == host_ov_minor,
                    "Runtime extension '",
                    name,
                    "' was built for OpenVINO ",
                    info.ov_version_major,
                    ".",
                    info.ov_version_minor,
                    ".",
                    info.ov_version_patch,
                    " but is loaded into OpenVINO ",
                    host_ov_major,
                    ".",
                    host_ov_minor,
                    ". Rebuild the extension from the sources matching this OpenVINO release.");
    OPENVINO_ASSERT(info.extension_name != nullptr && info.extension_version != nullptr,
                    "Runtime extension info has no name or version");
    OPENVINO_ASSERT(info.extension_name[0] != '\0' && info.extension_version[0] != '\0',
                    "Runtime extension info has an empty name or version");
}

bool ov::detail::has_runtime_extension_entry(const std::shared_ptr<void>& so) {
    return find_entry(so, OV_RUNTIME_EXTENSION_QUERY_ENTRY_NAME) != nullptr ||
           find_entry(so, OV_RUNTIME_EXTENSION_CREATE_ENTRY_NAME) != nullptr;
}

namespace {

/**
 * @brief Process-wide registry of runtime extension libraries that went through the two-phase handshake.
 *
 * Hard constraints (see the v5.5 architecture plan, §2.2.2):
 *  1. Intentional leak: the registry is never destructed. Otherwise the static destructors of libopenvino would
 *     destroy extension objects after the static objects of the (pinned, but statically already torn down) extension
 *     library.
 *  2. Key = canonical OS module base, so that the same module is recognized whatever path it was loaded from.
 *  3. Only a module that was pinned enters the registry. Failures before the pin (missing entry point, phase 1
 *     validation, duplicate extension name) are neither pinned nor cached: their module keeps a normal load handle and
 *     may be unloaded (the handle address could otherwise be reused). Failures after the pin (phase 2) are cached
 *     forever: the static state of the extension may be partially initialized and phase 2 must never run again.
 *  4. Single insert: the fast lookup and the whole slow path (query -> validate -> duplicate name check -> pin ->
 *     create -> insert) of a module are serialized by one mutex, so that concurrent loads create once.
 *  5. Scope: two-phase runtime extension libraries only. Legacy `create_extensions` libraries keep the per-Core
 *     SOExtension semantics: not pinned, not registered, not deduplicated.
 *  6. Duplicate extension name is an error: two different module bases reporting the same extension_name mean that
 *     the same extension is loaded twice from different paths.
 */
class RuntimeExtensionLibraryRegistry {
public:
    std::vector<ov::Extension::Ptr> load(const std::shared_ptr<void>& so, void* query_symbol, void* create_symbol);

private:
    std::mutex m_mutex;
    // Module base -> extensions created by that module, or the error phase 2 failed with (never retried).
    std::map<const void*, std::pair<std::vector<ov::Extension::Ptr>, std::string>> m_libraries;
    // extension_name -> module base that registered it.
    std::unordered_map<std::string, const void*> m_names;
};

std::vector<ov::Extension::Ptr> RuntimeExtensionLibraryRegistry::load(const std::shared_ptr<void>& so,
                                                                     void* query_symbol,
                                                                     void* create_symbol) {
    // Fast path: an already registered module. Only the base is taken here, the cache itself is checked under the lock.
    const void* base = ov::util::get_shared_object_base(query_symbol);
    std::lock_guard<std::mutex> lock(m_mutex);

    const auto it = m_libraries.find(base);
    if (it != m_libraries.end()) {
        const auto& entry = it->second;
        if (!entry.second.empty()) {
            // Phase 2 already failed for this pinned module: report the same error, never call it again.
            OPENVINO_THROW(entry.second);
        }
        return entry.first;
    }

    // Phase 1: identify the library. A failure here does not pin the module and is not cached.
    const auto query = reinterpret_cast<ov_query_runtime_extension_fn>(query_symbol);
    OvRuntimeExtensionInfo info{};
    info.struct_size = static_cast<uint32_t>(sizeof(info));
    const int32_t query_status = query(&info);
    OPENVINO_ASSERT(query_status == OV_EXT_STATUS_OK,
                    "Runtime extension query entry point failed with status ",
                    query_status);
    ov::detail::validate_runtime_extension_info(info,
                                                OV_RUNTIME_EXTENSION_ABI_MAJOR,
                                                OV_RUNTIME_EXTENSION_ABI_MINOR,
                                                OPENVINO_VERSION_MAJOR,
                                                OPENVINO_VERSION_MINOR,
                                                ov_runtime_extension_current_toolchain_flags());
    const std::string name = info_name(info);

    // Two different modules may not register the same extension: the same extension is being loaded twice from
    // different paths. Checked before the pin, so that a rejected copy is never pinned and never enters the registry.
    const auto name_it = m_names.find(name);
    if (name_it != m_names.end() && name_it->second != base) {
        OPENVINO_THROW("Cannot load runtime extension '",
                       name,
                       "': an extension with the same name was already loaded from another path");
    }

    // From now on the library is pinned for the process lifetime: nodes, models and compiled models created from its
    // code may outlive every ov::Core instance.
    const void* pinned_base = nullptr;
    try {
        pinned_base = ov::util::pin_shared_object(query_symbol);
    } catch (const std::runtime_error& e) {
        OPENVINO_THROW("Cannot pin runtime extension '", name, "': ", e.what());
    }
    if (pinned_base != base) {
        OPENVINO_THROW("Cannot pin runtime extension '",
                       name,
                       "': the module base changed while it was being pinned");
    }
    // The name is taken as soon as the module is pinned: a copy of the same extension from another path must not be
    // pinned too, not even when phase 2 of this module fails below.
    m_names.emplace(name, pinned_base);

    // Phase 2: create the extension objects. The module is pinned, so a failure is cached forever.
    const auto create = reinterpret_cast<ov_create_runtime_extensions_fn>(create_symbol);
    // Caches the error under the pinned module base (it is never retried) and throws it.
    const auto fail = [&](const std::string& message) -> void {
        m_libraries.emplace(base, std::make_pair(std::vector<ov::Extension::Ptr>{}, message));
        OPENVINO_THROW(message);
    };

    OvRuntimeExtensionPayload payload{};
    payload.struct_size = static_cast<uint32_t>(sizeof(payload));
    const int32_t create_status = create(&payload);
    if (create_status != OV_EXT_STATUS_OK) {
        fail("Runtime extension '" + name + "' create entry point failed with status " +
             std::to_string(create_status));
    }
    // Rejects a payload the library cannot be asked to destroy (only the fields inside the declared size are read).
    const auto fail_payload = [&](const std::string& message) -> void {
        if (payload.struct_size >= OV_RUNTIME_EXTENSION_PAYLOAD_V1_0_SIZE && payload.extension_payload != nullptr &&
            payload.destroy_payload != nullptr) {
            payload.destroy_payload(payload.extension_payload);
        }
        fail(message);
    };

    if (payload.struct_size < OV_RUNTIME_EXTENSION_PAYLOAD_V1_0_SIZE) {
        fail_payload("Runtime extension '" + name + "' returned a payload that is too small: " +
                     std::to_string(payload.struct_size) + " < " +
                     std::to_string(OV_RUNTIME_EXTENSION_PAYLOAD_V1_0_SIZE));
    }
    if (payload.extension_count > 0 && (payload.extension_payload == nullptr || payload.get_extension == nullptr ||
                                        payload.destroy_payload == nullptr)) {
        fail_payload("Runtime extension '" + name + "' returned an incomplete payload");
    }

    // The library is pinned, so the payload owner does not need to keep it loaded: the SOExtension wrappers below are
    // the only holders of the library handle.
    std::shared_ptr<void> payload_owner;
    if (payload.extension_payload) {
        payload_owner = std::shared_ptr<void>(payload.extension_payload,
                                              [destroy = payload.destroy_payload](void* raw) noexcept {
                                                  if (raw && destroy) {
                                                      destroy(raw);
                                                  }
                                              });
    }

    std::vector<ov::Extension::Ptr> so_extensions;
    so_extensions.reserve(payload.extension_count);
    for (size_t i = 0; i < payload.extension_count; ++i) {
        auto* raw = static_cast<ov::Extension*>(payload.get_extension(payload.extension_payload, i));
        if (raw == nullptr) {
            fail("Runtime extension '" + name + "' returned a null extension at index " + std::to_string(i));
        }
        ov::Extension::Ptr aliased(payload_owner, raw);
        so_extensions.emplace_back(std::make_shared<ov::detail::SOExtension>(aliased, so, base));
    }

    m_libraries.emplace(base, std::make_pair(so_extensions, std::string{}));
    return so_extensions;
}

RuntimeExtensionLibraryRegistry& runtime_extension_registry() {
    // Intentional leak: the registry must never be destructed (see constraint 1 of RuntimeExtensionLibraryRegistry).
    static auto* registry = new RuntimeExtensionLibraryRegistry();
    return *registry;
}

}  // namespace

std::vector<ov::Extension::Ptr> ov::detail::load_runtime_extensions(std::shared_ptr<void>& so) {
    OPENVINO_ASSERT(so != nullptr, "Cannot load runtime extensions from a null library handle");
    void* query_symbol = find_entry(so, OV_RUNTIME_EXTENSION_QUERY_ENTRY_NAME);
    void* create_symbol = find_entry(so, OV_RUNTIME_EXTENSION_CREATE_ENTRY_NAME);
    OPENVINO_ASSERT(query_symbol != nullptr && create_symbol != nullptr,
                    "Library exports an incomplete set of runtime extension entry points ('",
                    OV_RUNTIME_EXTENSION_QUERY_ENTRY_NAME,
                    "': ",
                    query_symbol != nullptr ? "found" : "missing",
                    ", '",
                    OV_RUNTIME_EXTENSION_CREATE_ENTRY_NAME,
                    "': ",
                    create_symbol != nullptr ? "found" : "missing",
                    ")");
    return runtime_extension_registry().load(so, query_symbol, create_symbol);
}

namespace {

/**
 * @brief A runtime extension library that exports only one of the two entry points, or neither (0).
 */
enum class EntryPointState {
    NONE = 0,
    PRE_RELEASE_CREATE_ONLY = 1,
    QUERY_ONLY = 2,
    TWO_PHASE = 3
};

EntryPointState detect_entry_points(const std::shared_ptr<void>& so, void*& query_symbol, void*& create_symbol) {
    query_symbol = find_entry(so, OV_RUNTIME_EXTENSION_QUERY_ENTRY_NAME);
    create_symbol = find_entry(so, OV_RUNTIME_EXTENSION_CREATE_ENTRY_NAME);
    return static_cast<EntryPointState>((query_symbol != nullptr ? 2 : 0) | (create_symbol != nullptr ? 1 : 0));
}

}  // namespace

std::vector<ov::Extension::Ptr> ov::detail::load_extensions(std::shared_ptr<void>& so) {
    void* query_symbol = nullptr;
    void* create_symbol = nullptr;
    switch (detect_entry_points(so, query_symbol, create_symbol)) {
    case EntryPointState::TWO_PHASE:
        return load_runtime_extensions(so);
    case EntryPointState::PRE_RELEASE_CREATE_ONLY:
        // A library that exports only the create entry point was built against the first, single-phase (pre-release)
        // runtime extension ABI.
        OPENVINO_THROW(kPreReleaseAbiMessage);
    case EntryPointState::QUERY_ONLY:
        OPENVINO_THROW("Cannot load runtime extension: library does not export the '",
                       OV_RUNTIME_EXTENSION_CREATE_ENTRY_NAME,
                       "' entry point");
    case EntryPointState::NONE:
    default:
        break;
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

std::vector<ov::Extension::Ptr> ov::detail::load_extensions(const std::filesystem::path& path) {
    const auto resolved_path = resolve_extension_path(path);
    std::shared_ptr<void> so;
    try {
        so = ov::util::load_shared_object(resolved_path);
    } catch (const std::runtime_error& e) {
        OPENVINO_THROW("Cannot add extension. Cannot find entry point to the extension library. This error happened: ",
                       e.what());
    }
    return load_extensions(so);
}
