// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

/**
 * @brief C ABI handshake contract between OpenVINO and runtime extension libraries.
 * @file extension_abi.h
 *
 * A runtime extension library exports exactly two C entry points:
 *  - `ov_query_runtime_extension`: phase 1, pure POD, no heap allocation, no C++ object construction. It fills an
 *    `OvRuntimeExtensionInfo` so that OpenVINO can validate the library (struct size, ABI version, OpenVINO version,
 *    toolchain fingerprint, extension name) before any C++ object created by the library is touched;
 *  - `ov_create_runtime_extensions`: phase 2, called only after phase 1 passed. It fills an
 *    `OvRuntimeExtensionPayload` with the extension objects.
 *
 * Lifetime contract: a library is pinned (never unloaded: no dlclose / FreeLibrary) as soon as phase 1 passed and
 * phase 2 was reached. It cannot be hot-reloaded, and its code must not rely on being unloaded (e.g. on static
 * destructors running at unload time). Objects it creates (operations, models, compiled models) may therefore outlive
 * every ov::Core. The payload itself is still released through destroy_payload when the last extension object is
 * released.
 *
 * Stability: this header is OpenVINO developer API (no cross-release compatibility promise), except that the
 * `OvRuntimeExtensionInfo` prefix of OV_RUNTIME_EXTENSION_INFO_PREFIX_SIZE bytes and the signature of both entry points
 * are frozen forever, so that the host can always read the version of any library and report a version mismatch.
 * so_extension.cpp enforces this with static_assert. Fields are only ever appended after a prefix.
 */

#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
/* Pull in the standard library configuration header so that _GLIBCXX_USE_CXX11_ABI,
 * _LIBCPP_VERSION and _GLIBCXX_DEBUG are defined independently of the include order. */
#    include <cstddef>
extern "C" {
#endif

/** @brief Name of the phase 1 (query) entry point every runtime extension library must export. */
#define OV_RUNTIME_EXTENSION_QUERY_ENTRY_NAME "ov_query_runtime_extension"

/** @brief Name of the phase 2 (create) entry point every runtime extension library must export. */
#define OV_RUNTIME_EXTENSION_CREATE_ENTRY_NAME "ov_create_runtime_extensions"

/**
 * @brief Version of the C ABI handshake contract.
 * MAJOR changes on incompatible struct/lifetime contract changes.
 * MINOR changes when optional fields are appended to the end of the structs.
 */
#define OV_RUNTIME_EXTENSION_ABI_MAJOR 1u
#define OV_RUNTIME_EXTENSION_ABI_MINOR 0u

/** @brief Binary compatibility flags that must match bit by bit between host and extension. */
enum OvRuntimeExtensionToolchainFlags {
    OV_EXT_TOOLCHAIN_CXX11_ABI_MASK = (1u << 0), /* 1 = new libstdc++ ABI (or libc++ / MSVC STL) */
    OV_EXT_TOOLCHAIN_DEBUG_CRT_MASK = (1u << 1), /* 1 = MSVC debug CRT or _GLIBCXX_DEBUG */
    OV_EXT_TOOLCHAIN_STDLIB_SHIFT = 2u,
    OV_EXT_TOOLCHAIN_STDLIB_MASK = (3u << 2), /* 0 = unknown, 1 = libstdc++, 2 = libc++, 3 = MSVC STL */
    OV_EXT_TOOLCHAIN_PTR64_MASK = (1u << 4)   /* 1 = 64-bit */
};

/** @brief Compiler identifier, diagnostic only (not part of the strict check). */
enum OvRuntimeExtensionCompilerId {
    OV_EXT_COMPILER_UNKNOWN = 0u,
    OV_EXT_COMPILER_GCC = 1u,
    OV_EXT_COMPILER_CLANG = 2u,
    OV_EXT_COMPILER_MSVC = 3u
};

/** @brief Capability bitmap of a runtime extension library: bit0 ops, bit1 GPU kernels, bit2 GPU passes. */
enum OvRuntimeExtensionCapability {
    OV_EXT_CAP_NONE = 0u,
    OV_EXT_CAP_OPS = (1u << 0),         /* the library provides ov::OpExtension objects */
    OV_EXT_CAP_GPU_KERNELS = (1u << 1), /* the library provides GPU kernel binders */
    OV_EXT_CAP_GPU_PASSES = (1u << 2)   /* the library provides GPU pass binders */
};

/** @brief Status codes returned by the entry points. C++ exceptions must never cross the C ABI. */
typedef enum OvRuntimeExtensionStatus {
    OV_EXT_STATUS_OK = 0,
    OV_EXT_STATUS_INVALID_ARGUMENT = -1,
    OV_EXT_STATUS_STRUCT_SIZE_TOO_SMALL = -2,
    OV_EXT_STATUS_ABI_MISMATCH = -3,
    OV_EXT_STATUS_OV_VERSION_MISMATCH = -4,
    OV_EXT_STATUS_TOOLCHAIN_MISMATCH = -5,
    OV_EXT_STATUS_ALLOC_FAILED = -6,
    OV_EXT_STATUS_INTERNAL_ERROR = -7
} OvRuntimeExtensionStatus;

/** @brief Returns the raw ov::Extension* at `index` (ownership stays with the payload). */
typedef void* (*ov_runtime_extension_get_fn)(void* payload, size_t index);

/** @brief Destroys the payload and all extension objects it owns, inside the extension library. */
typedef void (*ov_runtime_extension_destroy_fn)(void* payload);

/**
 * @brief Phase 1 result: identity of the runtime extension library. Standard layout; new fields may only be appended.
 * The extension zeroes the buffer, writes back min(host size, own size) into struct_size and must not write fields
 * beyond the size the host passed.
 */
typedef struct OvRuntimeExtensionInfo {
    /* ---- permanently frozen 24-byte prefix ---- */
    uint32_t struct_size;          /* [in/out] host passes sizeof(info); extension writes back the size it used */
    uint32_t abi_major;            /* [out] OV_RUNTIME_EXTENSION_ABI_MAJOR used to build the extension */
    uint32_t abi_minor;            /* [out] OV_RUNTIME_EXTENSION_ABI_MINOR used to build the extension */
    uint32_t ov_version_major;     /* [out] OPENVINO_VERSION_MAJOR used to build the extension */
    uint32_t ov_version_minor;     /* [out] OPENVINO_VERSION_MINOR used to build the extension */
    uint32_t ov_version_patch;     /* [out] OPENVINO_VERSION_PATCH (diagnostic) */
    /* ---- ABI 1.0 fields (append-only) ---- */
    uint32_t toolchain_abi_flags;  /* [out] must equal the host flags bit by bit */
    uint32_t compiler_id;          /* [out] OvRuntimeExtensionCompilerId (diagnostic) */
    uint32_t capability_flags;     /* [out] OV_EXT_CAP_* bitmap */
    uint32_t reserved;             /* [out] must be 0 */
    const char* extension_name;    /* [out] static UTF-8 string, non-null and non-empty */
    const char* extension_version; /* [out] static UTF-8 string, non-null and non-empty */
} OvRuntimeExtensionInfo;

/** @brief Frozen size of the `OvRuntimeExtensionInfo` prefix that identifies the ABI and the OpenVINO version. */
#define OV_RUNTIME_EXTENSION_INFO_PREFIX_SIZE \
    (offsetof(OvRuntimeExtensionInfo, ov_version_patch) + sizeof(((const OvRuntimeExtensionInfo*)0)->ov_version_patch))

/** @brief Minimal valid info size for ABI 1.0: it ends at the last ABI 1.0 field and must not grow. */
#define OV_RUNTIME_EXTENSION_INFO_V1_0_SIZE                   \
    (offsetof(OvRuntimeExtensionInfo, extension_version) +    \
     sizeof(((const OvRuntimeExtensionInfo*)0)->extension_version))

/**
 * @brief Phase 2 result: the extension objects of the library. Standard layout; new fields may only be appended.
 * The extension writes back min(host size, own size) into struct_size and must not write fields beyond the size the
 * host passed.
 */
typedef struct OvRuntimeExtensionPayload {
    uint32_t struct_size;                            /* [in/out] host passes sizeof(payload) */
    uint32_t reserved;                               /* [out] must be 0 */
    void* extension_payload;                         /* [out] opaque payload owned by the extension library */
    size_t extension_count;                          /* [out] number of ov::Extension objects in the payload */
    ov_runtime_extension_get_fn get_extension;       /* [out] non-null if extension_count > 0 */
    ov_runtime_extension_destroy_fn destroy_payload; /* [out] non-null if extension_payload != NULL */
} OvRuntimeExtensionPayload;

/** @brief Minimal valid payload size for ABI 1.0: it ends at the last ABI 1.0 field and must not grow. */
#define OV_RUNTIME_EXTENSION_PAYLOAD_V1_0_SIZE                       \
    (offsetof(OvRuntimeExtensionPayload, destroy_payload) +          \
     sizeof(((const OvRuntimeExtensionPayload*)0)->destroy_payload))

/** @brief Signature of the phase 1 entry point (must not throw). */
typedef int32_t (*ov_query_runtime_extension_fn)(OvRuntimeExtensionInfo* out_info);

/** @brief Signature of the phase 2 entry point (must not throw). */
typedef int32_t (*ov_create_runtime_extensions_fn)(OvRuntimeExtensionPayload* out_payload);

#ifdef __cplusplus
/** @brief Toolchain fingerprint of the current C++ translation unit. */
static inline uint32_t ov_runtime_extension_current_toolchain_flags(void) noexcept {
    uint32_t flags = 0u;
#    if defined(_MSC_VER)
    flags |= OV_EXT_TOOLCHAIN_CXX11_ABI_MASK;
    flags |= (3u << OV_EXT_TOOLCHAIN_STDLIB_SHIFT);
#        if defined(_DEBUG)
    flags |= OV_EXT_TOOLCHAIN_DEBUG_CRT_MASK;
#        endif
#    elif defined(_LIBCPP_VERSION)
    flags |= OV_EXT_TOOLCHAIN_CXX11_ABI_MASK;
    flags |= (2u << OV_EXT_TOOLCHAIN_STDLIB_SHIFT);
#    else
    flags |= (1u << OV_EXT_TOOLCHAIN_STDLIB_SHIFT);
#        if !defined(_GLIBCXX_USE_CXX11_ABI) || (_GLIBCXX_USE_CXX11_ABI != 0)
    flags |= OV_EXT_TOOLCHAIN_CXX11_ABI_MASK;
#        endif
#        if defined(_GLIBCXX_DEBUG)
    flags |= OV_EXT_TOOLCHAIN_DEBUG_CRT_MASK;
#        endif
#    endif
    if (sizeof(void*) == 8u) {
        flags |= OV_EXT_TOOLCHAIN_PTR64_MASK;
    }
    return flags;
}

/** @brief Compiler identifier of the current C++ translation unit (diagnostic only). */
static inline uint32_t ov_runtime_extension_current_compiler_id(void) noexcept {
#    if defined(_MSC_VER)
    return OV_EXT_COMPILER_MSVC;
#    elif defined(__clang__)
    return OV_EXT_COMPILER_CLANG;
#    elif defined(__GNUC__)
    return OV_EXT_COMPILER_GCC;
#    else
    return OV_EXT_COMPILER_UNKNOWN;
#    endif
}

}  // extern "C"
#endif
