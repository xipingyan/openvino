// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

/**
 * @brief C ABI handshake contract between OpenVINO and runtime extension libraries.
 * @file extension_abi.h
 *
 * A runtime extension library exports exactly one C entry point
 * (`ov_create_runtime_extensions`) that fills an `OvRuntimeExtensionManifest`.
 * OpenVINO validates the manifest (struct size, ABI version, OpenVINO version, toolchain
 * fingerprint, payload integrity) before touching any C++ object created by the library.
 *
 * Lifetime contract: once the handshake succeeds, the library is pinned for the lifetime of the
 * process. It is never unloaded (no dlclose / FreeLibrary), cannot be hot-reloaded, and its code
 * must not rely on being unloaded (e.g. on static destructors running at unload time). Objects it
 * creates (operations, models, compiled models) may therefore outlive every ov::Core. The payload
 * itself is still released through destroy_payload when the last extension object is released.
 *
 * Stability: this header is OpenVINO developer API (no cross-release compatibility promise), except that the
 * first six manifest fields (struct_size, abi_major, abi_minor, ov_version_major, ov_version_minor,
 * ov_version_patch) and the signature of the entry point are frozen forever, so that the host can always read the
 * version of any library and report a version mismatch. so_extension.cpp enforces this with static_assert.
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

/** @brief Name of the entry point every runtime extension library must export. */
#define OV_RUNTIME_EXTENSION_ENTRY_NAME "ov_create_runtime_extensions"

/**
 * @brief Version of the C ABI handshake contract.
 * MAJOR changes on incompatible manifest/lifetime contract changes.
 * MINOR changes when optional fields are appended to the end of the manifest.
 */
#define OV_RUNTIME_EXTENSION_ABI_MAJOR 1u
#define OV_RUNTIME_EXTENSION_ABI_MINOR 0u

/**
 * @brief Optional binary compatibility window for the previous OpenVINO release.
 * Disabled (0) by default. On Linux the OpenVINO SONAME contains major.minor.patch, so a library
 * built for another release cannot be loaded anyway. Enable only with CI evidence of C++ ABI
 * compatibility between the two releases.
 */
#ifndef OV_RUNTIME_EXTENSION_COMPAT_PREV_OV_MAJOR
#    define OV_RUNTIME_EXTENSION_COMPAT_PREV_OV_MAJOR 0u
#endif
#ifndef OV_RUNTIME_EXTENSION_COMPAT_PREV_OV_MINOR
#    define OV_RUNTIME_EXTENSION_COMPAT_PREV_OV_MINOR 0u
#endif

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

/** @brief Status codes returned by the entry point. C++ exceptions must never cross the C ABI. */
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
 * @brief Handshake manifest. Standard layout; new fields may only be appended.
 * An extension writes back min(host size, own size) into struct_size and must not write fields beyond the size the
 * host passed.
 */
typedef struct OvRuntimeExtensionManifest {
    uint32_t struct_size;          /* [in/out] host passes sizeof(manifest); extension writes back the size it used */
    uint32_t abi_major;            /* [out] OV_RUNTIME_EXTENSION_ABI_MAJOR used to build the extension */
    uint32_t abi_minor;            /* [out] OV_RUNTIME_EXTENSION_ABI_MINOR used to build the extension */
    uint32_t ov_version_major;     /* [out] OPENVINO_VERSION_MAJOR used to build the extension */
    uint32_t ov_version_minor;     /* [out] OPENVINO_VERSION_MINOR used to build the extension */
    uint32_t ov_version_patch;     /* [out] OPENVINO_VERSION_PATCH (diagnostic) */
    uint32_t toolchain_abi_flags;  /* [out] must equal the host flags bit by bit */
    uint32_t compiler_id;          /* [out] OvRuntimeExtensionCompilerId (diagnostic) */
    const char* extension_name;    /* [out] static UTF-8 string, non-null */
    const char* extension_version; /* [out] static UTF-8 string, non-null */
    void* extension_payload;       /* [out] opaque payload owned by the extension library */
    size_t extension_count;        /* [out] number of ov::Extension objects in the payload */
    ov_runtime_extension_get_fn get_extension;       /* [out] non-null if extension_count > 0 */
    ov_runtime_extension_destroy_fn destroy_payload; /* [out] non-null if extension_payload != NULL */
} OvRuntimeExtensionManifest;

/** @brief Minimal valid manifest size for ABI 1.0: it ends at the last ABI 1.0 field and must not grow. */
#define OV_RUNTIME_EXTENSION_MANIFEST_V1_0_SIZE              \
    (offsetof(OvRuntimeExtensionManifest, destroy_payload) + \
     sizeof(((const OvRuntimeExtensionManifest*)0)->destroy_payload))

/** @brief Signature of the runtime extension entry point. */
typedef int32_t (*ov_create_runtime_extensions_fn)(OvRuntimeExtensionManifest* out_manifest);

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
