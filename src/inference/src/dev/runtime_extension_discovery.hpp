// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <filesystem>
#include <string>
#include <vector>

namespace ov::runtime_extension_discovery {

/// @brief Environment variable that overrides the runtime extension directory.
inline constexpr const char* kDirEnv = "OV_RUNTIME_EXTENSIONS_DIR";
/// @brief Environment variable that disables automatic runtime extension discovery when set to 1.
inline constexpr const char* kDisableEnv = "OV_DISABLE_AUTO_RUNTIME_EXTENSIONS";
/// @brief Default sub-directory (next to the OpenVINO libraries) scanned for runtime extensions.
inline constexpr const char* kDefaultSubdir = "openvino_extensions";

/// @brief Result of the runtime extension directory scan.
struct DiscoveryResult {
    /// True if the directory was selected explicitly (OV_RUNTIME_EXTENSIONS_DIR): any failure must be reported.
    /// False for the default directory: libraries that cannot be used are skipped with a warning, so that a stale
    /// extension left next to OpenVINO (e.g. after an upgrade) does not prevent every ov::Core from being created.
    bool strict = false;
    std::vector<std::filesystem::path> libraries;
    std::vector<std::string> warnings;
};

/**
 * @brief Returns the runtime extension libraries to load, in deterministic order.
 *
 * Rules:
 *  - discovery is disabled if OV_DISABLE_AUTO_RUNTIME_EXTENSIONS=1;
 *  - OV_RUNTIME_EXTENSIONS_DIR (if non-empty) overrides <ov lib dir>/openvino_extensions and makes discovery strict;
 *  - a missing directory yields an empty list;
 *  - only regular files with the platform shared library suffix are returned, de-duplicated by canonical path
 *    and sorted by file name;
 *  - on POSIX systems a directory or library writable by other users is rejected (ov::Exception in strict mode,
 *    skipped with a warning otherwise); a directory or library owned by another user (not root) produces a warning.
 */
DiscoveryResult find_runtime_extension_libraries();

/// @brief Implementation detail: scans `dir` with the rules above.
DiscoveryResult scan_runtime_extension_dir(const std::filesystem::path& dir, bool strict);

}  // namespace ov::runtime_extension_discovery
