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

/**
 * @brief Returns the list of runtime extension libraries to load, in deterministic order.
 *
 * Rules:
 *  - discovery is disabled if OV_DISABLE_AUTO_RUNTIME_EXTENSIONS=1;
 *  - OV_RUNTIME_EXTENSIONS_DIR (if non-empty) overrides <ov lib dir>/openvino_extensions;
 *  - a missing directory yields an empty list;
 *  - only regular files with the platform shared library suffix are returned, de-duplicated by canonical path
 *    and sorted by file name;
 *  - on POSIX systems the directory and every library must not be writable by other users and must be owned by
 *    root or the current user, otherwise an ov::Exception is thrown.
 */
std::vector<std::filesystem::path> find_runtime_extension_libraries();

/// @brief Implementation detail exposed for tests: scans `dir` with the rules above.
std::vector<std::filesystem::path> scan_runtime_extension_dir(const std::filesystem::path& dir);

}  // namespace ov::runtime_extension_discovery
