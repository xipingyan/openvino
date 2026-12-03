// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "runtime_extension_discovery.hpp"

#include <algorithm>
#include <set>
#include <system_error>

#include "openvino/core/except.hpp"
#include "openvino/runtime/extension/kernel_provider_extension.hpp"
#include "openvino/util/env_util.hpp"
#include "openvino/util/file_util.hpp"

#ifndef _WIN32
#    include <sys/stat.h>
#    include <unistd.h>
#endif

ov::KernelProviderExtension::~KernelProviderExtension() = default;

namespace ov::runtime_extension_discovery {
namespace {

// Returns false if `path` must not be loaded. Rejections throw in strict mode and are reported as warnings otherwise.
bool check_posix_permissions(const std::filesystem::path& path, DiscoveryResult& result) {
#ifndef _WIN32
    struct stat st {};
    std::string error;
    if (::stat(path.c_str(), &st) != 0) {
        error = "Cannot stat runtime extension path " + ov::util::path_to_string(path);
    } else if ((st.st_mode & S_IWOTH) != 0) {
        error =
            "Refusing to load runtime extensions: " + ov::util::path_to_string(path) + " is writable by other users";
    } else if (st.st_uid != 0 && st.st_uid != ::geteuid()) {
        error = "Refusing to load runtime extensions: " + ov::util::path_to_string(path) +
                " is owned by another user (uid " + std::to_string(st.st_uid) +
                ") that is neither root nor the current user";
    }
    if (!error.empty()) {
        OPENVINO_ASSERT(!result.strict, error);
        result.warnings.push_back(error + ", skipped");
        return false;
    }
#else
    (void)path;
    (void)result;
#endif
    return true;
}

bool has_library_suffix(const std::filesystem::path& path) {
    const auto ext = path.extension().string();
#if defined(_WIN32)
    return ext == ".dll";
#elif defined(__APPLE__)
    return ext == ".dylib" || ext == ".so";
#else
    return ext == ".so";
#endif
}

}  // namespace

DiscoveryResult scan_runtime_extension_dir(const std::filesystem::path& dir, bool strict) {
    DiscoveryResult result;
    result.strict = strict;
    std::error_code ec;
    if (dir.empty() || !std::filesystem::is_directory(dir, ec)) {
        return result;
    }
    if (!check_posix_permissions(dir, result)) {
        return result;
    }

    std::set<std::filesystem::path> canonical_seen;
    for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
        if (!entry.is_regular_file(ec) || !has_library_suffix(entry.path())) {
            continue;
        }
        const auto canonical = std::filesystem::weakly_canonical(entry.path(), ec);
        const auto& key = ec ? entry.path() : canonical;
        if (!canonical_seen.insert(key).second) {
            continue;
        }
        if (check_posix_permissions(key, result)) {
            result.libraries.push_back(key);
        }
    }
    std::sort(result.libraries.begin(), result.libraries.end(), [](const auto& a, const auto& b) {
        return a.filename() < b.filename();
    });
    return result;
}

DiscoveryResult find_runtime_extension_libraries() {
    if (ov::util::getenv_bool(kDisableEnv)) {
        return {};
    }
    const auto env_dir = ov::util::getenv_string(kDirEnv);
    if (!env_dir.empty()) {
        return scan_runtime_extension_dir(ov::util::make_path(env_dir), true);
    }
    return scan_runtime_extension_dir(ov::util::get_ov_lib_path() / kDefaultSubdir, false);
}

}  // namespace ov::runtime_extension_discovery
