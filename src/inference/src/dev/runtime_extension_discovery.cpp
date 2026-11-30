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

#ifndef _WIN32
void check_posix_permissions(const std::filesystem::path& path) {
    struct stat st {};
    OPENVINO_ASSERT(::stat(path.c_str(), &st) == 0, "Cannot stat runtime extension path ", path);
    OPENVINO_ASSERT((st.st_mode & S_IWOTH) == 0,
                    "Refusing to load runtime extensions: ",
                    path,
                    " is writable by other users");
    const auto uid = ::geteuid();
    OPENVINO_ASSERT(st.st_uid == 0 || st.st_uid == uid,
                    "Refusing to load runtime extensions: ",
                    path,
                    " is owned by another user (uid ",
                    st.st_uid,
                    ")");
}
#else
void check_posix_permissions(const std::filesystem::path&) {}
#endif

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

std::vector<std::filesystem::path> scan_runtime_extension_dir(const std::filesystem::path& dir) {
    std::error_code ec;
    if (dir.empty() || !std::filesystem::is_directory(dir, ec)) {
        return {};
    }
    check_posix_permissions(dir);

    std::set<std::filesystem::path> canonical_seen;
    std::vector<std::filesystem::path> libs;
    for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
        if (!entry.is_regular_file(ec) || !has_library_suffix(entry.path())) {
            continue;
        }
        const auto canonical = std::filesystem::weakly_canonical(entry.path(), ec);
        const auto& key = ec ? entry.path() : canonical;
        if (!canonical_seen.insert(key).second) {
            continue;
        }
        check_posix_permissions(key);
        libs.push_back(key);
    }
    std::sort(libs.begin(), libs.end(), [](const auto& a, const auto& b) {
        return a.filename() < b.filename();
    });
    return libs;
}

std::vector<std::filesystem::path> find_runtime_extension_libraries() {
    if (ov::util::getenv_bool(kDisableEnv)) {
        return {};
    }
    const auto env_dir = ov::util::getenv_string(kDirEnv);
    const std::filesystem::path dir =
        env_dir.empty() ? ov::util::get_ov_lib_path() / kDefaultSubdir : ov::util::make_path(env_dir);
    return scan_runtime_extension_dir(dir);
}

}  // namespace ov::runtime_extension_discovery
