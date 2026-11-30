// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <optional>
#include <random>
#include <sstream>
#include <string>

#include "openvino/core/model.hpp"
#include "openvino/pass/serialize.hpp"
#include "openvino/runtime/tensor.hpp"

namespace ov_ext_test {

inline std::filesystem::path extension_library() {
    return std::filesystem::path(OV_EXT_LIBRARY_PATH);
}

inline std::filesystem::path mock_library(const std::string& kind_lower) {
    return std::filesystem::path(OV_EXT_MOCK_DIR) /
           (std::string(OV_EXT_MOCK_PREFIX) + "ov_runtime_ext_mock_" + kind_lower + OV_EXT_MOCK_SUFFIX);
}

/// Sets (or unsets) an environment variable for the lifetime of the guard.
class EnvGuard {
public:
    EnvGuard(const char* name, const std::optional<std::string>& value) : m_name(name) {
        if (const char* old = std::getenv(name)) {
            m_old = std::string(old);
        }
        set(value);
    }
    ~EnvGuard() {
        set(m_old);
    }
    EnvGuard(const EnvGuard&) = delete;
    EnvGuard& operator=(const EnvGuard&) = delete;

private:
    void set(const std::optional<std::string>& value) {
#ifdef _WIN32
        _putenv_s(m_name.c_str(), value ? value->c_str() : "");
#else
        if (value) {
            ::setenv(m_name.c_str(), value->c_str(), 1);
        } else {
            ::unsetenv(m_name.c_str());
        }
#endif
    }
    std::string m_name;
    std::optional<std::string> m_old;
};

/// Disables automatic runtime extension discovery for the lifetime of the guard.
inline EnvGuard disable_discovery() {
    return EnvGuard("OV_DISABLE_AUTO_RUNTIME_EXTENSIONS", std::string("1"));
}

/// Temporary directory removed on destruction.
class TempDir {
public:
    TempDir() {
        std::random_device rd;
        m_path = std::filesystem::temp_directory_path() / ("ov_ext_test_" + std::to_string(rd()));
        std::filesystem::create_directories(m_path);
        std::filesystem::permissions(m_path,
                                     std::filesystem::perms::owner_all | std::filesystem::perms::group_read |
                                         std::filesystem::perms::group_exec | std::filesystem::perms::others_read |
                                         std::filesystem::perms::others_exec);
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(m_path, ec);
    }
    const std::filesystem::path& path() const {
        return m_path;
    }

private:
    std::filesystem::path m_path;
};

struct SerializedModel {
    std::string xml;
    std::string bin;
    ov::Tensor weights() const {
        ov::Tensor t(ov::element::u8, ov::Shape{bin.size()});
        if (!bin.empty()) {
            std::memcpy(t.data(), bin.data(), bin.size());
        }
        return t;
    }
};

inline SerializedModel serialize(const std::shared_ptr<ov::Model>& model) {
    std::stringstream xml, bin;
    ov::pass::Serialize(xml, bin).run_on_model(model);
    return {xml.str(), bin.str()};
}

}  // namespace ov_ext_test
