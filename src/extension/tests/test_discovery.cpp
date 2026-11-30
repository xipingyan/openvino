// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// UT-AUTO: automatic discovery of runtime extensions.

#include <gtest/gtest.h>

#include "openvino/core/except.hpp"
#include "openvino/op/extension/ve1/ext_scale_add.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/runtime/core.hpp"
#include "openvino/util/file_util.hpp"
#include "test_utils.hpp"

namespace fs = std::filesystem;
using namespace ov_ext_test;

namespace {

std::shared_ptr<ov::Model> make_scale_add_model() {
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 3, 8, 8});
    auto y = std::make_shared<ov::op::extension::ve1::ExtScaleAdd>(x, 2.5f, -1.0f);
    return std::make_shared<ov::Model>(ov::OutputVector{y}, ov::ParameterVector{x});
}

void copy_into(const fs::path& lib, const fs::path& dir) {
    fs::copy_file(lib, dir / lib.filename(), fs::copy_options::overwrite_existing);
}

}  // namespace

TEST(RuntimeExtensionDiscovery, EnvDirectoryIsScanned) {
    TempDir dir;
    copy_into(extension_library(), dir.path());
    EnvGuard disable("OV_DISABLE_AUTO_RUNTIME_EXTENSIONS", std::nullopt);
    EnvGuard env("OV_RUNTIME_EXTENSIONS_DIR", dir.path().string());

    const auto ir = serialize(make_scale_add_model());
    ov::Core core;
    std::shared_ptr<ov::Model> model;
    ASSERT_NO_THROW(model = core.read_model(ir.xml, ir.weights()));
    EXPECT_EQ(model->get_ordered_ops().size(), 3u);
}

TEST(RuntimeExtensionDiscovery, DisabledDiscoveryLoadsNothing) {
    TempDir dir;
    copy_into(extension_library(), dir.path());
    EnvGuard env("OV_RUNTIME_EXTENSIONS_DIR", dir.path().string());
    auto disable = disable_discovery();

    const auto ir = serialize(make_scale_add_model());
    ov::Core core;
    EXPECT_THROW(core.read_model(ir.xml, ir.weights()), ov::Exception);
}

TEST(RuntimeExtensionDiscovery, MissingDirectoryIsIgnored) {
    EnvGuard disable("OV_DISABLE_AUTO_RUNTIME_EXTENSIONS", std::nullopt);
    EnvGuard env("OV_RUNTIME_EXTENSIONS_DIR", (fs::temp_directory_path() / "ov_ext_test_does_not_exist").string());
    EXPECT_NO_THROW(ov::Core{});
}

TEST(RuntimeExtensionDiscovery, BrokenLibraryFailsFast) {
    TempDir dir;
    copy_into(mock_library("ov_next_minor"), dir.path());
    EnvGuard disable("OV_DISABLE_AUTO_RUNTIME_EXTENSIONS", std::nullopt);
    EnvGuard env("OV_RUNTIME_EXTENSIONS_DIR", dir.path().string());
    try {
        ov::Core core;
        FAIL() << "Core construction must fail";
    } catch (const ov::Exception& e) {
        const std::string msg = e.what();
        EXPECT_NE(msg.find("ov_runtime_ext_mock_ov_next_minor"), std::string::npos) << msg;
        EXPECT_NE(msg.find("OV_DISABLE_AUTO_RUNTIME_EXTENSIONS"), std::string::npos) << msg;
    }
}

TEST(RuntimeExtensionDiscovery, LegacyLibraryIsNotAutoLoaded) {
    TempDir dir;
    copy_into(mock_library("legacy"), dir.path());
    EnvGuard disable("OV_DISABLE_AUTO_RUNTIME_EXTENSIONS", std::nullopt);
    EnvGuard env("OV_RUNTIME_EXTENSIONS_DIR", dir.path().string());
    EXPECT_THROW(ov::Core{}, ov::Exception);
}

// A stale or broken library in the default directory must not prevent ov::Core from being created.
TEST(RuntimeExtensionDiscovery, BrokenLibraryInDefaultDirectoryIsSkipped) {
    const auto default_dir = ov::util::get_ov_lib_path() / "openvino_extensions";
    if (!fs::is_directory(default_dir)) {
        GTEST_SKIP() << "Default runtime extension directory does not exist: " << default_dir;
    }
    const auto broken = default_dir / ("zz_test_broken_" + mock_library("ov_next_minor").filename().string());
    fs::copy_file(mock_library("ov_next_minor"), broken, fs::copy_options::overwrite_existing);
    struct Remove {
        fs::path p;
        ~Remove() {
            std::error_code ec;
            fs::remove(p, ec);
        }
    } remove{broken};
    EnvGuard disable("OV_DISABLE_AUTO_RUNTIME_EXTENSIONS", std::nullopt);
    EnvGuard env("OV_RUNTIME_EXTENSIONS_DIR", std::nullopt);
    EXPECT_NO_THROW(ov::Core{});
}

#ifndef _WIN32
TEST(RuntimeExtensionDiscovery, WorldWritableDirectoryIsRejected) {
    TempDir dir;
    copy_into(extension_library(), dir.path());
    fs::permissions(dir.path(), fs::perms::others_write, fs::perm_options::add);
    EnvGuard disable("OV_DISABLE_AUTO_RUNTIME_EXTENSIONS", std::nullopt);
    EnvGuard env("OV_RUNTIME_EXTENSIONS_DIR", dir.path().string());
    try {
        ov::Core core;
        FAIL() << "Core construction must fail";
    } catch (const ov::Exception& e) {
        EXPECT_NE(std::string(e.what()).find("writable by other users"), std::string::npos) << e.what();
    }
}
#endif
