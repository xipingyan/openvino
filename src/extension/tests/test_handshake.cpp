// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// UT-1: C ABI handshake and version window.

#include <gtest/gtest.h>

#include "openvino/core/except.hpp"
#include "openvino/core/so_extension.hpp"
#include "openvino/core/version.hpp"
#include "openvino/runtime/core.hpp"
#include "openvino/util/shared_object.hpp"
#include "test_utils.hpp"

namespace {

using ov_ext_test::mock_library;

OvRuntimeExtensionManifest make_valid_manifest() {
    static int dummy = 0;
    OvRuntimeExtensionManifest m{};
    m.struct_size = sizeof(m);
    m.abi_major = OV_RUNTIME_EXTENSION_ABI_MAJOR;
    m.abi_minor = OV_RUNTIME_EXTENSION_ABI_MINOR;
    m.ov_version_major = OPENVINO_VERSION_MAJOR;
    m.ov_version_minor = OPENVINO_VERSION_MINOR;
    m.ov_version_patch = OPENVINO_VERSION_PATCH;
    m.toolchain_abi_flags = ov_runtime_extension_current_toolchain_flags();
    m.extension_name = "test";
    m.extension_version = "0";
    m.extension_payload = &dummy;
    m.extension_count = 0;
    return m;
}

void validate(const OvRuntimeExtensionManifest& m, uint32_t prev_major = 0, uint32_t prev_minor = 0) {
    ov::detail::validate_runtime_extension_manifest(m,
                                                    OV_RUNTIME_EXTENSION_ABI_MAJOR,
                                                    OV_RUNTIME_EXTENSION_ABI_MINOR,
                                                    OPENVINO_VERSION_MAJOR,
                                                    OPENVINO_VERSION_MINOR,
                                                    prev_major,
                                                    prev_minor,
                                                    ov_runtime_extension_current_toolchain_flags());
}

int destroy_count(const std::shared_ptr<void>& so) {
    using Fn = int (*)();
    return reinterpret_cast<Fn>(ov::util::get_symbol(so, "ov_runtime_ext_mock_destroy_count"))();
}

}  // namespace

TEST(RuntimeExtensionHandshake, ValidateCurrentVersion) {
    EXPECT_NO_THROW(validate(make_valid_manifest()));
}

TEST(RuntimeExtensionHandshake, ValidatePrevReleaseWindowOnlyWhenEnabled) {
    auto m = make_valid_manifest();
    m.ov_version_minor = OPENVINO_VERSION_MINOR + 7;  // pretend the extension was built for another release
    EXPECT_THROW(validate(m), ov::Exception);         // window disabled by default
    EXPECT_NO_THROW(validate(m, OPENVINO_VERSION_MAJOR, OPENVINO_VERSION_MINOR + 7));
}

TEST(RuntimeExtensionHandshake, ValidateRejectsOtherVersions) {
    auto older = make_valid_manifest();
    older.ov_version_major -= 2;
    EXPECT_THROW(validate(older, OPENVINO_VERSION_MAJOR - 1, 0), ov::Exception);
    auto newer = make_valid_manifest();
    newer.ov_version_major += 1;
    EXPECT_THROW(validate(newer, OPENVINO_VERSION_MAJOR - 1, 0), ov::Exception);
}

TEST(RuntimeExtensionHandshake, ValidateRejectsAbiAndToolchainMismatch) {
    auto abi_major = make_valid_manifest();
    abi_major.abi_major += 1;
    EXPECT_THROW(validate(abi_major), ov::Exception);
    auto abi_minor = make_valid_manifest();
    abi_minor.abi_minor += 1;
    EXPECT_THROW(validate(abi_minor), ov::Exception);
    auto toolchain = make_valid_manifest();
    toolchain.toolchain_abi_flags ^= OV_EXT_TOOLCHAIN_CXX11_ABI_MASK;
    EXPECT_THROW(validate(toolchain), ov::Exception);
}

TEST(RuntimeExtensionHandshake, ValidateDoesNotReadPointersOfOtherAbiMajor) {
    // A different ABI major may change the layout: the string pointers must not be dereferenced before the check.
    auto m = make_valid_manifest();
    m.abi_major += 1;
    m.extension_name = reinterpret_cast<const char*>(0x10);
    m.extension_version = reinterpret_cast<const char*>(0x10);
    EXPECT_THROW(validate(m), ov::Exception);
}

TEST(RuntimeExtensionHandshake, ManifestSizeOfAbi1_0IsFrozen) {
    // New fields are appended after destroy_payload by later minor versions; the ABI 1.0 size must not follow them.
    constexpr size_t kSizeOfV1_0 =
        offsetof(OvRuntimeExtensionManifest, destroy_payload) + sizeof(ov_runtime_extension_destroy_fn);
    EXPECT_EQ(OV_RUNTIME_EXTENSION_MANIFEST_V1_0_SIZE, kSizeOfV1_0);
    EXPECT_LE(OV_RUNTIME_EXTENSION_MANIFEST_V1_0_SIZE, sizeof(OvRuntimeExtensionManifest));
}

TEST(RuntimeExtensionHandshake, ValidateRejectsIncompletePayload) {
    auto m = make_valid_manifest();
    m.extension_count = 1;  // but no get_extension / destroy_payload
    EXPECT_THROW(validate(m), ov::Exception);
    auto small = make_valid_manifest();
    small.struct_size = 16;
    EXPECT_THROW(validate(small), ov::Exception);
}

TEST(RuntimeExtensionHandshake, MockOkLoadsAndDestroysPayloadOnce) {
    auto so = ov::util::load_shared_object(mock_library("ok"));
    ASSERT_TRUE(ov::detail::has_runtime_extension_entry(so));
    const int before = destroy_count(so);
    {
        auto exts = ov::detail::load_runtime_extensions(so);
        EXPECT_EQ(exts.size(), 1u);
    }
    EXPECT_EQ(destroy_count(so), before + 1);
}

TEST(RuntimeExtensionHandshake, MockFailuresAreReportedAndPayloadIsReleased) {
    for (const auto* kind : {"ov_next_minor", "ov_prev_major", "abi_major", "abi_minor", "toolchain"}) {
        SCOPED_TRACE(kind);
        auto so = ov::util::load_shared_object(mock_library(kind));
        const int before = destroy_count(so);
        EXPECT_THROW(ov::detail::load_runtime_extensions(so), ov::Exception);
        EXPECT_EQ(destroy_count(so), before + 1) << "payload must be destroyed when the handshake fails";
        // load_extensions() must not fall back to the legacy entry point for a runtime extension library.
        EXPECT_THROW(ov::detail::load_extensions(so), ov::Exception);
    }
}

TEST(RuntimeExtensionHandshake, MockSmallStructAndEntryErrorNeverTouchPayload) {
    for (const auto* kind : {"small_struct", "entry_error"}) {
        SCOPED_TRACE(kind);
        auto so = ov::util::load_shared_object(mock_library(kind));
        const int before = destroy_count(so);
        EXPECT_THROW(ov::detail::load_runtime_extensions(so), ov::Exception);
        EXPECT_EQ(destroy_count(so), before);
    }
}

TEST(RuntimeExtensionHandshake, LegacyEntryFallback) {
    auto so = ov::util::load_shared_object(mock_library("legacy"));
    EXPECT_FALSE(ov::detail::has_runtime_extension_entry(so));
    EXPECT_THROW(ov::detail::load_runtime_extensions(so), ov::Exception);
    std::vector<ov::Extension::Ptr> exts;
    EXPECT_NO_THROW(exts = ov::detail::load_extensions(so));
    EXPECT_EQ(exts.size(), 1u);
}

TEST(RuntimeExtensionHandshake, CoreAddExtensionReportsHandshakeError) {
    auto guard = ov_ext_test::disable_discovery();
    ov::Core core;
    try {
        core.add_extension(mock_library("ov_next_minor"));
        FAIL() << "add_extension must fail";
    } catch (const ov::Exception& e) {
        const std::string msg = e.what();
        EXPECT_NE(msg.find("was built for OpenVINO"), std::string::npos) << msg;
        EXPECT_EQ(msg.find("Cannot find entry point"), std::string::npos) << msg;
    }
}

TEST(RuntimeExtensionHandshake, RealExtensionDuplicateLoadIsIdempotent) {
    auto guard = ov_ext_test::disable_discovery();
    ov::Core core;
    EXPECT_NO_THROW(core.add_extension(ov_ext_test::extension_library()));
    EXPECT_NO_THROW(core.add_extension(ov_ext_test::extension_library()));
}
