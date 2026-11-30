// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// UT-PUB: an IR containing an extension operation fails to load without the extension library and works with it.

#include <gtest/gtest.h>

#include "openvino/core/except.hpp"
#include "openvino/op/extension/ve1/ext_scale_add.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/runtime/core.hpp"
#include "test_utils.hpp"

using namespace ov_ext_test;
using ov::op::extension::ve1::ExtScaleAdd;

namespace {

std::shared_ptr<ov::Model> make_model() {
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, 4, -1, -1});
    auto y = std::make_shared<ExtScaleAdd>(x, 2.5f, -1.0f);
    return std::make_shared<ov::Model>(ov::OutputVector{y}, ov::ParameterVector{x});
}

std::shared_ptr<ExtScaleAdd> find_op(const std::shared_ptr<ov::Model>& model) {
    for (const auto& op : model->get_ordered_ops()) {
        if (auto r = ov::as_type_ptr<ExtScaleAdd>(op)) {
            return r;
        }
    }
    return nullptr;
}

}  // namespace

TEST(RuntimeExtensionPublicOp, SerializedIrUsesVeVersion) {
    const auto ir = serialize(make_model());
    EXPECT_NE(ir.xml.find("type=\"ExtScaleAdd\" version=\"ve1\""), std::string::npos) << ir.xml;
}

TEST(RuntimeExtensionPublicOp, ReadModelFailsWithoutExtension) {
    const auto ir = serialize(make_model());
    auto disable = disable_discovery();
    ov::Core core;
    try {
        core.read_model(ir.xml, ir.weights());
        FAIL() << "read_model must fail without the extension";
    } catch (const ov::Exception& e) {
        const std::string msg = e.what();
        EXPECT_NE(msg.find("ExtScaleAdd"), std::string::npos) << msg;
        EXPECT_NE(msg.find("ve1"), std::string::npos) << msg;
    }
}

TEST(RuntimeExtensionPublicOp, ReadModelWorksWithExplicitExtension) {
    const auto ir = serialize(make_model());
    auto disable = disable_discovery();
    ov::Core core;
    core.add_extension(extension_library());
    auto model = core.read_model(ir.xml, ir.weights());
    auto op = find_op(model);
    ASSERT_NE(op, nullptr);
    EXPECT_FLOAT_EQ(op->get_alpha(), 2.5f);
    EXPECT_FLOAT_EQ(op->get_beta(), -1.0f);
    EXPECT_EQ(op->get_output_partial_shape(0), (ov::PartialShape{-1, 4, -1, -1}));
}

TEST(RuntimeExtensionPublicOp, ReadModelWorksWithAutoDiscovery) {
    const auto ir = serialize(make_model());
    TempDir dir;
    std::filesystem::copy_file(extension_library(), dir.path() / extension_library().filename());
    EnvGuard disable("OV_DISABLE_AUTO_RUNTIME_EXTENSIONS", std::nullopt);
    EnvGuard env("OV_RUNTIME_EXTENSIONS_DIR", dir.path().string());
    ov::Core core;
    auto model = core.read_model(ir.xml, ir.weights());
    EXPECT_NE(find_op(model), nullptr);
}

TEST(RuntimeExtensionPublicOp, RoundTripKeepsAttributes) {
    auto disable = disable_discovery();
    ov::Core core;
    core.add_extension(extension_library());
    const auto ir1 = serialize(make_model());
    auto model = core.read_model(ir1.xml, ir1.weights());
    const auto ir2 = serialize(model);
    auto model2 = core.read_model(ir2.xml, ir2.weights());
    auto op = find_op(model2);
    ASSERT_NE(op, nullptr);
    EXPECT_FLOAT_EQ(op->get_alpha(), 2.5f);
}

TEST(RuntimeExtensionPublicOp, CpuReportsUnsupported) {
    auto disable = disable_discovery();
    ov::Core core;
    core.add_extension(extension_library());
    const auto ir = serialize(make_model());
    auto model = core.read_model(ir.xml, ir.weights());
    const auto supported = core.query_model(model, "CPU");
    EXPECT_EQ(supported.count(find_op(model)->get_friendly_name()), 0u);
    EXPECT_THROW(core.compile_model(model, "CPU"), ov::Exception);
}
