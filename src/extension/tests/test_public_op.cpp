// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// UT-PUB: extension operations are available to OpenVINO users through IR (read_model) and the dev API
// (ov::create_op) only when the extension library is loaded. The tests depend on OpenVINO only.

#include <gtest/gtest.h>

#include "openvino/core/except.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/runtime/core.hpp"
#include "openvino/runtime/extension/op_factory.hpp"
#include "test_utils.hpp"

using namespace ov_ext_test;

namespace {

std::shared_ptr<ov::Model> make_model() {
    return make_scale_add_model(core_with_extension(), ov::element::f32, {-1, 4, -1, -1}, 2.5f, -1.0f);
}

void expect_missing_op_error(const ov::Exception& e) {
    const std::string msg = e.what();
    EXPECT_NE(msg.find("ExtScaleAdd"), std::string::npos) << msg;
    EXPECT_NE(msg.find("ve1"), std::string::npos) << msg;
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
        expect_missing_op_error(e);
    }
}

TEST(RuntimeExtensionPublicOp, ReadModelWorksWithExplicitExtension) {
    const auto ir = serialize(make_model());
    auto core = core_with_extension();
    auto model = core.read_model(ir.xml, ir.weights());
    auto op = find_scale_add(model);
    ASSERT_NE(op, nullptr);
    EXPECT_FLOAT_EQ(get_double_attribute(op, "alpha"), 2.5f);
    EXPECT_FLOAT_EQ(get_double_attribute(op, "beta"), -1.0f);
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
    EXPECT_NE(find_scale_add(model), nullptr);
}

TEST(RuntimeExtensionPublicOp, RoundTripKeepsAttributes) {
    auto core = core_with_extension();
    const auto ir1 = serialize(make_model());
    auto model = core.read_model(ir1.xml, ir1.weights());
    const auto ir2 = serialize(model);
    auto model2 = core.read_model(ir2.xml, ir2.weights());
    auto op = find_scale_add(model2);
    ASSERT_NE(op, nullptr);
    EXPECT_FLOAT_EQ(get_double_attribute(op, "alpha"), 2.5f);
}

TEST(RuntimeExtensionPublicOp, CpuReportsUnsupported) {
    auto core = core_with_extension();
    const auto ir = serialize(make_model());
    auto model = core.read_model(ir.xml, ir.weights());
    const auto supported = core.query_model(model, "CPU");
    EXPECT_EQ(supported.count(find_scale_add(model)->get_friendly_name()), 0u);
    EXPECT_THROW(core.compile_model(model, "CPU"), ov::Exception);
}

TEST(RuntimeExtensionPublicOp, CreateOpFailsWithoutExtension) {
    auto disable = disable_discovery();
    ov::Core core;
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 4});
    try {
        ov::create_op(core, "ExtScaleAdd", "ve1", {x}, {{"alpha", 2.0f}});
        FAIL() << "create_op must fail without the extension";
    } catch (const ov::Exception& e) {
        expect_missing_op_error(e);
    }
}

TEST(RuntimeExtensionPublicOp, CreateOpWithExplicitExtension) {
    auto core = core_with_extension();
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{2, -1});
    const auto outputs = ov::create_op(core, "ExtScaleAdd", "ve1", {x}, {{"alpha", 0.5f}, {"beta", 3.0f}});
    ASSERT_EQ(outputs.size(), 1u);
    const auto op = outputs[0].get_node_shared_ptr();
    EXPECT_STREQ(op->get_type_info().name, "ExtScaleAdd");
    EXPECT_STREQ(op->get_type_info().version_id, "ve1");
    EXPECT_FLOAT_EQ(get_double_attribute(op, "alpha"), 0.5f);
    EXPECT_FLOAT_EQ(get_double_attribute(op, "beta"), 3.0f);
    EXPECT_EQ(outputs[0].get_element_type(), ov::element::f16);
    EXPECT_EQ(outputs[0].get_partial_shape(), (ov::PartialShape{2, -1}));
}

TEST(RuntimeExtensionPublicOp, CreateOpWithAutoDiscovery) {
    TempDir dir;
    std::filesystem::copy_file(extension_library(), dir.path() / extension_library().filename());
    EnvGuard disable("OV_DISABLE_AUTO_RUNTIME_EXTENSIONS", std::nullopt);
    EnvGuard env("OV_RUNTIME_EXTENSIONS_DIR", dir.path().string());
    ov::Core core;
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 4});
    EXPECT_NO_THROW(ov::create_op(core, "ExtScaleAdd", "ve1", {x}));
}

TEST(RuntimeExtensionPublicOp, CreateOpMatchesReadModel) {
    auto core = core_with_extension();
    auto created = make_model();
    const auto ir = serialize(created);
    auto read = core.read_model(ir.xml, ir.weights());
    const auto a = find_scale_add(created);
    const auto b = find_scale_add(read);
    ASSERT_NE(a, nullptr);
    ASSERT_NE(b, nullptr);
    EXPECT_EQ(a->get_type_info(), b->get_type_info());
    EXPECT_FLOAT_EQ(get_double_attribute(a, "alpha"), get_double_attribute(b, "alpha"));
    EXPECT_FLOAT_EQ(get_double_attribute(a, "beta"), get_double_attribute(b, "beta"));
}

TEST(RuntimeExtensionPublicOp, CreateOpRejectsInvalidAttributes) {
    auto core = core_with_extension();
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 4});
    EXPECT_THROW(ov::create_op(core, "ExtScaleAdd", "ve1", {x}, {{"gamma", 1.0f}}), ov::Exception);
    EXPECT_THROW(ov::create_op(core, "ExtScaleAdd", "ve1", {x}, {{"alpha", std::string("2")}}), ov::Exception);
    auto i32 = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{1, 4});
    EXPECT_THROW(ov::create_op(core, "ExtScaleAdd", "ve1", {i32}), ov::Exception);
}

TEST(RuntimeExtensionPublicOp, ReluAttributeRoundTrip) {
    auto core = core_with_extension();
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 4});
    auto relu_op = ov::create_op(core, "ExtScaleAdd", "ve1", {x}, {{"alpha", 2.0f}, {"relu", true}});
    const auto ir = serialize(std::make_shared<ov::Model>(relu_op, ov::ParameterVector{x}));
    EXPECT_NE(ir.xml.find("relu=\"true\""), std::string::npos) << ir.xml;

    auto model = core.read_model(ir.xml, ir.weights());
    EXPECT_NE(serialize(model).xml.find("relu=\"true\""), std::string::npos);

    EXPECT_THROW(ov::create_op(core, "ExtScaleAdd", "ve1", {x}, {{"relu", std::string("yes")}}), ov::Exception);
}

// IR written before the relu attribute existed has no such attribute: it must read as relu = false.
TEST(RuntimeExtensionPublicOp, MissingReluAttributeDefaultsToFalse) {
    auto ir = serialize(make_model());
    const std::string attr = " relu=\"false\"";
    const auto pos = ir.xml.find(attr);
    ASSERT_NE(pos, std::string::npos) << ir.xml;
    ir.xml.erase(pos, attr.size());
    ASSERT_EQ(ir.xml.find("relu="), std::string::npos);

    auto core = core_with_extension();
    auto model = core.read_model(ir.xml, ir.weights());
    EXPECT_NE(serialize(model).xml.find("relu=\"false\""), std::string::npos);
}
