// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <limits>

#include "common_test_utils/test_assertions.hpp"
#include "openvino/core/attribute_visitor.hpp"
#include "openvino/core/except.hpp"
#include "openvino/core/op_extension.hpp"
#include "openvino/op/op.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/util/attr_types.hpp"
#include "openvino/runtime/core.hpp"
#include "openvino/runtime/extension/op_attributes.hpp"
#include "openvino/runtime/extension/op_factory.hpp"
#include "openvino/runtime/internal_properties.hpp"

namespace {

class CreateOpTestOp : public ov::op::Op {
public:
    OPENVINO_OP("CreateOpTestOp", "create_op_test");

    CreateOpTestOp() = default;

    void validate_and_infer_types() override {
        NODE_VALIDATION_CHECK(this, m_count >= 0, "count must be non-negative");
        set_output_type(0, get_input_element_type(0), get_input_partial_shape(0));
    }

    bool visit_attributes(ov::AttributeVisitor& visitor) override {
        visitor.on_attribute("alpha", m_alpha);
        visitor.on_attribute("count", m_count);
        visitor.on_attribute("mode", m_mode);
        return true;
    }

    std::shared_ptr<ov::Node> clone_with_new_inputs(const ov::OutputVector& new_args) const override {
        auto op = std::make_shared<CreateOpTestOp>(*this);
        op->set_arguments(new_args);
        return op;
    }

    float m_alpha = 1.0f;
    int64_t m_count = 0;
    std::string m_mode = "default";
};

// Operation with an attribute of every kind that ov::AttributeVisitor offers. Defaults are zero values, so that an
// attribute that is not restored by ov::create_op is detected.
class AttributeKindsOp : public ov::op::Op {
public:
    OPENVINO_OP("AttributeKindsOp", "create_op_test");

    AttributeKindsOp() = default;

    void validate_and_infer_types() override {
        set_output_type(0, get_input_element_type(0), get_input_partial_shape(0));
    }

    bool visit_attributes(ov::AttributeVisitor& visitor) override {
        visitor.on_attribute("flag", m_flag);
        visitor.on_attribute("i8", m_i8);
        visitor.on_attribute("u16", m_u16);
        visitor.on_attribute("i32", m_i32);
        visitor.on_attribute("u32", m_u32);
        visitor.on_attribute("i64", m_i64);
        visitor.on_attribute("u64", m_u64);
        visitor.on_attribute("f32", m_f32);
        visitor.on_attribute("f64", m_f64);
        visitor.on_attribute("text", m_text);
        visitor.on_attribute("type", m_type);
        visitor.on_attribute("mode", m_mode);
        visitor.on_attribute("shape", m_shape);
        visitor.on_attribute("strides", m_strides);
        visitor.on_attribute("i8s", m_i8s);
        visitor.on_attribute("i32s", m_i32s);
        visitor.on_attribute("u32s", m_u32s);
        visitor.on_attribute("i64s", m_i64s);
        visitor.on_attribute("u64s", m_u64s);
        visitor.on_attribute("f32s", m_f32s);
        visitor.on_attribute("f64s", m_f64s);
        visitor.on_attribute("texts", m_texts);
        return true;
    }

    std::shared_ptr<ov::Node> clone_with_new_inputs(const ov::OutputVector& new_args) const override {
        auto op = std::make_shared<AttributeKindsOp>(*this);
        op->set_arguments(new_args);
        return op;
    }

    void set_non_default_values() {
        m_flag = true;
        m_i8 = -5;
        m_u16 = 65000;
        m_i32 = -2000000000;
        m_u32 = 4000000000u;
        m_i64 = -9000000000LL;
        m_u64 = 9000000000ULL;
        m_f32 = 0.5f;
        m_f64 = 1.25;
        m_text = "abc";
        m_type = ov::element::f16;
        m_mode = ov::op::PadMode::REFLECT;
        m_shape = ov::Shape{2, 3};
        m_strides = ov::Strides{1, 2};
        m_i8s = {-1, 7};
        m_i32s = {-1, 7};
        m_u32s = {4000000000u, 6};
        m_i64s = {-9000000000LL, 7};
        m_u64s = {5, 9000000000ULL};
        m_f32s = {0.25f, 0.5f};
        m_f64s = {1.5, 2.5};
        m_texts = {"x", "yz"};
    }

    bool m_flag = false;
    int8_t m_i8 = 0;
    uint16_t m_u16 = 0;
    int32_t m_i32 = 0;
    uint32_t m_u32 = 0;
    int64_t m_i64 = 0;
    uint64_t m_u64 = 0;
    float m_f32 = 0.0f;
    double m_f64 = 0.0;
    std::string m_text;
    ov::element::Type m_type = ov::element::dynamic;
    ov::op::PadMode m_mode = ov::op::PadMode::CONSTANT;
    ov::Shape m_shape;
    ov::Strides m_strides;
    std::vector<int8_t> m_i8s;
    std::vector<int32_t> m_i32s;
    std::vector<uint32_t> m_u32s;
    std::vector<int64_t> m_i64s;
    std::vector<uint64_t> m_u64s;
    std::vector<float> m_f32s;
    std::vector<double> m_f64s;
    std::vector<std::string> m_texts;
};

// Operation with an attribute that has no canonical representation
class UnsupportedAttributeOp : public ov::op::Op {
public:
    OPENVINO_OP("UnsupportedAttributeOp", "create_op_test");

    UnsupportedAttributeOp() = default;

    bool visit_attributes(ov::AttributeVisitor& visitor) override {
        visitor.on_attribute("partial_shape", m_partial_shape);
        return true;
    }

    std::shared_ptr<ov::Node> clone_with_new_inputs(const ov::OutputVector&) const override {
        return std::make_shared<UnsupportedAttributeOp>();
    }

    ov::PartialShape m_partial_shape{2, -1};
};

class CreateOpTest : public ::testing::Test {
protected:
    void SetUp() override {
        m_core.add_extension(std::make_shared<ov::OpExtension<CreateOpTestOp>>());
        m_core.add_extension(std::make_shared<ov::OpExtension<AttributeKindsOp>>());
        m_input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{2, -1});
    }

    ov::Core m_core;
    std::shared_ptr<ov::op::v0::Parameter> m_input;
};

std::shared_ptr<CreateOpTestOp> as_test_op(const ov::OutputVector& outputs) {
    EXPECT_EQ(outputs.size(), 1u);
    return ov::as_type_ptr<CreateOpTestOp>(outputs.at(0).get_node_shared_ptr());
}

}  // namespace

TEST_F(CreateOpTest, CreatesOperationWithAttributes) {
    const auto outputs = ov::create_op(m_core,
                                       "CreateOpTestOp",
                                       "create_op_test",
                                       {m_input},
                                       {{"alpha", 2.5f}, {"count", int64_t{3}}, {"mode", std::string("fast")}});
    const auto op = as_test_op(outputs);
    ASSERT_NE(op, nullptr);
    EXPECT_FLOAT_EQ(op->m_alpha, 2.5f);
    EXPECT_EQ(op->m_count, 3);
    EXPECT_EQ(op->m_mode, "fast");
    EXPECT_EQ(outputs[0].get_partial_shape(), (ov::PartialShape{2, -1}));
}

TEST_F(CreateOpTest, MissingAttributesKeepDefaults) {
    const auto op = as_test_op(ov::create_op(m_core, "CreateOpTestOp", "create_op_test", {m_input}));
    ASSERT_NE(op, nullptr);
    EXPECT_FLOAT_EQ(op->m_alpha, 1.0f);
    EXPECT_EQ(op->m_count, 0);
    EXPECT_EQ(op->m_mode, "default");
}

TEST_F(CreateOpTest, AcceptsAccessorType) {
    // float attributes are visited through a double accessor
    const auto op = as_test_op(ov::create_op(m_core, "CreateOpTestOp", "create_op_test", {m_input}, {{"alpha", 0.5}}));
    ASSERT_NE(op, nullptr);
    EXPECT_FLOAT_EQ(op->m_alpha, 0.5f);
}

TEST_F(CreateOpTest, UnregisteredOperationThrows) {
    OV_EXPECT_THROW(ov::create_op(m_core, "CreateOpTestOp", "other_version", {m_input}),
                    ov::Exception,
                    ::testing::AllOf(::testing::HasSubstr("CreateOpTestOp"),
                                     ::testing::HasSubstr("other_version"),
                                     ::testing::HasSubstr("add_extension")));
}

TEST_F(CreateOpTest, OperationsOfAnotherCoreAreNotVisible) {
    ov::Core other;
    OV_EXPECT_THROW(ov::create_op(other, "CreateOpTestOp", "create_op_test", {m_input}), ov::Exception, ::testing::_);
}

TEST_F(CreateOpTest, RegisteredExtensionsProperty) {
    const auto extensions = m_core.get_property("", ov::internal::registered_extensions);
    EXPECT_EQ(extensions.size(), 2u);
    const auto extension = std::make_shared<ov::OpExtension<CreateOpTestOp>>();
    ov::Core other;
    EXPECT_TRUE(other.get_property("", ov::internal::registered_extensions).empty());
    other.add_extension(extension);
    const auto other_extensions = other.get_property("", ov::internal::registered_extensions);
    ASSERT_EQ(other_extensions.size(), 1u);
    EXPECT_EQ(other_extensions.front(), extension);
    EXPECT_EQ(m_core.get_property("", ov::internal::registered_extensions).size(), 2u);
}

TEST_F(CreateOpTest, BuiltinOperationsAreNotServed) {
    OV_EXPECT_THROW(ov::create_op(m_core, "Relu", "opset1", {m_input}), ov::Exception, ::testing::_);
}

TEST_F(CreateOpTest, UnknownAttributeThrows) {
    OV_EXPECT_THROW_HAS_SUBSTRING(
        ov::create_op(m_core, "CreateOpTestOp", "create_op_test", {m_input}, {{"alhpa", 2.0f}}),
        ov::Exception,
        "alhpa");
}

TEST_F(CreateOpTest, WrongAttributeTypeThrows) {
    OV_EXPECT_THROW_HAS_SUBSTRING(
        ov::create_op(m_core, "CreateOpTestOp", "create_op_test", {m_input}, {{"count", std::string("three")}}),
        ov::Exception,
        "count");
}

TEST_F(CreateOpTest, ValidationErrorIsReported) {
    OV_EXPECT_THROW(ov::create_op(m_core, "CreateOpTestOp", "create_op_test", {m_input}, {{"count", int64_t{-1}}}),
                    ov::Exception,
                    ::testing::_);
}

// The canonical attribute types are the only ones that ov::read_attributes() produces.
TEST_F(CreateOpTest, ReadAttributesReturnsCanonicalTypes) {
    AttributeKindsOp op;
    op.set_non_default_values();
    const auto attrs = ov::read_attributes(op);
    EXPECT_EQ(attrs.size(), 22u);
    EXPECT_EQ(attrs.at("flag").as<bool>(), true);
    for (const auto& name : {"i8", "u16", "i32", "u32", "i64", "u64"}) {
        EXPECT_TRUE(attrs.at(name).is<int64_t>()) << name;
    }
    EXPECT_EQ(attrs.at("u32").as<int64_t>(), 4000000000);
    EXPECT_DOUBLE_EQ(attrs.at("f32").as<double>(), 0.5);
    EXPECT_DOUBLE_EQ(attrs.at("f64").as<double>(), 1.25);
    EXPECT_EQ(attrs.at("text").as<std::string>(), "abc");
    EXPECT_EQ(attrs.at("type").as<std::string>(), "f16");
    EXPECT_EQ(attrs.at("mode").as<std::string>(), "reflect");
    EXPECT_EQ(attrs.at("shape").as<std::vector<int64_t>>(), (std::vector<int64_t>{2, 3}));
    EXPECT_EQ(attrs.at("strides").as<std::vector<int64_t>>(), (std::vector<int64_t>{1, 2}));
    EXPECT_EQ(attrs.at("i8s").as<std::vector<int64_t>>(), (std::vector<int64_t>{-1, 7}));
    EXPECT_EQ(attrs.at("i32s").as<std::vector<int64_t>>(), (std::vector<int64_t>{-1, 7}));
    EXPECT_EQ(attrs.at("u32s").as<std::vector<int64_t>>(), (std::vector<int64_t>{4000000000, 6}));
    EXPECT_EQ(attrs.at("i64s").as<std::vector<int64_t>>(), (std::vector<int64_t>{-9000000000, 7}));
    EXPECT_EQ(attrs.at("u64s").as<std::vector<int64_t>>(), (std::vector<int64_t>{5, 9000000000}));
    EXPECT_EQ(attrs.at("f32s").as<std::vector<double>>(), (std::vector<double>{0.25, 0.5}));
    EXPECT_EQ(attrs.at("f64s").as<std::vector<double>>(), (std::vector<double>{1.5, 2.5}));
    EXPECT_EQ(attrs.at("texts").as<std::vector<std::string>>(), (std::vector<std::string>{"x", "yz"}));
}

// read_attributes() followed by create_op() restores every attribute kind, including the narrow integer and float
// vectors that are exposed with a canonical wider type.
TEST_F(CreateOpTest, ReadAttributesRoundTripsThroughCreateOp) {
    AttributeKindsOp source;
    source.set_non_default_values();
    const auto created =
        ov::create_op(m_core, "AttributeKindsOp", "create_op_test", {m_input}, ov::read_attributes(source));
    ASSERT_EQ(created.size(), 1u);
    const auto op = ov::as_type_ptr<AttributeKindsOp>(created[0].get_node_shared_ptr());
    ASSERT_NE(op, nullptr);
    EXPECT_EQ(op->m_flag, source.m_flag);
    EXPECT_EQ(op->m_i8, source.m_i8);
    EXPECT_EQ(op->m_u16, source.m_u16);
    EXPECT_EQ(op->m_i32, source.m_i32);
    EXPECT_EQ(op->m_u32, source.m_u32);
    EXPECT_EQ(op->m_i64, source.m_i64);
    EXPECT_EQ(op->m_u64, source.m_u64);
    EXPECT_EQ(op->m_f32, source.m_f32);
    EXPECT_EQ(op->m_f64, source.m_f64);
    EXPECT_EQ(op->m_text, source.m_text);
    EXPECT_EQ(op->m_type, source.m_type);
    EXPECT_EQ(op->m_mode, source.m_mode);
    EXPECT_EQ(op->m_shape, source.m_shape);
    EXPECT_EQ(op->m_strides, source.m_strides);
    EXPECT_EQ(op->m_i8s, source.m_i8s);
    EXPECT_EQ(op->m_i32s, source.m_i32s);
    EXPECT_EQ(op->m_u32s, source.m_u32s);
    EXPECT_EQ(op->m_i64s, source.m_i64s);
    EXPECT_EQ(op->m_u64s, source.m_u64s);
    EXPECT_EQ(op->m_f32s, source.m_f32s);
    EXPECT_EQ(op->m_f64s, source.m_f64s);
    EXPECT_EQ(op->m_texts, source.m_texts);

    const auto expected = ov::read_attributes(source);
    const auto actual = ov::read_attributes(*op);
    ASSERT_EQ(actual.size(), expected.size());
    for (const auto& [name, value] : expected) {
        EXPECT_TRUE(actual.at(name) == value) << name;
    }
}

TEST_F(CreateOpTest, NarrowVectorAttributeOutOfRangeThrows) {
    OV_EXPECT_THROW_HAS_SUBSTRING(ov::create_op(m_core,
                                                "AttributeKindsOp",
                                                "create_op_test",
                                                {m_input},
                                                {{"i32s", std::vector<int64_t>{int64_t{1} << 40}}}),
                                  ov::Exception,
                                  "i32s");
    OV_EXPECT_THROW_HAS_SUBSTRING(
        ov::create_op(m_core, "AttributeKindsOp", "create_op_test", {m_input}, {{"u32s", std::vector<int64_t>{-1}}}),
        ov::Exception,
        "u32s");
}

TEST_F(CreateOpTest, ReadAttributesRejectsAttributeWithoutCanonicalType) {
    UnsupportedAttributeOp op;
    OV_EXPECT_THROW_HAS_SUBSTRING(ov::read_attributes(op), ov::Exception, "partial_shape");
}

TEST_F(CreateOpTest, ReadAttributesRejectsIntegerThatDoesNotFitInt64) {
    AttributeKindsOp op;
    op.m_u64s = {std::numeric_limits<uint64_t>::max()};
    OV_EXPECT_THROW_HAS_SUBSTRING(ov::read_attributes(op), ov::Exception, "u64s");
}
