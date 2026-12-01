// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include "openvino/core/attribute_visitor.hpp"
#include "openvino/core/except.hpp"
#include "openvino/core/op_extension.hpp"
#include "openvino/op/op.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/runtime/core.hpp"
#include "openvino/runtime/extension/op_factory.hpp"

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

class CreateOpTest : public ::testing::Test {
protected:
    void SetUp() override {
        m_core.add_extension(std::make_shared<ov::OpExtension<CreateOpTestOp>>());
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
    try {
        ov::create_op(m_core, "CreateOpTestOp", "other_version", {m_input});
        FAIL() << "create_op must throw for an unregistered operation";
    } catch (const ov::Exception& e) {
        const std::string msg = e.what();
        EXPECT_NE(msg.find("CreateOpTestOp"), std::string::npos) << msg;
        EXPECT_NE(msg.find("other_version"), std::string::npos) << msg;
        EXPECT_NE(msg.find("openvino_extensions"), std::string::npos) << msg;
    }
}

TEST_F(CreateOpTest, OperationsOfAnotherCoreAreNotVisible) {
    ov::Core other;
    EXPECT_THROW(ov::create_op(other, "CreateOpTestOp", "create_op_test", {m_input}), ov::Exception);
}

TEST_F(CreateOpTest, BuiltinOperationsAreNotServed) {
    EXPECT_THROW(ov::create_op(m_core, "Relu", "opset1", {m_input}), ov::Exception);
}

TEST_F(CreateOpTest, UnknownAttributeThrows) {
    try {
        ov::create_op(m_core, "CreateOpTestOp", "create_op_test", {m_input}, {{"alhpa", 2.0f}});
        FAIL() << "create_op must throw for an unknown attribute";
    } catch (const ov::Exception& e) {
        EXPECT_NE(std::string(e.what()).find("alhpa"), std::string::npos) << e.what();
    }
}

TEST_F(CreateOpTest, WrongAttributeTypeThrows) {
    try {
        ov::create_op(m_core, "CreateOpTestOp", "create_op_test", {m_input}, {{"count", std::string("three")}});
        FAIL() << "create_op must throw for an attribute of a wrong type";
    } catch (const ov::Exception& e) {
        EXPECT_NE(std::string(e.what()).find("count"), std::string::npos) << e.what();
    }
}

TEST_F(CreateOpTest, ValidationErrorIsReported) {
    EXPECT_THROW(ov::create_op(m_core, "CreateOpTestOp", "create_op_test", {m_input}, {{"count", int64_t{-1}}}),
                 ov::Exception);
}
