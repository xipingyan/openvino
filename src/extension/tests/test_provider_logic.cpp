// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// L1.5: GPU provider logic and plugin-side pass logic, no GPU required.

#include <gtest/gtest.h>

#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/extension/ve1/ext_scale_add.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/op.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/relu.hpp"
#include "openvino/pass/manager.hpp"
#include "passes/fuse_scale_add.hpp"
#include "passes/fuse_scale_add_relu.hpp"
#include "providers/attribute_collector.hpp"
#include "providers/ext_scale_add_provider.hpp"

using namespace ov::intel_gpu::ext;
using ov::op::extension::gpu::ExtScaleAddProvider;
using ov::op::extension::ve1::ExtScaleAdd;

namespace {

NodeView make_view(ov::element::Type et, std::vector<int64_t> dims, bool fp16 = true) {
    NodeView v;
    v.provider_id = "ExtScaleAdd@ve1";
    v.attrs = {{"alpha", 2.5}, {"beta", -1.0}};
    v.inputs = {TensorDesc{et, dims}};
    v.outputs = {TensorDesc{et, dims}};
    v.device.supports_fp16 = fp16;
    return v;
}

std::shared_ptr<ov::Model> make_mul_add_model(bool enable_flag, float alpha_v = 3.0f, float beta_v = -0.5f) {
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 3, 4, 4});
    auto alpha = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {alpha_v});
    auto beta = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {beta_v});
    auto mul = std::make_shared<ov::op::v1::Multiply>(x, alpha);
    auto add = std::make_shared<ov::op::v1::Add>(mul, beta);
    if (enable_flag) {
        add->get_rt_info()[ov::op::extension::pass::kEnableScaleAddFusion] = true;
    }
    return std::make_shared<ov::Model>(ov::OutputVector{add}, ov::ParameterVector{x});
}

size_t count_ext_ops(const std::shared_ptr<ov::Model>& model) {
    size_t n = 0;
    for (const auto& op : model->get_ordered_ops()) {
        n += ov::is_type<ExtScaleAdd>(op) ? 1 : 0;
    }
    return n;
}

}  // namespace

TEST(ExtScaleAddProviderLogic, CaptureAttrs) {
    ExtScaleAddProvider provider;
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{2});
    ExtScaleAdd op(x, 1.5f, 0.25f);
    auto attrs = provider.capture_attrs(op);
    EXPECT_DOUBLE_EQ(attrs.at("alpha").as<double>(), 1.5);
    EXPECT_DOUBLE_EQ(attrs.at("beta").as<double>(), 0.25);
    EXPECT_FALSE(attrs.at("relu").as<bool>());

    ExtScaleAdd relu_op(x, 1.5f, 0.25f, true);
    EXPECT_TRUE(provider.capture_attrs(relu_op).at("relu").as<bool>());
}

namespace {

// Operation with attributes of every kind that AttributeVisitor offers
class AttributeKindsOp : public ov::op::Op {
public:
    OPENVINO_OP("AttributeKindsOp", "test");
    AttributeKindsOp() = default;
    bool visit_attributes(ov::AttributeVisitor& visitor) override {
        visitor.on_attribute("flag", m_flag);
        visitor.on_attribute("u32", m_u32);
        visitor.on_attribute("f32", m_f32);
        visitor.on_attribute("text", m_text);
        visitor.on_attribute("type", m_type);
        visitor.on_attribute("shape", m_shape);
        visitor.on_attribute("strides", m_strides);
        visitor.on_attribute("i32s", m_i32s);
        visitor.on_attribute("u64s", m_u64s);
        visitor.on_attribute("f32s", m_f32s);
        visitor.on_attribute("f64s", m_f64s);
        visitor.on_attribute("texts", m_texts);
        return true;
    }
    std::shared_ptr<ov::Node> clone_with_new_inputs(const ov::OutputVector&) const override {
        return std::make_shared<AttributeKindsOp>();
    }

    bool m_flag = true;
    uint32_t m_u32 = 4000000000u;
    float m_f32 = 0.5f;
    std::string m_text = "abc";
    ov::element::Type m_type = ov::element::f16;
    ov::Shape m_shape{2, 3};
    ov::Strides m_strides{1, 2};
    std::vector<int32_t> m_i32s{-1, 7};
    std::vector<uint64_t> m_u64s{5, 6};
    std::vector<float> m_f32s{0.25f, 0.5f};
    std::vector<double> m_f64s{1.5, 2.5};
    std::vector<std::string> m_texts{"x", "yz"};
};

}  // namespace

// Every attribute that an operation can expose through AttributeVisitor is collected with one of a few types.
TEST(AttributeCollector, CollectsEveryAttributeKind) {
    AttributeKindsOp op;
    const auto attrs = ov::op::extension::gpu::collect_attributes(op);
    EXPECT_EQ(attrs.at("flag").as<bool>(), true);
    EXPECT_EQ(attrs.at("u32").as<int64_t>(), 4000000000);
    EXPECT_DOUBLE_EQ(attrs.at("f32").as<double>(), 0.5);
    EXPECT_EQ(attrs.at("text").as<std::string>(), "abc");
    EXPECT_EQ(attrs.at("type").as<std::string>(), "f16");
    EXPECT_EQ(attrs.at("shape").as<std::vector<int64_t>>(), (std::vector<int64_t>{2, 3}));
    EXPECT_EQ(attrs.at("strides").as<std::vector<int64_t>>(), (std::vector<int64_t>{1, 2}));
    EXPECT_EQ(attrs.at("i32s").as<std::vector<int64_t>>(), (std::vector<int64_t>{-1, 7}));
    EXPECT_EQ(attrs.at("u64s").as<std::vector<int64_t>>(), (std::vector<int64_t>{5, 6}));
    EXPECT_EQ(attrs.at("f32s").as<std::vector<double>>(), (std::vector<double>{0.25, 0.5}));
    EXPECT_EQ(attrs.at("f64s").as<std::vector<double>>(), (std::vector<double>{1.5, 2.5}));
    EXPECT_EQ(attrs.at("texts").as<std::vector<std::string>>(), (std::vector<std::string>{"x", "yz"}));
}

TEST(ExtScaleAddProviderLogic, Validate) {
    ExtScaleAddProvider provider;
    EXPECT_TRUE(provider.validate(make_view(ov::element::f32, {1, 3, 8, 8})));
    EXPECT_TRUE(provider.validate(make_view(ov::element::f16, {1, 3, 8, 8})));
    EXPECT_FALSE(provider.validate(make_view(ov::element::f16, {1, 3, 8, 8}, false)));
    EXPECT_FALSE(provider.validate(make_view(ov::element::i32, {1, 3, 8, 8})));
}

TEST(ExtScaleAddProviderLogic, StagesAndDispatch) {
    ExtScaleAddProvider provider;
    const auto view = make_view(ov::element::f32, {1, 3, 8, 8});
    const auto stages = provider.make_stages(view);
    ASSERT_EQ(stages.size(), 1u);
    const auto& s = stages[0];
    EXPECT_EQ(s.name, "main");
    EXPECT_EQ(s.language, KernelLanguage::OCL);
    EXPECT_NE(s.source.find("KERNEL_NAME"), std::string::npos);
    ASSERT_EQ(s.args.size(), 3u);
    EXPECT_EQ(s.args[2].kind, ArgKind::SCALAR);
    bool has_t = false;
    for (const auto& d : s.defines) {
        has_t |= d.first == "T" && d.second == "float";
    }
    EXPECT_TRUE(has_t);

    RuntimeView rv;
    static_cast<NodeView&>(rv) = view;
    DispatchSpec d;
    provider.dispatch(0, rv, d);
    EXPECT_EQ(d.gws[0], 192u);  // 1*3*8*8 = 192 is a multiple of 64
    EXPECT_EQ(d.lws[0], 64u);
    ASSERT_EQ(d.scalars.size(), 1u);
    EXPECT_EQ(d.scalars[0].v.u32, 192u);

    rv.inputs[0].dims = {1, 1, 1, 65};
    provider.dispatch(0, rv, d);
    EXPECT_EQ(d.gws[0], 128u);
    EXPECT_EQ(d.scalars[0].v.u32, 65u);
}

TEST(ExtScaleAddProviderLogic, ReluIsAJitConstant) {
    ExtScaleAddProvider provider;
    const auto define = [&](NodeView view) {
        for (const auto& d : provider.make_stages(view).at(0).defines) {
            if (d.first == "RELU") {
                return d.second;
            }
        }
        return std::string("<missing>");
    };
    auto view = make_view(ov::element::f32, {1, 3, 8, 8});
    EXPECT_EQ(define(view), "0");  // attribute absent (compiled model captured before it existed)
    view.attrs["relu"] = false;
    EXPECT_EQ(define(view), "0");
    view.attrs["relu"] = true;
    EXPECT_EQ(define(view), "1");
}

TEST(ExtScaleAddProviderLogic, ContentHashIsStable) {
    ExtScaleAddProvider a, b;
    EXPECT_EQ(a.content_hash(), b.content_hash());
    // sha256 of the library sources (provider logic) + ':' + sha256 of the kernel source
    ASSERT_EQ(a.content_hash().size(), 64u + 1u + 64u);
    EXPECT_EQ(a.content_hash()[64], ':');
}

TEST(FuseScaleAddPass, FusesOnlyWhenEnabled) {
    auto enabled = make_mul_add_model(true);
    ov::pass::Manager m1;
    m1.register_pass<ov::op::extension::pass::FuseScaleAdd>();
    m1.run_passes(enabled);
    EXPECT_EQ(count_ext_ops(enabled), 1u);

    auto disabled = make_mul_add_model(false);
    ov::pass::Manager m2;
    m2.register_pass<ov::op::extension::pass::FuseScaleAdd>();
    m2.run_passes(disabled);
    EXPECT_EQ(count_ext_ops(disabled), 0u);
}

TEST(FuseScaleAddReluPass, FusesReluIntoScaleAdd) {
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 4});
    auto sa = std::make_shared<ExtScaleAdd>(x, 2.0f, -1.0f);
    auto relu = std::make_shared<ov::op::v0::Relu>(sa);
    relu->set_friendly_name("relu_out");
    auto model = std::make_shared<ov::Model>(ov::OutputVector{relu}, ov::ParameterVector{x});

    ov::pass::Manager manager;
    manager.register_pass<ov::op::extension::pass::FuseScaleAddRelu>();
    manager.run_passes(model);

    EXPECT_EQ(count_ext_ops(model), 1u);
    size_t relus = 0;
    for (const auto& op : model->get_ordered_ops()) {
        relus += ov::is_type<ov::op::v0::Relu>(op) ? 1 : 0;
    }
    EXPECT_EQ(relus, 0u);
    auto fused = ov::as_type_ptr<ExtScaleAdd>(model->get_results().at(0)->input_value(0).get_node_shared_ptr());
    ASSERT_NE(fused, nullptr);
    EXPECT_TRUE(fused->get_relu());
    EXPECT_FLOAT_EQ(fused->get_alpha(), 2.0f);
    EXPECT_FLOAT_EQ(fused->get_beta(), -1.0f);
    // The fused operation keeps the name of the ExtScaleAdd; the Relu name stays in the fused names.
    EXPECT_EQ(fused->get_friendly_name(), sa->get_friendly_name());
}

TEST(FuseScaleAddReluPass, DoesNotFuseSharedScaleAddOrOtherRelus) {
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 4});
    auto sa = std::make_shared<ExtScaleAdd>(x, 2.0f, -1.0f);
    auto relu = std::make_shared<ov::op::v0::Relu>(sa);
    auto plain_relu = std::make_shared<ov::op::v0::Relu>(x);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{relu, sa, plain_relu}, ov::ParameterVector{x});

    ov::pass::Manager manager;
    manager.register_pass<ov::op::extension::pass::FuseScaleAddRelu>();
    manager.run_passes(model);

    size_t relus = 0;
    for (const auto& op : model->get_ordered_ops()) {
        relus += ov::is_type<ov::op::v0::Relu>(op) ? 1 : 0;
    }
    EXPECT_EQ(relus, 2u);
    EXPECT_FALSE(ov::as_type_ptr<ExtScaleAdd>(sa)->get_relu());
}

TEST(FuseScaleAddReluPass, DoesNotFuseTwice) {
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 4});
    auto sa = std::make_shared<ExtScaleAdd>(x, 2.0f, -1.0f, true);
    auto relu = std::make_shared<ov::op::v0::Relu>(sa);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{relu}, ov::ParameterVector{x});

    ov::pass::Manager manager;
    manager.register_pass<ov::op::extension::pass::FuseScaleAddRelu>();
    manager.run_passes(model);

    EXPECT_EQ(count_ext_ops(model), 1u);
    EXPECT_TRUE(ov::is_type<ov::op::v0::Relu>(model->get_results().at(0)->input_value(0).get_node_shared_ptr()));
}
