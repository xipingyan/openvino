// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// L1.5: GPU provider logic and plugin-side pass logic, no GPU required.

#include <gtest/gtest.h>

#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/extension/ve1/ext_scale_add.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/pass/manager.hpp"
#include "passes/fuse_scale_add.hpp"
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

TEST(ExtScaleAddProviderLogic, ContentHashIsStable) {
    ExtScaleAddProvider a, b;
    EXPECT_EQ(a.content_hash(), b.content_hash());
    EXPECT_EQ(a.content_hash().size(), 64u);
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
