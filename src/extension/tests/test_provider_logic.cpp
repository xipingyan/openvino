// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// L1.5: GPU provider logic and plugin-side pass logic, no GPU required.

#include <gtest/gtest.h>

#include <type_traits>

#include "openvino/extension/dev/ops/ve1/ext_scale_add.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/op.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/relu.hpp"
#include "openvino/pass/manager.hpp"
#include "openvino/runtime/extension/op_attributes.hpp"
#include "ops/legacy_alias.hpp"
#include "ve1/passes/fuse_scale_add.hpp"
#include "ve1/passes/fuse_scale_add_relu.hpp"
#include "ve1/providers/block_sparse_attention_provider.hpp"
#include "ve1/providers/draft_block_mask_provider.hpp"
#include "ve1/providers/ext_scale_add_provider.hpp"

using namespace ov::intel_gpu::ext;
using ov::op::extension::gpu::BlockSparseAttentionProvider;
using ov::op::extension::gpu::DraftBlockMaskProvider;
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

std::shared_ptr<ov::Model> make_mul_add_model(float alpha_v = 3.0f, float beta_v = -0.5f) {
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 3, 4, 4});
    auto alpha = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {alpha_v});
    auto beta = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {beta_v});
    auto mul = std::make_shared<ov::op::v1::Multiply>(x, alpha);
    auto add = std::make_shared<ov::op::v1::Add>(mul, beta);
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

TEST(ExtScaleAddProviderLogic, ReadAttributes) {
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{2});
    ExtScaleAdd op(x, 1.5f, 0.25f);
    auto attrs = ov::read_attributes(op);
    EXPECT_DOUBLE_EQ(attrs.at("alpha").as<double>(), 1.5);
    EXPECT_DOUBLE_EQ(attrs.at("beta").as<double>(), 0.25);
    EXPECT_FALSE(attrs.at("relu").as<bool>());

    ExtScaleAdd relu_op(x, 1.5f, 0.25f, true);
    EXPECT_TRUE(ov::read_attributes(relu_op).at("relu").as<bool>());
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

TEST(FuseScaleAddPass, FusesMulAdd) {
    auto model = make_mul_add_model();
    ov::pass::Manager manager;
    manager.register_pass<ov::op::extension::pass::FuseScaleAdd>();
    manager.run_passes(model);
    EXPECT_EQ(count_ext_ops(model), 1u);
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

// The type info of a legacy alias points into its own version string: the object must not be copied or moved.
TEST(LegacyAliasOpExtension, IsNeitherCopyableNorMovable) {
    using Alias = ov::op::extension::LegacyAliasOpExtension<ExtScaleAdd>;
    static_assert(!std::is_copy_constructible_v<Alias> && !std::is_move_constructible_v<Alias> &&
                      !std::is_copy_assignable_v<Alias> && !std::is_move_assignable_v<Alias>,
                  "LegacyAliasOpExtension must be neither copyable nor movable");
    const auto alias = ov::op::extension::make_legacy_alias<ExtScaleAdd>("legacy_v0");
    EXPECT_STREQ(alias->get_type_info().version_id, "legacy_v0");
}

// ---------------------------------------------------------------------------------------------------------------
// BlockSparseAttention / DraftBlockMask: the provider enforces the same form table as the operation
// (docs/ops/block_sparse_attention.md, docs/ops/draft_block_mask.md)
// ---------------------------------------------------------------------------------------------------------------

namespace {

NodeView make_bsa_view(size_t n_inputs, bool write_to_cache, ov::element::Type cache_type = ov::element::f16) {
    constexpr int64_t E = 64;
    const int64_t cache_last = cache_type == ov::element::u8 ? E + 4 : E;
    NodeView v;
    v.provider_id = "BlockSparseAttention@ve1";
    v.attrs = {{"causal", false},
               {"write_to_cache", write_to_cache},
               {"key_cache_by_channel", false},
               {"block_size_q", int64_t{128}},
               {"block_size_kv", int64_t{128}}};
    const TensorDesc q{ov::element::f16, {1, 256, 2, E}};
    const TensorDesc cache{cache_type, {1, 256, 2, cache_last}};
    const TensorDesc cur{ov::element::f16, {1, 256, 2, E}};
    const TensorDesc mask{ov::element::u8, {1, 2, 2, 4}};
    if (n_inputs <= 5) {
        v.inputs = {q,
                    TensorDesc{ov::element::f16, {1, 256, 2, E}},
                    TensorDesc{ov::element::f16, {1, 256, 2, E}},
                    mask};
    } else {
        v.inputs = {q, cache, cache, cur, cur, mask};
    }
    // Optional trailing inputs: the scale (rank 0) and, for the write-back form, the write_indices (last input).
    while (v.inputs.size() < n_inputs) {
        const bool is_last = v.inputs.size() + 1 == n_inputs;
        v.inputs.push_back(write_to_cache && is_last ? TensorDesc{ov::element::i64, {1}}
                                                     : TensorDesc{ov::element::f16, {}});
    }
    v.outputs = {TensorDesc{ov::element::f16, {1, 256, 2, E}}};
    v.device.cm_jit_supported = true;
    v.device.supports_immad = true;
    return v;
}

NodeView make_dbm_view(size_t n_inputs, int64_t seqlen, int64_t topk, int64_t num_slots) {
    const TensorDesc q{ov::element::f16, {4, 128, 4}};
    const TensorDesc k{ov::element::f16, {4, 128, 4}};
    const TensorDesc mask{ov::element::u8, {2, 2}};
    const TensorDesc index{ov::element::i64, {1}};
    NodeView v;
    v.provider_id = "DraftBlockMask@ve1";
    v.attrs = {{"num_heads", int64_t{2}},
               {"seqlen", seqlen},
               {"topk", topk},
               {"batch_size", int64_t{1}},
               {"num_slots", num_slots},
               {"key_cache_by_channel", false}};
    switch (n_inputs) {
    case 3:
        v.inputs = {q, k, mask};
        break;
    case 4:
        v.inputs = {q, k, k, mask};
        break;
    case 5:
        v.inputs = {q, k, mask, index, index};
        break;
    case 6:
        v.inputs = {q, k, k, mask, index, index};
        break;
    default:
        v.inputs = {q, k, k, mask, index, index, index};
        break;
    }
    v.outputs = {TensorDesc{ov::element::boolean, {1, 2, 4, 4}}};
    v.device.cm_jit_supported = true;
    v.device.supports_immad = true;
    return v;
}

}  // namespace

TEST(BlockSparseAttentionProviderLogic, FormTableLegalForms) {
    BlockSparseAttentionProvider provider;
    for (const size_t n : {4u, 5u, 6u, 7u}) {
        EXPECT_TRUE(provider.validate(make_bsa_view(n, false))) << n << " inputs without write_to_cache";
    }
    for (const size_t n : {7u, 8u}) {
        EXPECT_TRUE(provider.validate(make_bsa_view(n, true))) << n << " inputs with write_to_cache";
    }
    EXPECT_TRUE(provider.validate(make_bsa_view(7, true, ov::element::u8))) << "int8 cache write-back";
}

TEST(BlockSparseAttentionProviderLogic, FormTableRejectsInconsistentCombinations) {
    BlockSparseAttentionProvider provider;
    EXPECT_FALSE(provider.validate(make_bsa_view(8, false))) << "8 inputs without write_to_cache";
    for (const size_t n : {4u, 5u, 6u}) {
        EXPECT_FALSE(provider.validate(make_bsa_view(n, true))) << n << " inputs with write_to_cache";
    }
    EXPECT_FALSE(provider.validate(make_bsa_view(6, false, ov::element::u8))) << "int8 cache without write_to_cache";
    EXPECT_FALSE(provider.validate(make_bsa_view(7, false, ov::element::u8))) << "int8 cache without write_to_cache";
}

TEST(DraftBlockMaskProviderLogic, FormTableLegalForms) {
    DraftBlockMaskProvider provider;
    EXPECT_TRUE(provider.validate(make_dbm_view(3, 2, 2, 0)));
    EXPECT_TRUE(provider.validate(make_dbm_view(4, 2, 2, 0)));
    EXPECT_TRUE(provider.validate(make_dbm_view(5, -1, -1, 0)));
    EXPECT_TRUE(provider.validate(make_dbm_view(6, -1, -1, 0)));
    EXPECT_TRUE(provider.validate(make_dbm_view(7, -1, -1, 3)));
}

TEST(DraftBlockMaskProviderLogic, FormTableRejectsInconsistentCombinations) {
    DraftBlockMaskProvider provider;
    // Static forms need seqlen > 0 and topk > 0.
    EXPECT_FALSE(provider.validate(make_dbm_view(3, -1, -1, 0)));
    EXPECT_FALSE(provider.validate(make_dbm_view(4, -1, -1, 0)));
    EXPECT_FALSE(provider.validate(make_dbm_view(4, 2, -1, 0)));
    // Runtime forms need seqlen == -1 and topk == -1 (the inputs carry the values).
    EXPECT_FALSE(provider.validate(make_dbm_view(5, 4, -1, 0)));
    EXPECT_FALSE(provider.validate(make_dbm_view(6, -1, 2, 0)));
    EXPECT_FALSE(provider.validate(make_dbm_view(7, 4, 2, 3)));
    // num_slots is positive exactly for the 7-input form.
    EXPECT_FALSE(provider.validate(make_dbm_view(5, -1, -1, 3)));
    EXPECT_FALSE(provider.validate(make_dbm_view(3, 2, 2, 3)));
    EXPECT_FALSE(provider.validate(make_dbm_view(7, -1, -1, 0)));
}
