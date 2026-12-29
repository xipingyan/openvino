// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// L1.5: GPU provider logic and plugin-side pass logic of the sample extension (mocks/sample), no GPU required.
// mocks/sample/sample_extension.cpp is compiled into this binary as a whole (sample_extension_under_test.cpp), so the
// providers and passes it declares in its anonymous namespace are the very objects the sample MODULE ships.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstring>
#include <string>
#include <type_traits>
#include <vector>

#include "openvino/core/any.hpp"
#include "openvino/core/node.hpp"
#include "openvino/core/type/bfloat16.hpp"
#include "openvino/core/type/float16.hpp"
#include "openvino/extension/dev/ops/ve1/draft_block_mask.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/op.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/relu.hpp"
#include "openvino/pass/manager.hpp"
#include "openvino/runtime/extension/gpu_extension_api.hpp"
#include "openvino/runtime/extension/op_attributes.hpp"
#include "ve1/providers/block_sparse_attention_provider.hpp"
#include "ve1/providers/draft_block_mask_provider.hpp"

namespace {

using namespace ov::intel_gpu::ext;
using ov::op::extension::pass::FuseSampleScaleAdd;
using ov::op::extension::pass::FuseSampleScaleAddRelu;
using ov::op::extension::ve1::SampleScaleAdd;

NodeView make_view(ov::element::Type et, std::vector<int64_t> dims, bool fp16 = true) {
    NodeView v;
    v.provider_id = "SampleScaleAdd@ve1";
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

size_t count_sample_ops(const std::shared_ptr<ov::Model>& model) {
    size_t n = 0;
    for (const auto& op : model->get_ordered_ops()) {
        n += ov::is_type<SampleScaleAdd>(op) ? 1 : 0;
    }
    return n;
}

const char* define_value(const std::vector<StageSpec>& stages, const std::string& name) {
    for (const auto& d : stages.at(0).defines) {
        if (d.first == name) {
            return d.second.c_str();
        }
    }
    return "<missing>";
}

}  // namespace

//
// Operation class (shared with the developer API layout, but not exported and not listed in ops.yaml).
//

TEST(SampleScaleAddOp, IsGpuOnlyAndVisitsItsAttributes) {
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{2});
    SampleScaleAdd op(x, 1.5f, 0.25f);
    EXPECT_FALSE(op.has_evaluate());
    EXPECT_STREQ(op.get_type_info().name, "SampleScaleAdd");
    EXPECT_STREQ(op.get_type_info().version_id, "ve1");
    EXPECT_EQ(op.get_output_partial_shape(0), (ov::PartialShape{2}));

    auto attrs = ov::read_attributes(op);
    EXPECT_DOUBLE_EQ(attrs.at("alpha").as<double>(), 1.5);
    EXPECT_DOUBLE_EQ(attrs.at("beta").as<double>(), 0.25);
    EXPECT_FALSE(attrs.at("relu").as<bool>());

    SampleScaleAdd relu_op(x, 1.5f, 0.25f, true);
    EXPECT_TRUE(ov::read_attributes(relu_op).at("relu").as<bool>());
}

TEST(SampleScaleAddOp, RejectsUnsupportedElementType) {
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{2});
    EXPECT_THROW(SampleScaleAdd(x, 1.0f, 0.0f), ov::Exception);
}

//
// Kernel provider.
//

TEST(SampleScaleAddProviderLogic, Validate) {
    SampleScaleAddProvider provider;
    EXPECT_TRUE(provider.validate(make_view(ov::element::f32, {1, 3, 8, 8})));
    EXPECT_TRUE(provider.validate(make_view(ov::element::f16, {1, 3, 8, 8})));
    EXPECT_FALSE(provider.validate(make_view(ov::element::f16, {1, 3, 8, 8}, false)));
    EXPECT_FALSE(provider.validate(make_view(ov::element::i32, {1, 3, 8, 8})));

    NodeView two_outputs = make_view(ov::element::f32, {1, 3, 8, 8});
    two_outputs.outputs.push_back(two_outputs.outputs.front());
    EXPECT_FALSE(provider.validate(two_outputs));
}

TEST(SampleScaleAddProviderLogic, InferOutputsEqualsInput) {
    SampleScaleAddProvider provider;
    const auto view = make_view(ov::element::f16, {-1, 3, -1, 8});
    const auto outputs = provider.infer_outputs(view);
    ASSERT_EQ(outputs.size(), 1u);
    EXPECT_EQ(outputs[0].type, ov::element::f16);
    EXPECT_EQ(outputs[0].rank(), 4u);
    EXPECT_EQ(outputs[0].static_dim(1), 3);
    EXPECT_EQ(outputs[0].static_dim(3), 8);
    EXPECT_TRUE(outputs[0].is_dynamic(0));
    EXPECT_TRUE(outputs[0].is_dynamic(2));
    EXPECT_FALSE(outputs[0].is_dynamic(1));
    EXPECT_FALSE(outputs[0].is_static());
}

// A dynamic dimension is never read as a value: static_dim() and element_count() throw instead of yielding -1 or 0,
// and is_dynamic() is the query that tells the two cases apart.
TEST(SampleScaleAddProviderLogic, DynamicDimensionIsNeverRead) {
    const TensorDesc desc{ov::element::f32, {1, -1, 4}};
    EXPECT_EQ(desc.rank(), 3u);
    EXPECT_FALSE(desc.is_dynamic(0));
    EXPECT_TRUE(desc.is_dynamic(1));
    EXPECT_THROW(desc.static_dim(1), ov::Exception);
    EXPECT_THROW(desc.static_dim(3), ov::Exception);
    EXPECT_THROW(desc.element_count(), ov::Exception);

    const TensorDesc scalar{ov::element::f32, {}};
    EXPECT_EQ(scalar.rank(), 0u);
    EXPECT_TRUE(scalar.is_static());
    EXPECT_EQ(scalar.element_count(), 1u);

    const TensorDesc static_desc{ov::element::f32, {1, 3, 8, 8}};
    EXPECT_EQ(static_desc.element_count(), 192u);
}

TEST(SampleScaleAddProviderLogic, StagesAndDispatch) {
    SampleScaleAddProvider provider;
    const auto view = make_view(ov::element::f32, {1, 3, 8, 8});
    const auto stages = provider.make_stages(view);
    ASSERT_EQ(stages.size(), 1u);
    const auto& s = stages[0];
    EXPECT_EQ(s.name, "main");
    EXPECT_EQ(s.language, KernelLanguage::OCL);
    EXPECT_NE(s.source.find("KERNEL_NAME"), std::string::npos);
    ASSERT_EQ(s.args.size(), 3u);
    EXPECT_EQ(s.args[0].kind, ArgKind::INPUT);
    EXPECT_EQ(s.args[1].kind, ArgKind::OUTPUT);
    EXPECT_EQ(s.args[2].kind, ArgKind::SCALAR);
    EXPECT_STREQ(define_value(stages, "T"), "float");
    EXPECT_STREQ(define_value(stages, "RELU"), "0");
    // The attributes are JIT constants: alpha comes from the canonical double, beta keeps its sign.
    EXPECT_NE(std::string(define_value(stages, "ALPHA")).find("2.5"), std::string::npos);
    EXPECT_NE(std::string(define_value(stages, "BETA")).find("-1"), std::string::npos);

    RuntimeView rv;
    static_cast<NodeView&>(rv) = view;
    DispatchSpec d;
    provider.dispatch(0, rv, d);
    EXPECT_EQ(d.gws[0], 192u);  // 1*3*8*8 = 192 is a multiple of 64
    EXPECT_EQ(d.lws[0], 64u);
    ASSERT_EQ(d.scalars.size(), 1u);
    EXPECT_EQ(d.scalars[0].v.u32, 192u);

    rv.inputs[0] = TensorDesc{ov::element::f32, {1, 1, 1, 65}};
    provider.dispatch(0, rv, d);
    EXPECT_EQ(d.gws[0], 128u);
    EXPECT_EQ(d.scalars[0].v.u32, 65u);
}

TEST(SampleScaleAddProviderLogic, Fp16UsesTheHalfTypeAndTheExtensionPragma) {
    SampleScaleAddProvider provider;
    const auto stages = provider.make_stages(make_view(ov::element::f16, {1, 4}));
    ASSERT_EQ(stages.size(), 1u);
    EXPECT_STREQ(define_value(stages, "T"), "half");
    EXPECT_EQ(stages[0].source.rfind("#pragma OPENCL EXTENSION cl_khr_fp16 : enable\n", 0), 0u);
}

TEST(SampleScaleAddProviderLogic, ReluIsAJitConstant) {
    SampleScaleAddProvider provider;
    auto view = make_view(ov::element::f32, {1, 3, 8, 8});
    EXPECT_STREQ(define_value(provider.make_stages(view), "RELU"), "0");  // attribute absent
    view.attrs["relu"] = false;
    EXPECT_STREQ(define_value(provider.make_stages(view), "RELU"), "0");
    view.attrs["relu"] = true;
    EXPECT_STREQ(define_value(provider.make_stages(view), "RELU"), "1");
}

TEST(SampleScaleAddProviderLogic, ContentHashIsAStableLiteral) {
    SampleScaleAddProvider a, b;
    EXPECT_EQ(a.content_hash(), b.content_hash());
    EXPECT_EQ(a.content_hash(), std::string("ov-ext-sample-scale-add-v1"));
}

//
// HostValue::as_scalar: the host read path of a half precision scalar (a Constant of f16 / bf16 read on the host).
//

namespace {

template <typename Elem>
HostValue make_host_value(ov::element::Type type, const std::vector<Elem>& values) {
    HostValue v;
    v.type = type;
    v.bytes.resize(values.size() * sizeof(Elem));
    std::memcpy(v.bytes.data(), values.data(), v.bytes.size());
    return v;
}

}  // namespace

TEST(HostValueAsScalar, ReadsFp16AsFloatAndAsBothHalves) {
    const std::vector<ov::float16> values{ov::float16(2.5f), ov::float16(-1.25f), ov::float16(0.0f)};
    const auto v = make_host_value(ov::element::f16, values);

    EXPECT_FLOAT_EQ(v.as_scalar<float>(0), 2.5f);
    EXPECT_FLOAT_EQ(v.as_scalar<float>(1), -1.25f);
    EXPECT_FLOAT_EQ(v.as_scalar<float>(2), 0.0f);
    // The same type is returned bit-exactly.
    EXPECT_EQ(v.as_scalar<ov::float16>(0).to_bits(), values[0].to_bits());
    EXPECT_EQ(v.as_scalar<ov::float16>(1).to_bits(), values[1].to_bits());
    // Widening to bf16 goes through the value, not through the storage bits.
    EXPECT_FLOAT_EQ(static_cast<float>(v.as_scalar<ov::bfloat16>(0)), 2.5f);
    EXPECT_FLOAT_EQ(static_cast<float>(v.as_scalar<ov::bfloat16>(1)), -1.25f);
    // Out of range element of the same buffer.
    EXPECT_THROW(v.as_scalar<float>(3), ov::Exception);
}

TEST(HostValueAsScalar, ReadsBf16AsFloatAndAsBothHalves) {
    const std::vector<ov::bfloat16> values{ov::bfloat16(3.0f), ov::bfloat16(-0.5f), ov::bfloat16(1.0f)};
    const auto v = make_host_value(ov::element::bf16, values);

    EXPECT_FLOAT_EQ(v.as_scalar<float>(0), 3.0f);
    EXPECT_FLOAT_EQ(v.as_scalar<float>(1), -0.5f);
    EXPECT_FLOAT_EQ(v.as_scalar<float>(2), 1.0f);
    EXPECT_EQ(v.as_scalar<ov::bfloat16>(0).to_bits(), values[0].to_bits());
    EXPECT_EQ(v.as_scalar<ov::bfloat16>(1).to_bits(), values[1].to_bits());
    EXPECT_FLOAT_EQ(static_cast<float>(v.as_scalar<ov::float16>(0)), 3.0f);
    EXPECT_FLOAT_EQ(static_cast<float>(v.as_scalar<ov::float16>(1)), -0.5f);
    EXPECT_THROW(v.as_scalar<float>(3), ov::Exception);
}

// The two throw branches of HostValue::as_scalar: the index is out of range of the buffer, and the element type of the
// buffer is not one the host read path supports (f64: the storage of the f16 buffer below is two bytes per element, so
// reading it must never silently succeed either).
TEST(HostValueAsScalar, OutOfRangeAndUnsupportedElementTypeThrow) {
    const std::vector<ov::float16> values{ov::float16(1.0f), ov::float16(2.0f)};
    const auto v = make_host_value(ov::element::f16, values);
    EXPECT_FLOAT_EQ(v.as_scalar<float>(0), 1.0f);
    EXPECT_FLOAT_EQ(v.as_scalar<float>(1), 2.0f);
    // Out of range index of a supported type.
    EXPECT_THROW(v.as_scalar<float>(2), ov::Exception);

    HostValue wrong;
    wrong.type = ov::element::f32;  // the bytes below are f16 pairs, the type says f32
    wrong.bytes = v.bytes;
    EXPECT_THROW(wrong.as_scalar<float>(1), ov::Exception);

    // f64 is not in the supported type list: the unsupported-element-type branch is taken even though the index is valid.
    const std::vector<double> doubles{1.5, 2.5};
    const auto f64 = make_host_value(ov::element::f64, doubles);
    ASSERT_EQ(f64.bytes.size(), 2u * sizeof(double));
    EXPECT_THROW(f64.as_scalar<double>(0), ov::Exception);
    EXPECT_THROW(f64.as_scalar<float>(1), ov::Exception);
}

//
// Plugin-side passes (PRE_GPU_TRANSFORMATIONS, in the order the binder registers them).
//

TEST(FuseSampleScaleAddPass, FusesMulAdd) {
    auto model = make_mul_add_model();
    ov::pass::Manager manager;
    manager.register_pass<FuseSampleScaleAdd>();
    manager.run_passes(model);
    EXPECT_EQ(count_sample_ops(model), 1u);
    auto fused = ov::as_type_ptr<SampleScaleAdd>(model->get_results().at(0)->input_value(0).get_node_shared_ptr());
    ASSERT_NE(fused, nullptr);
    EXPECT_FLOAT_EQ(fused->get_alpha(), 3.0f);
    EXPECT_FLOAT_EQ(fused->get_beta(), -0.5f);
    EXPECT_FALSE(fused->get_relu());
}

TEST(FuseSampleScaleAddPass, DoesNotFuseWhenTheMultiplyIsShared) {
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 4});
    auto alpha = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {2.0f});
    auto beta = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {1.0f});
    auto mul = std::make_shared<ov::op::v1::Multiply>(x, alpha);
    auto add = std::make_shared<ov::op::v1::Add>(mul, beta);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{add, mul}, ov::ParameterVector{x});
    ov::pass::Manager manager;
    manager.register_pass<FuseSampleScaleAdd>();
    manager.run_passes(model);
    EXPECT_EQ(count_sample_ops(model), 0u);
}

TEST(FuseSampleScaleAddPass, DoesNotFuseWhenTheScalarBroadcasts) {
    // beta has one element per row: the Add output ([2, 4]) does not have the shape of x ([1, 4]).
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 4});
    auto alpha = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {2.0f});
    auto beta = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{2, 1}, {1.0f, 2.0f});
    auto mul = std::make_shared<ov::op::v1::Multiply>(x, alpha);
    auto add = std::make_shared<ov::op::v1::Add>(mul, beta);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{add}, ov::ParameterVector{x});
    ov::pass::Manager manager;
    manager.register_pass<FuseSampleScaleAdd>();
    manager.run_passes(model);
    EXPECT_EQ(count_sample_ops(model), 0u);
}

TEST(FuseSampleScaleAddReluPass, FusesReluIntoScaleAdd) {
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 4});
    auto sa = std::make_shared<SampleScaleAdd>(x, 2.0f, -1.0f);
    auto relu = std::make_shared<ov::op::v0::Relu>(sa);
    relu->set_friendly_name("relu_out");
    auto model = std::make_shared<ov::Model>(ov::OutputVector{relu}, ov::ParameterVector{x});

    ov::pass::Manager manager;
    manager.register_pass<FuseSampleScaleAddRelu>();
    manager.run_passes(model);

    EXPECT_EQ(count_sample_ops(model), 1u);
    size_t relus = 0;
    for (const auto& op : model->get_ordered_ops()) {
        relus += ov::is_type<ov::op::v0::Relu>(op) ? 1 : 0;
    }
    EXPECT_EQ(relus, 0u);
    auto fused = ov::as_type_ptr<SampleScaleAdd>(model->get_results().at(0)->input_value(0).get_node_shared_ptr());
    ASSERT_NE(fused, nullptr);
    EXPECT_TRUE(fused->get_relu());
    EXPECT_FLOAT_EQ(fused->get_alpha(), 2.0f);
    EXPECT_FLOAT_EQ(fused->get_beta(), -1.0f);
    // The fused operation keeps the name of the SampleScaleAdd; the Relu name stays in the fused names.
    EXPECT_EQ(fused->get_friendly_name(), sa->get_friendly_name());
}

TEST(FuseSampleScaleAddReluPass, DoesNotFuseSharedScaleAddOrOtherRelus) {
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 4});
    auto sa = std::make_shared<SampleScaleAdd>(x, 2.0f, -1.0f);
    auto relu = std::make_shared<ov::op::v0::Relu>(sa);
    auto plain_relu = std::make_shared<ov::op::v0::Relu>(x);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{relu, sa, plain_relu}, ov::ParameterVector{x});

    ov::pass::Manager manager;
    manager.register_pass<FuseSampleScaleAddRelu>();
    manager.run_passes(model);

    size_t relus = 0;
    for (const auto& op : model->get_ordered_ops()) {
        relus += ov::is_type<ov::op::v0::Relu>(op) ? 1 : 0;
    }
    EXPECT_EQ(relus, 2u);
    EXPECT_FALSE(ov::as_type_ptr<SampleScaleAdd>(sa)->get_relu());
}

TEST(FuseSampleScaleAddReluPass, DoesNotFuseTwice) {
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 4});
    auto sa = std::make_shared<SampleScaleAdd>(x, 2.0f, -1.0f, true);
    auto relu = std::make_shared<ov::op::v0::Relu>(sa);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{relu}, ov::ParameterVector{x});

    ov::pass::Manager manager;
    manager.register_pass<FuseSampleScaleAddRelu>();
    manager.run_passes(model);

    EXPECT_EQ(count_sample_ops(model), 1u);
    EXPECT_TRUE(ov::is_type<ov::op::v0::Relu>(model->get_results().at(0)->input_value(0).get_node_shared_ptr()));
}

// The two passes in the order the binder registers them: the Relu pass also fuses the SampleScaleAdd of the first one.
TEST(SamplePasses, ChainedInRegistrationOrder) {
    auto model = make_mul_add_model();
    auto relu = std::make_shared<ov::op::v0::Relu>(model->get_results().at(0)->input_value(0));
    model = std::make_shared<ov::Model>(ov::OutputVector{relu}, model->get_parameters());
    ov::pass::Manager manager;
    manager.register_pass<FuseSampleScaleAdd>();
    manager.register_pass<FuseSampleScaleAddRelu>();
    manager.run_passes(model);

    EXPECT_EQ(count_sample_ops(model), 1u);
    auto fused = ov::as_type_ptr<SampleScaleAdd>(model->get_results().at(0)->input_value(0).get_node_shared_ptr());
    ASSERT_NE(fused, nullptr);
    EXPECT_TRUE(fused->get_relu());
}

// ---------------------------------------------------------------------------------------------------------------
// BlockSparseAttention / DualSourceBlockSparseAttention / BlockSparseAttentionWithCacheWrite / DraftBlockMask provider
// logic: the provider enforces the same fixed-arity form table as the operation (docs/ops/block_sparse_attention.md,
// docs/ops/draft_block_mask.md). The variant is a property of the op class, never an input-count overload or an
// attribute.
// ---------------------------------------------------------------------------------------------------------------

namespace {

using ov::op::extension::gpu::BlockSparseAttentionProvider;
using ov::op::extension::gpu::BlockSparseAttentionWithCacheWriteProvider;
using ov::op::extension::gpu::DraftBlockMaskProvider;
using ov::op::extension::gpu::DualSourceBlockSparseAttentionProvider;

using ov::intel_gpu::ext::ArgKind;

constexpr int64_t E = 64;

// BlockSparseAttention family node view. `n_inputs` selects the op class by its fixed arity:
//   5: BlockSparseAttention                [query, key, value, block_mask, scale]
//   7: DualSourceBlockSparseAttention      [query, key_cache, value_cache, key_cur, value_cur, block_mask, scale]
//   8: BlockSparseAttentionWithCacheWrite  [..., block_mask, scale, write_indices]
// `cache_type == u8` selects the int8 KV-cache form of key_cache / value_cache (7 and 8 inputs). `mask_dims` overrides
// the default block_mask shape [1, Hq, 2, 2] (5 inputs) / [1, Hq, 2, 4] (7 and 8 inputs).
NodeView make_bsa_view(size_t n_inputs,
                       ov::element::Type cache_type = ov::element::f16,
                       std::vector<int64_t> mask_dims = {}) {
    const TensorDesc tokens{ov::element::f16, {1, 256, 2, E}};
    const int64_t cache_last = cache_type == ov::element::u8 ? E + 4 : E;
    const TensorDesc cache{cache_type, {1, 256, 2, cache_last}};
    const TensorDesc scale{ov::element::f16, {}};
    if (mask_dims.empty()) {
        mask_dims = n_inputs == 5 ? std::vector<int64_t>{1, 2, 2, 2} : std::vector<int64_t>{1, 2, 2, 4};
    }
    const TensorDesc mask{ov::element::u8, mask_dims};
    NodeView v;
    v.attrs = {{"causal", false}, {"block_size_q", int64_t{128}}, {"block_size_kv", int64_t{128}}};
    switch (n_inputs) {
    case 5:
        v.provider_id = "BlockSparseAttention@ve1";
        v.inputs = {tokens, tokens, tokens, mask, scale};
        break;
    case 7:
        v.provider_id = "DualSourceBlockSparseAttention@ve1";
        v.inputs = {tokens, cache, cache, tokens, tokens, mask, scale};
        break;
    case 8:
        v.provider_id = "BlockSparseAttentionWithCacheWrite@ve1";
        // Only the write-back op carries the int8 key cache layout attribute.
        v.attrs["key_cache_by_channel"] = false;
        v.inputs = {tokens, cache, cache, tokens, tokens, mask, scale, TensorDesc{ov::element::i64, {1}}};
        break;
    default:
        OPENVINO_THROW("make_bsa_view: unsupported arity ", n_inputs);
    }
    v.outputs = {TensorDesc{ov::element::f16, {1, 256, 2, E}}};
    v.device.supports_fp16 = true;
    return v;
}

// The shape as it was declared, placeholders included: a dynamic dimension is -1, as TensorDesc takes it (static_dim()
// would throw, which is exactly what it must do in production code).
inline std::vector<int64_t> dims_of(const ov::intel_gpu::ext::TensorDesc& d) {
    std::vector<int64_t> dims;
    for (size_t i = 0; i < d.rank(); i++) {
        dims.push_back(d.is_dynamic(i) ? -1 : d.static_dim(i));
    }
    return dims;
}

// TensorDesc has no public shape: a test that changes one dimension rebuilds the descriptor around a copy of it (a
// static dimension is replaced, a dynamic one becomes `value`). A RuntimeView derives from NodeView, so the same helper
// serves both.
inline void set_dim(ov::intel_gpu::ext::TensorDesc& d, size_t idx, int64_t value) {
    auto dims = dims_of(d);
    dims.at(idx) = value;
    d = ov::intel_gpu::ext::TensorDesc{d.type, std::move(dims)};
}

inline void set_dim(NodeView& view, size_t input, size_t idx, int64_t value) {
    set_dim(view.inputs.at(input), idx, value);
}

// Sets the batch dimension of query / key / value (and of the cur sources) and of the output; block_mask is untouched.
NodeView with_batch(NodeView v, int64_t batch) {
    const size_t mask_idx = v.inputs.size() == 5 ? 3 : 5;
    for (size_t i = 0; i < mask_idx; ++i) {
        set_dim(v.inputs[i], 0, batch);
    }
    set_dim(v.outputs[0], 0, batch);
    return v;
}

// Execution time view with the scalar `scale` available on the host at `scale_idx`.
RuntimeView make_bsa_runtime(const NodeView& view, uint32_t scale_idx, float scale) {
    RuntimeView rv;
    static_cast<NodeView&>(rv) = view;
    auto hv = make_host_value(ov::element::f32, std::vector<float>{scale});
    hv.input_idx = scale_idx;
    rv.host_inputs.push_back(std::move(hv));
    return rv;
}

// Advances the run-time view of a dynamic-Lq node to the extent `lq`: key / value follow it.
RuntimeView with_runtime_lq(RuntimeView rv, int64_t lq) {
    set_dim(rv.inputs[0], 1, lq);
    set_dim(rv.inputs[1], 1, lq);
    set_dim(rv.inputs[2], 1, lq);
    return rv;
}

// Single-source stage indices (SingleSourceStage in the provider). A stage index is a position in the list make_stages()
// returns for the node, so an index selected by execution_order() is also a valid index of that list.
constexpr uint32_t kDecode = 0;
constexpr uint32_t kDecodeFinalization = 1;
constexpr uint32_t kPrefill = 2;

// Scalar counts of the single-source kernels. The scale is the fixed-size prefix of both the prefill argument list
// ({scale, q_len, kv_len, num_q_blocks, num_k_blocks}: 5) and the decode one ({scale, kv_len, num_k_blocks}: 3); the
// finalization kernel carries only num_partitions (1). The three counts are distinct, so the count identifies the kernel
// dispatch() resolved for a stage index.
constexpr size_t kPrefillScalars = 5;
constexpr size_t kDecodeScalars = 3;
constexpr size_t kDecodeFinalizationScalars = 1;

// DraftBlockMask node view of the fixed 6-input form [q_windows, k_ring_windows, k_cur_windows, local_mask, topk,
// valid_slots]. Geometry: Nq = 4 query windows of block_s = 128 tokens, D = 4 split into num_heads = 2, a ring of
// Nk_ring = 4 windows (num_slots slots of Nk_ring / num_slots windows each), Nk_cur = 2 current windows, HW = 2.
// The layout of k_ring_windows follows `layout`: rank-3 f16 for "uncompressed", the raw rank-4 u8 cache otherwise.
// `n_inputs` is the exact arity asked for (inputs are truncated / padded with integer scalars): an inconsistent count
// must reach validate() unchanged, so the helper never normalizes it.
NodeView make_dbm_view(int64_t num_slots = 2,
                       const std::string& layout = "uncompressed",
                       size_t n_inputs = 6) {
    const TensorDesc q{ov::element::f16, {4, 128, 4}};
    const TensorDesc k_ring = layout == "uncompressed" ? TensorDesc{ov::element::f16, {4, 128, 4}}
                                                       : TensorDesc{ov::element::u8, {1, 512, 2, 6}};
    const TensorDesc k_cur{ov::element::f16, {2, 128, 4}};
    const TensorDesc mask{ov::element::u8, {2, 2}};
    const TensorDesc scalar{ov::element::i64, {}};
    NodeView v;
    v.provider_id = "DraftBlockMask@ve1";
    v.attrs = {{"num_heads", int64_t{2}}, {"num_slots", num_slots}, {"k_ring_layout", layout}};
    v.inputs = {q, k_ring, k_cur, mask, scalar, scalar};
    while (v.inputs.size() < n_inputs) {
        v.inputs.push_back(scalar);
    }
    v.inputs.resize(n_inputs);
    v.outputs = {TensorDesc{ov::element::u8, {1, 2, 4, 6}}};
    v.device.supports_fp16 = true;
    return v;
}

// Execution time view with the integer host values `topk` (input 4) and `valid_slots` (input 5).
RuntimeView make_dbm_runtime(const NodeView& view, int64_t valid_slots, int64_t topk = 2) {
    RuntimeView rv;
    static_cast<NodeView&>(rv) = view;
    auto topk_value = make_host_value(ov::element::i64, std::vector<int64_t>{topk});
    topk_value.input_idx = 4;
    auto valid_value = make_host_value(ov::element::i32, std::vector<int32_t>{static_cast<int32_t>(valid_slots)});
    valid_value.input_idx = 5;
    rv.host_inputs.push_back(std::move(topk_value));
    rv.host_inputs.push_back(std::move(valid_value));
    return rv;
}

}  // namespace

TEST(BlockSparseAttentionProviderLogic, AcceptsExactlyItsFiveInputs) {
    BlockSparseAttentionProvider provider;
    // R3: the registry keys a provider by operation type alone, so the provider no longer names itself: the id it
    // reports in an error is the one the plugin puts into the view.
    const auto view = make_bsa_view(5);
    EXPECT_EQ(view.provider_id, std::string("BlockSparseAttention@ve1"));
    EXPECT_TRUE(provider.validate(view));
    // The other op classes' arities are not forms of this op.
    EXPECT_FALSE(provider.validate(make_bsa_view(7)));
    EXPECT_FALSE(provider.validate(make_bsa_view(8)));
}

TEST(DualSourceBlockSparseAttentionProviderLogic, AcceptsExactlySevenInputs) {
    DualSourceBlockSparseAttentionProvider provider;
    EXPECT_TRUE(provider.validate(make_bsa_view(7)));
    EXPECT_FALSE(provider.validate(make_bsa_view(5)));
    EXPECT_FALSE(provider.validate(make_bsa_view(8)));
}

// The dual-source op is read only and has no compressed cache: an int8 key_cache is not a form of it.
TEST(DualSourceBlockSparseAttentionProviderLogic, RejectsAnInt8KeyCache) {
    DualSourceBlockSparseAttentionProvider provider;
    EXPECT_FALSE(provider.validate(make_bsa_view(7, ov::element::u8)));
}

TEST(BlockSparseAttentionWithCacheWriteProviderLogic, AcceptsExactlyEightInputs) {
    BlockSparseAttentionWithCacheWriteProvider provider;
    EXPECT_TRUE(provider.validate(make_bsa_view(8)));
    EXPECT_TRUE(provider.validate(make_bsa_view(8, ov::element::u8))) << "int8 cache write-back";
    // The read-only arities are not forms of the write-back op.
    EXPECT_FALSE(provider.validate(make_bsa_view(5)));
    EXPECT_FALSE(provider.validate(make_bsa_view(7)));
}

// cache_write_stage() bakes Hkv (dim 2) and E (dim 3) of key_cache / value_cache into JIT defines: a node whose cache
// leaves either dynamic is unsupported, not a throw in make_stages() (the same rule the stage itself asserts).
TEST(BlockSparseAttentionWithCacheWriteProviderLogic, RejectsADynamicCacheShape) {
    BlockSparseAttentionWithCacheWriteProvider write;
    for (const bool compressed : {false, true}) {
        const auto cache_type = compressed ? ov::element::u8 : ov::element::f16;
        for (const size_t input : {1u, 2u}) {  // key_cache, value_cache
            for (const size_t dim : {2u, 3u}) {  // Hkv, E
                auto v = make_bsa_view(8, cache_type);
                set_dim(v, input, dim, -1);
                EXPECT_FALSE(write.validate(v)) << "input " << input << " dim " << dim << (compressed ? " u8" : " f16");
            }
        }
    }
    // The read-only forms never stage a cache write, so the same dynamic cache stays a form of them.
    DualSourceBlockSparseAttentionProvider dual;
    for (const size_t input : {1u, 2u}) {  // key_cache, value_cache
        for (const size_t dim : {2u, 3u}) {  // Hkv, E
            NodeView v = make_bsa_view(7);
            set_dim(v, input, dim, -1);
            EXPECT_TRUE(dual.validate(v)) << "dual source, input " << input << " dim " << dim;
        }
    }
}

// block_mask batch: Bm in {1, B} (1 broadcasts one mask across the batch, which is what DraftBlockMask produces). The
// heads dimension is always Hq: a head-broadcast mask is a device limit.
TEST(BlockSparseAttentionProviderLogic, BlockMaskBatchIsOneOrB) {
    BlockSparseAttentionProvider single;
    DualSourceBlockSparseAttentionProvider dual;
    BlockSparseAttentionWithCacheWriteProvider write;
    const std::vector<std::pair<const IGpuKernelProvider*, size_t>> providers{{&single, 5}, {&dual, 7}, {&write, 8}};
    for (const auto& [provider, n] : providers) {
        const std::string id = make_bsa_view(n).provider_id;
        // B = 1 and Bm = 1.
        EXPECT_TRUE(provider->validate(make_bsa_view(n))) << id;
        // B = 2 with Bm = 1 (broadcast) and Bm = B.
        EXPECT_TRUE(provider->validate(with_batch(make_bsa_view(n, ov::element::f16, {1, 2, 2, 4}), 2))) << id;
        EXPECT_TRUE(provider->validate(with_batch(make_bsa_view(n, ov::element::f16, {2, 2, 2, 4}), 2))) << id;
        // B = 2 with Bm = 3 is neither 1 nor B.
        EXPECT_FALSE(provider->validate(with_batch(make_bsa_view(n, ov::element::f16, {3, 2, 2, 4}), 2))) << id;
        // Head-broadcast mask: Hm = 1 while Hq = 2.
        EXPECT_FALSE(provider->validate(make_bsa_view(n, ov::element::f16, {1, 1, 2, 4}))) << id;
        EXPECT_FALSE(provider->validate(with_batch(make_bsa_view(n, ov::element::f16, {1, 1, 2, 4}), 2))) << id;
    }
}

// Single source with a static Lq: only the kernels the node runs are staged (a prefill node carries no decode kernel,
// a decode node carries no prefill kernel). RT-10.2.
TEST(BlockSparseAttentionProviderLogic, StageLayoutPerVariant) {
    // static Lq == 1: the split-KV decode path.
    auto decode_view = make_bsa_view(5);
    set_dim(decode_view.inputs[0], 1, 1);
    const auto decode = BlockSparseAttentionProvider().make_stages(decode_view);
    ASSERT_EQ(decode.size(), 2u);
    EXPECT_EQ(decode[0].name, "decode");
    EXPECT_EQ(decode[1].name, "decode_finalization");

    // static Lq > 1 (the helper's 256-token prompt): the prefill path.
    const auto prefill = BlockSparseAttentionProvider().make_stages(make_bsa_view(5));
    ASSERT_EQ(prefill.size(), 1u);
    EXPECT_EQ(prefill[0].name, "prefill");

    const auto dual = DualSourceBlockSparseAttentionProvider().make_stages(make_bsa_view(7));
    ASSERT_EQ(dual.size(), 1u);
    EXPECT_EQ(dual[0].name, "prefill_multisource");

    const auto write = BlockSparseAttentionWithCacheWriteProvider().make_stages(make_bsa_view(8));
    ASSERT_EQ(write.size(), 3u);
    EXPECT_EQ(write[0].name, "prefill_multisource");
    EXPECT_EQ(write[1].name, "cache_write_k");
    EXPECT_EQ(write[2].name, "cache_write_v");
}

// Single source, dynamic Lq: one implementation has to carry all three stages, because the plugin builds the stage list
// once per node and only execution_order() sees the run-time extent. The list does not depend on Lk, so a node cannot
// compile a decode stage it may never select. The order is that of SingleSourceStage (decode, decode_finalization,
// prefill), so a position means the same kernel in every form.
TEST(BlockSparseAttentionProviderLogic, DynamicLqKeepsEveryReachableStage) {
    for (const int64_t lk : {-1, 256}) {
        auto dynamic = make_bsa_view(5);
        set_dim(dynamic.inputs[0], 1, -1);
        set_dim(dynamic.inputs[1], 1, lk);
        const auto stages = BlockSparseAttentionProvider().make_stages(dynamic);
        ASSERT_EQ(stages.size(), 3u) << "dynamic Lq with Lk = " << lk;
        EXPECT_EQ(stages[kDecode].name, "decode");
        EXPECT_EQ(stages[kDecodeFinalization].name, "decode_finalization");
        EXPECT_EQ(stages[kPrefill].name, "prefill");
    }
    // The dual-source / write-back variants keep one stage list for every shape.
    EXPECT_EQ(DualSourceBlockSparseAttentionProvider().make_stages(make_bsa_view(7)).size(), 1u);
    EXPECT_EQ(BlockSparseAttentionWithCacheWriteProvider().make_stages(make_bsa_view(8)).size(), 3u);
}

// The decode scratch (exp_sums / max_logits / tmp_out, the ArgKind::INTERNAL bindings of the decode stages) exists
// exactly when the decode stages exist, so an index 0, 1, 2 of internal_buffers() always has its buffer.
TEST(BlockSparseAttentionProviderLogic, InternalBuffersFollowTheStageList) {
    BlockSparseAttentionProvider provider;
    const auto expect_decode_buffers = [](const std::vector<BufferSpec>& buffers) {
        ASSERT_EQ(buffers.size(), 3u);
        for (const auto& b : buffers) {
            EXPECT_GT(b.elements, 0u);
        }
    };

    // static Lq > 1: no decode stage, no scratch.
    EXPECT_TRUE(provider.internal_buffers(make_bsa_runtime(make_bsa_view(5), 4, 1.0f)).empty());
    // static Lq == 1: the decode stages exist, so their scratch does.
    auto decode_view = make_bsa_view(5);
    set_dim(decode_view.inputs[0], 1, 1);
    expect_decode_buffers(provider.internal_buffers(make_bsa_runtime(decode_view, 4, 1.0f)));
    // Dynamic Lq: the scratch follows the run-time extent, i.e. the stages execution_order() selects.
    {
        auto dynamic = make_bsa_view(5);
        set_dim(dynamic.inputs[0], 1, -1);
        const auto dynamic_prefill = make_bsa_runtime(dynamic, 4, 1.0f);
        EXPECT_TRUE(provider.internal_buffers(dynamic_prefill).empty()) << "run-time Lq > 1 runs the prefill stage";
        expect_decode_buffers(provider.internal_buffers(with_runtime_lq(dynamic_prefill, 1)));
    }
    // A single run-time token may also arrive with an Lk the node did not declare.
    {
        auto dynamic = make_bsa_view(5);
        set_dim(dynamic.inputs[0], 1, -1);
        set_dim(dynamic.inputs[1], 1, -1);
        auto rv = with_runtime_lq(make_bsa_runtime(dynamic, 4, 1.0f), 1);
        set_dim(rv.inputs[1], 1, 300);  // two split-KV partitions
        const auto buffers = provider.internal_buffers(rv);
        ASSERT_EQ(buffers.size(), 3u);
        EXPECT_EQ(buffers[0].elements, 2u * 2u);  // B * Hq * num_partitions
        EXPECT_EQ(buffers[1].elements, 2u * 2u);
        EXPECT_EQ(buffers[2].elements, 2u * 2u * static_cast<size_t>(E));  // * head_size
    }
}

// `scale` is a mandatory input of every variant: it is the only host read, at index 4 (single) / 6 (dual, write).
// The output shape is the query shape with the value's head size: a dynamic Lq reaches infer_outputs() (validate()
// accepts it and the plugin asks for the output shape before make_stages()), so every extent is propagated as it came
// in instead of being read with static_dim(), which throws on a dynamic dimension.
TEST(BlockSparseAttentionProviderLogic, InferOutputsPropagatesDynamicLq) {
    // Single source: [B, Lq, Hq, E] -> [B, Lq, Hq, E] with a dynamic Lq.
    {
        auto v = make_bsa_view(5);
        set_dim(v.inputs[0], 1, -1);
        const auto outputs = BlockSparseAttentionProvider().infer_outputs(v);
        ASSERT_EQ(outputs.size(), 1u);
        EXPECT_EQ(outputs[0].type, ov::element::f16);
        EXPECT_EQ(dims_of(outputs[0]), (std::vector<int64_t>{1, -1, 2, E}));
    }
    // Dual source and write-back: the same propagation, and only the head size follows the value.
    {
        auto dual_view = make_bsa_view(7);
        set_dim(dual_view.inputs[0], 1, -1);
        const auto dual = DualSourceBlockSparseAttentionProvider().infer_outputs(dual_view);
        ASSERT_EQ(dual.size(), 1u);
        EXPECT_EQ(dims_of(dual[0]), (std::vector<int64_t>{1, -1, 2, E}));

        auto write_view = make_bsa_view(8);
        set_dim(write_view.inputs[0], 1, -1);
        const auto write = BlockSparseAttentionWithCacheWriteProvider().infer_outputs(write_view);
        ASSERT_EQ(write.size(), 1u);
        EXPECT_EQ(dims_of(write[0]), (std::vector<int64_t>{1, -1, 2, E}));
    }
    // A dynamic head size stays dynamic (the int8 value cache subtracts the packed metadata only when it is static).
    {
        auto v = make_bsa_view(5);
        set_dim(v.inputs[2], 3, -1);
        const auto outputs = BlockSparseAttentionProvider().infer_outputs(v);
        ASSERT_EQ(outputs.size(), 1u);
        EXPECT_EQ(dims_of(outputs[0]), (std::vector<int64_t>{1, 256, 2, -1}));

        auto compressed = make_bsa_view(8, ov::element::u8);
        set_dim(compressed.inputs[2], 3, -1);
        set_dim(compressed.inputs[0], 1, -1);
        const auto packed = BlockSparseAttentionWithCacheWriteProvider().infer_outputs(compressed);
        ASSERT_EQ(packed.size(), 1u);
        EXPECT_EQ(dims_of(packed[0]), (std::vector<int64_t>{1, -1, 2, -1}));
    }
    // static Lq and static head size: the shape the helper declares, unchanged.
    {
        const auto outputs = BlockSparseAttentionProvider().infer_outputs(make_bsa_view(5));
        ASSERT_EQ(outputs.size(), 1u);
        EXPECT_EQ(dims_of(outputs[0]), (std::vector<int64_t>{1, 256, 2, E}));
    }
}

TEST(BlockSparseAttentionProviderLogic, HostReadsTheScaleInput) {
    EXPECT_EQ(BlockSparseAttentionProvider().host_read_inputs(make_bsa_view(5)), (std::vector<uint32_t>{4}));
    EXPECT_EQ(DualSourceBlockSparseAttentionProvider().host_read_inputs(make_bsa_view(7)), (std::vector<uint32_t>{6}));
    EXPECT_EQ(BlockSparseAttentionWithCacheWriteProvider().host_read_inputs(make_bsa_view(8)),
              (std::vector<uint32_t>{6}));
}

TEST(BlockSparseAttentionProviderLogic, OnlyTheWriteBackVariantDeclaresInoutInputs) {
    EXPECT_TRUE(BlockSparseAttentionProvider().inout_inputs(make_bsa_view(5)).empty());
    EXPECT_TRUE(DualSourceBlockSparseAttentionProvider().inout_inputs(make_bsa_view(7)).empty());
    EXPECT_EQ(BlockSparseAttentionWithCacheWriteProvider().inout_inputs(make_bsa_view(8)),
              (std::vector<uint32_t>{1, 2}));
}

TEST(BlockSparseAttentionProviderLogic, DispatchReadsScaleFromItsFixedInput) {
    {
        BlockSparseAttentionProvider provider;
        const auto rv = make_bsa_runtime(make_bsa_view(5), 4, 0.25f);
        DispatchSpec d;
        provider.dispatch(0, rv, d);  // prefill
        ASSERT_FALSE(d.scalars.empty());
        EXPECT_EQ(d.scalars[0].type, Scalar::Type::f32);
        EXPECT_FLOAT_EQ(d.scalars[0].v.f32, 0.25f);
    }
    {
        DualSourceBlockSparseAttentionProvider provider;
        const auto rv = make_bsa_runtime(make_bsa_view(7), 6, 0.5f);
        DispatchSpec d;
        provider.dispatch(0, rv, d);  // prefill_multisource
        ASSERT_FALSE(d.scalars.empty());
        EXPECT_EQ(d.scalars[0].type, Scalar::Type::f32);
        EXPECT_FLOAT_EQ(d.scalars[0].v.f32, 0.5f);
        // Without the host value the scale cannot be read.
        RuntimeView missing;
        static_cast<NodeView&>(missing) = make_bsa_view(7);
        EXPECT_THROW(provider.dispatch(0, missing, d), ov::Exception);
    }
}

TEST(BlockSparseAttentionProviderLogic, ExecutionOrderPerVariant) {
    // Single source, static Lq: the order addresses the stage list make_stages() returned (1 stage for the prompt,
    // 2 for the single token), so every index is in bounds of that list.
    BlockSparseAttentionProvider single;
    const auto prefill_view = make_bsa_runtime(make_bsa_view(5), 4, 1.0f);
    const auto prefill_stages = single.make_stages(make_bsa_view(5));
    ASSERT_EQ(prefill_stages.size(), 1u);
    EXPECT_EQ(prefill_stages[0].name, "prefill");
    EXPECT_EQ(single.execution_order(prefill_view, 1), (std::vector<uint32_t>{kDecode})) << "index 0 selects prefill";
    auto decode_node = make_bsa_view(5);
    set_dim(decode_node.inputs[0], 1, 1);
    const auto decode_stages = single.make_stages(decode_node);
    ASSERT_EQ(decode_stages.size(), 2u);
    EXPECT_EQ(decode_stages[0].name, "decode");
    EXPECT_EQ(decode_stages[1].name, "decode_finalization");
    const auto decode_view = make_bsa_runtime(decode_node, 4, 1.0f);
    EXPECT_EQ(single.execution_order(decode_view, 2), (std::vector<uint32_t>{kDecode, kDecodeFinalization}));

    // Single source, dynamic Lq: all three stages exist (decode, decode_finalization, prefill) and the run-time extent
    // chooses between the decode pair and the prefill stage.
    auto dynamic_node = make_bsa_view(5);
    set_dim(dynamic_node.inputs[0], 1, -1);
    set_dim(dynamic_node.inputs[1], 1, -1);
    ASSERT_EQ(single.make_stages(dynamic_node).size(), 3u);
    const auto dynamic_prefill = make_bsa_runtime(dynamic_node, 4, 1.0f);
    EXPECT_EQ(single.execution_order(dynamic_prefill, 3), (std::vector<uint32_t>{kPrefill}));
    EXPECT_EQ(single.execution_order(with_runtime_lq(dynamic_prefill, 1), 3),
              (std::vector<uint32_t>{kDecode, kDecodeFinalization}));
    // Dynamic Lq only (Lk static): the same three stages, whatever Lk is.
    auto dynamic_lq_only = make_bsa_view(5);
    set_dim(dynamic_lq_only.inputs[0], 1, -1);
    ASSERT_EQ(single.make_stages(dynamic_lq_only).size(), 3u);
    EXPECT_EQ(single.execution_order(make_bsa_runtime(dynamic_lq_only, 4, 1.0f), 3),
              (std::vector<uint32_t>{kPrefill}));
    EXPECT_EQ(single.execution_order(with_runtime_lq(make_bsa_runtime(dynamic_lq_only, 4, 1.0f), 1), 3),
              (std::vector<uint32_t>{kDecode, kDecodeFinalization}));

    // Dual source: the single attention stage; write-back: attention, then the in-place cache writes.
    DualSourceBlockSparseAttentionProvider dual;
    EXPECT_EQ(dual.execution_order(make_bsa_runtime(make_bsa_view(7), 6, 1.0f), 1), (std::vector<uint32_t>{0}));
    BlockSparseAttentionWithCacheWriteProvider write;
    EXPECT_EQ(write.execution_order(make_bsa_runtime(make_bsa_view(8), 6, 1.0f), 3), (std::vector<uint32_t>{0, 1, 2}));

    // The dual-source / write-back order never depends on the query extent.
    auto dual_decode = make_bsa_view(7);
    set_dim(dual_decode.inputs[0], 1, 1);
    EXPECT_EQ(dual.execution_order(make_bsa_runtime(dual_decode, 6, 1.0f), 1), (std::vector<uint32_t>{0}));
    auto write_decode = make_bsa_view(8);
    set_dim(write_decode.inputs[0], 1, 1);
    EXPECT_EQ(write.execution_order(make_bsa_runtime(write_decode, 6, 1.0f), 3), (std::vector<uint32_t>{0, 1, 2}));
}

// The stage index handed to dispatch() is a position of the list make_stages() returned for the node, so it is never
// out of bounds of that list and names the same kernel in every form that has the position. dispatch() is checked for
// every case (static Lq > 1, static Lq == 1, dynamic Lq with run-time Lq > 1, dynamic Lq with run-time Lq == 1):
//  - static Lq > 1   [prefill]                        index 0 -> prefill
//  - static Lq == 1  [decode, decode_finalization]    index 0 -> decode, 1 -> decode_finalization
//  - dynamic Lq      [decode, decode_finalization, prefill]
//                    run-time Lq > 1  order {2}: 2 -> prefill
//                    run-time Lq == 1 order {0, 1}: 0 -> decode, 1 -> decode_finalization
// The kernel is identified by its scalar count (5 prefill, 3 decode, 1 finalization) and by its work size: the prefill
// grid is [1, ceil(Lq / 256), B*Hq * 256] with lws [1, 1, 256], both decode stages are [16, B*Hq, partitions] /
// [16, B*Hq, 1] with lws [16, 1, 1].
TEST(BlockSparseAttentionProviderLogic, DispatchFollowsTheStageLayout) {
    BlockSparseAttentionProvider provider;
    const auto expect_dispatch = [](const IGpuKernelProvider& p,
                                    uint32_t stage_idx,
                                    const RuntimeView& rv,
                                    size_t scalars,
                                    const std::array<size_t, 3>& gws,
                                    const char* what) {
        DispatchSpec d;
        ASSERT_NO_THROW(p.dispatch(stage_idx, rv, d)) << what << ": stage " << stage_idx;
        ASSERT_EQ(d.scalars.size(), scalars) << what << ": stage " << stage_idx;
        EXPECT_EQ(d.gws, gws) << what << ": stage " << stage_idx;
        const std::array<size_t, 3> lws =
            scalars == kPrefillScalars ? std::array<size_t, 3>{1, 1, 256} : std::array<size_t, 3>{16, 1, 1};
        EXPECT_EQ(d.lws, lws) << what << ": stage " << stage_idx;
        // gws is a multiple of lws (the plugin requirement).
        for (size_t i = 0; i < 3; ++i) {
            EXPECT_EQ(d.gws[i] % d.lws[i], 0u) << what << ": stage " << stage_idx << " dimension " << i;
        }
    };

    // Geometry of make_bsa_view(5): B = 1, Hq = 2, Lk = 256 -> one split-KV partition.
    const std::array<size_t, 3> bh{16, 2, 1};

    // Static Lq > 1 (the 256-token prompt): one stage, index 0 is prefill. One work group of 256 queries per (batch,
    // head).
    {
        const auto rv = make_bsa_runtime(make_bsa_view(5), 4, 1.0f);
        ASSERT_EQ(provider.make_stages(rv).size(), 1u);
        expect_dispatch(provider, 0, rv, kPrefillScalars, {1, 1, 2 * 256}, "static Lq > 1");
    }

    // Static Lq == 1: two stages, index 0 decode then index 1 decode_finalization.
    {
        auto view = make_bsa_view(5);
        set_dim(view.inputs[0], 1, 1);
        const auto rv = make_bsa_runtime(view, 4, 1.0f);
        ASSERT_EQ(provider.make_stages(rv).size(), 2u);
        expect_dispatch(provider, 0, rv, kDecodeScalars, bh, "static Lq == 1");
        expect_dispatch(provider, 1, rv, kDecodeFinalizationScalars, bh, "static Lq == 1");
    }

    // Dynamic Lq, run-time Lq > 1: three stages, the order selects index 2 (prefill) and runs it on the run-time extent.
    {
        auto view = make_bsa_view(5);
        set_dim(view.inputs[0], 1, -1);
        set_dim(view.inputs[1], 1, -1);
        const auto rv = make_bsa_runtime(view, 4, 1.0f);
        ASSERT_EQ(provider.make_stages(rv).size(), 3u);
        ASSERT_EQ(provider.execution_order(rv, 3), (std::vector<uint32_t>{kPrefill}));
        // No run-time geometry: the extent is unknown, so this only pins the kernel and the scalar count.
        DispatchSpec d;
        ASSERT_NO_THROW(provider.dispatch(kPrefill, rv, d));
        EXPECT_EQ(d.scalars.size(), kPrefillScalars);
        EXPECT_EQ(d.lws, (std::array<size_t, 3>{1, 1, 256}));

        // A concrete run-time prefill: 128 tokens -> one work group.
        const auto prefill_128 = with_runtime_lq(rv, 128);
        const std::array<size_t, 3> one_wg{1, 1, 2 * 256};
        expect_dispatch(provider, kPrefill, prefill_128, kPrefillScalars, one_wg, "dynamic Lq, run-time Lq > 1");
        // Index 0 at run time Lq > 1 is the prefill kernel as well: the same position of the size-1 static list.
        expect_dispatch(provider, kDecode, prefill_128, kPrefillScalars, one_wg, "dynamic Lq, run-time Lq > 1");
        // 600 tokens -> three work groups.
        expect_dispatch(provider, kPrefill, with_runtime_lq(rv, 600), kPrefillScalars, {1, 3, 2 * 256},
                        "dynamic Lq, run-time Lq > 1");
    }

    // Dynamic Lq, run-time Lq == 1: the order selects {decode, decode_finalization}; both are dispatched, and their work
    // size follows the run-time Lk through the number of split-KV partitions.
    {
        auto view = make_bsa_view(5);
        set_dim(view.inputs[0], 1, -1);
        set_dim(view.inputs[1], 1, -1);
        auto rv = with_runtime_lq(make_bsa_runtime(view, 4, 1.0f), 1);
        ASSERT_EQ(provider.execution_order(rv, 3), (std::vector<uint32_t>{kDecode, kDecodeFinalization}));
        // Lk == 0 still runs one partition (the finalization kernel writes the zero output).
        auto rv_empty = rv;
        set_dim(rv_empty.inputs[1], 1, 0);
        expect_dispatch(provider, kDecode, rv_empty, kDecodeScalars, bh, "dynamic Lq, run-time Lq == 1");
        expect_dispatch(provider, kDecodeFinalization, rv, kDecodeFinalizationScalars, bh,
                        "dynamic Lq, run-time Lq == 1");
        // 300 KV tokens -> two partitions.
        auto rv_300 = rv;
        set_dim(rv_300.inputs[1], 1, 300);
        expect_dispatch(provider, kDecode, rv_300, kDecodeScalars, {16, 2, 2}, "dynamic Lq, run-time Lq == 1");
        expect_dispatch(provider, kDecodeFinalization, rv_300, kDecodeFinalizationScalars, {16, 2, 1},
                        "dynamic Lq, run-time Lq == 1");
        // The finalization kernel's only scalar is the partition count of the run-time Lk.
        DispatchSpec d;
        provider.dispatch(kDecodeFinalization, rv_300, d);
        ASSERT_EQ(d.scalars.size(), 1u);
        EXPECT_EQ(d.scalars[0].type, Scalar::Type::i32);
        EXPECT_EQ(d.scalars[0].v.i32, 2);
        // A 256-token run-time Lk of the same node is one partition.
        auto rv_256 = rv;
        set_dim(rv_256.inputs[1], 1, 256);
        provider.dispatch(kDecodeFinalization, rv_256, d);
        ASSERT_EQ(d.scalars.size(), 1u);
        EXPECT_EQ(d.scalars[0].v.i32, 1);
    }

    // Out-of-range indices of the single-source form are rejected rather than run silently. Only index 3 is outside the
    // enum: dispatchers validate the index against dispatch(), not against the per-node list.
    {
        const auto rv = make_bsa_runtime(make_bsa_view(5), 4, 1.0f);
        DispatchSpec d;
        EXPECT_THROW(provider.dispatch(3, rv, d), ov::Exception);
    }
}

TEST(BlockSparseAttentionWithCacheWriteProviderLogic, DeclaresTheCacheWritesInout) {
    BlockSparseAttentionWithCacheWriteProvider provider;
    const auto stages = provider.make_stages(make_bsa_view(8));
    ASSERT_EQ(stages.size(), 3u);
    for (const auto* name : {"cache_write_k", "cache_write_v"}) {
        const auto it = std::find_if(stages.begin(), stages.end(), [name](const ov::intel_gpu::ext::StageSpec& s) {
            return s.name == name;
        });
        ASSERT_NE(it, stages.end()) << name;
        // key_cache / value_cache are the 2nd / 3rd inputs.
        const uint32_t cache_idx = std::string(name) == "cache_write_k" ? 1u : 2u;
        bool found = false;
        for (const auto& arg : it->args) {
            if (arg.index == cache_idx && arg.kind != ArgKind::SCALAR) {
                EXPECT_EQ(arg.kind, ArgKind::INOUT) << name;
                found = true;
            } else {
                EXPECT_NE(arg.kind, ArgKind::INOUT) << name << " argument " << arg.index;
            }
        }
        EXPECT_TRUE(found) << name << " does not reference the cache";
    }
}

// The cache write of a batched node folds the batch into the last dimension, so one launch covers every
// batch: updates is [B, n_new*tokens_per_group, Hkv, E], and write_indices ([n_new]) is shared by all batches.
TEST(BlockSparseAttentionWithCacheWriteProviderLogic, CacheWriteDispatchCoversEveryBatch) {
    BlockSparseAttentionWithCacheWriteProvider provider;
    auto view = make_bsa_view(8);
    for (const size_t i : {0u, 1u, 2u, 3u, 4u}) {
        set_dim(view.inputs[i], 0, 2);
    }
    const auto rv = make_bsa_runtime(view, 6, 1.0f);
    const size_t n_new = static_cast<size_t>(view.inputs[7].static_dim(0));
    for (const uint32_t stage : {1u, 2u}) {
        DispatchSpec d;
        provider.dispatch(stage, rv, d);
        EXPECT_EQ(d.gws[2], 2 * n_new) << "stage " << stage;
    }
}

// Prefill has an XMX variant on Xe-HPC / Xe2+ with a head size its 2D block loads can read, else the plain one.
TEST(BlockSparseAttentionProviderLogic, PrefillUsesXmxOnlyWhereTheDeviceAndHeadSizeAllowIt) {
    if (std::getenv("OV_EXT_GPU_KERNEL_IMPL")) {
        GTEST_SKIP() << "the variant is forced by OV_EXT_GPU_KERNEL_IMPL";
    }
    const auto use_xmx = [](const NodeView& view) {
        const auto stages = BlockSparseAttentionProvider().make_stages(view);
        for (const auto& define : stages.at(0).defines) {
            if (define.first == "USE_XMX") {
                return define.second;
            }
        }
        return std::string();
    };
    auto view = make_bsa_view(5);
    EXPECT_EQ(use_xmx(view), "0");
    view.device.supports_immad = true;
    view.device.arch = ov::intel_gpu::ext::GpuArch::XE_HPG;
    EXPECT_EQ(use_xmx(view), "0");
    view.device.arch = ov::intel_gpu::ext::GpuArch::XE3;
    EXPECT_EQ(use_xmx(view), "1");
    for (const size_t i : {0u, 1u, 2u}) {
        set_dim(view.inputs[i], 3, 48);
    }
    EXPECT_EQ(use_xmx(view), "0");
}

TEST(BlockSparseAttentionProviderLogic, ReadOnlyFormsNeverWriteTheirInputs) {
    std::vector<StageSpec> stages = BlockSparseAttentionProvider().make_stages(make_bsa_view(5));
    const auto dual = DualSourceBlockSparseAttentionProvider().make_stages(make_bsa_view(7));
    stages.insert(stages.end(), dual.begin(), dual.end());
    for (const auto& stage : stages) {
        for (const auto& arg : stage.args) {
            EXPECT_NE(arg.kind, ArgKind::INOUT) << stage.name << " argument " << arg.index;
        }
    }
}

TEST(DraftBlockMaskProviderLogic, AcceptsTheFixedSixInputForm) {
    DraftBlockMaskProvider provider;
    for (const char* layout : {"uncompressed", "u8_by_token", "u8_by_channel"}) {
        EXPECT_TRUE(provider.validate(make_dbm_view(2, layout))) << layout;
    }
    EXPECT_TRUE(provider.validate(make_dbm_view(1)));
    EXPECT_TRUE(provider.validate(make_dbm_view(4)));
}

// There is no 3/4/5/8-input form: the arity is 6, plus the ignored `seqlen` of an upgraded legacy node (7).
TEST(DraftBlockMaskProviderLogic, RejectsAnyOtherArity) {
    DraftBlockMaskProvider provider;
    for (const size_t n : {3u, 4u, 5u, 8u}) {
        EXPECT_FALSE(provider.validate(make_dbm_view(2, "uncompressed", n))) << n << " inputs";
    }
}

// LEGACY WORKAROUND: a node upgraded from a 7-port legacy IR carries an extra input that nothing reads: it is accepted
// and no stage binds it.
TEST(DraftBlockMaskProviderLogic, LegacyExtraInputIsAcceptedAndUnbound) {
    DraftBlockMaskProvider provider;
    for (const char* layout : {"uncompressed", "u8_by_token", "u8_by_channel"}) {
        const auto view = make_dbm_view(2, layout, ov::op::extension::ve1::DraftBlockMask::kLegacyInputs);
        ASSERT_TRUE(provider.validate(view)) << layout;
        const auto six = provider.make_stages(make_dbm_view(2, layout));
        for (const auto& stage : provider.make_stages(view)) {
            for (const auto& arg : stage.args) {
                EXPECT_FALSE(arg.kind == ArgKind::INPUT &&
                             arg.index >= ov::op::extension::ve1::DraftBlockMask::kInputs)
                    << layout << " " << stage.name << " argument " << arg.index;
            }
        }
        ASSERT_EQ(six.size(), 5u);
        for (size_t i = 0; i < six.size(); ++i) {
            EXPECT_EQ(six[i].args.size(), provider.make_stages(view)[i].args.size()) << layout << " stage " << i;
        }
    }
}

TEST(DraftBlockMaskProviderLogic, RejectsInvalidAttributesAndScalarTypes) {
    DraftBlockMaskProvider provider;
    EXPECT_FALSE(provider.validate(make_dbm_view(0)));  // num_slots must be positive
    EXPECT_FALSE(provider.validate(make_dbm_view(-1)));

    auto bad_heads = make_dbm_view();
    bad_heads.attrs["num_heads"] = int64_t{3};  // D = 4 is not divisible by 3
    EXPECT_FALSE(provider.validate(bad_heads));
    bad_heads.attrs["num_heads"] = int64_t{0};
    EXPECT_FALSE(provider.validate(bad_heads));

    // topk (4) and valid_slots (5) must be integers.
    for (const size_t idx : {4u, 5u}) {
        auto bad = make_dbm_view();
        bad.inputs[idx] = TensorDesc{ov::element::f16, {1}};
        EXPECT_FALSE(provider.validate(bad)) << "input " << idx;
    }
    // The scalars may be i32 as well as i64.
    auto i32_scalars = make_dbm_view();
    i32_scalars.inputs[4] = TensorDesc{ov::element::i32, {}};
    i32_scalars.inputs[5] = TensorDesc{ov::element::i32, {1}};
    EXPECT_TRUE(provider.validate(i32_scalars));
}

// The k_ring_windows layout is an explicit attribute: it is never guessed from the dtype or the rank.
TEST(DraftBlockMaskProviderLogic, KRingLayoutMustMatchTheKRingTensor) {
    DraftBlockMaskProvider provider;

    // A rank-4 k_ring that is not u8, whichever the layout.
    for (const char* layout : {"uncompressed", "u8_by_token", "u8_by_channel"}) {
        auto v = make_dbm_view(2, layout);
        v.inputs[1] = TensorDesc{ov::element::f16, {1, 512, 2, 6}};
        EXPECT_FALSE(provider.validate(v)) << layout << " with a rank-4 f16 k_ring";
    }
    // A u8 layout with a rank-3 k_ring (f16 or u8).
    for (const char* layout : {"u8_by_token", "u8_by_channel"}) {
        for (const auto type : {ov::element::f16, ov::element::u8}) {
            auto v = make_dbm_view(2, layout);
            v.inputs[1] = TensorDesc{type, {4, 128, 4}};
            EXPECT_FALSE(provider.validate(v)) << layout << " with a rank-3 " << type << " k_ring";
        }
    }
    // The uncompressed layout with the raw u8 cache.
    auto uncompressed_u8 = make_dbm_view(2, "u8_by_token");
    uncompressed_u8.attrs["k_ring_layout"] = std::string("uncompressed");
    EXPECT_FALSE(provider.validate(uncompressed_u8));
    // The uncompressed ring is f16 (q_windows' type).
    auto uncompressed_f32 = make_dbm_view();
    uncompressed_f32.inputs[1] = TensorDesc{ov::element::f32, {4, 128, 4}};
    EXPECT_FALSE(provider.validate(uncompressed_f32));
}

TEST(DraftBlockMaskProviderLogic, RejectsAnUnknownKRingLayout) {
    DraftBlockMaskProvider provider;
    for (const char* layout : {"bogus", "", "U8_BY_TOKEN", "u8", "compressed"}) {
        auto v = make_dbm_view();
        v.attrs["k_ring_layout"] = std::string(layout);
        EXPECT_FALSE(provider.validate(v)) << "layout '" << layout << "'";
        auto u8 = make_dbm_view(2, "u8_by_channel");
        u8.attrs["k_ring_layout"] = std::string(layout);
        EXPECT_FALSE(provider.validate(u8)) << "layout '" << layout << "' with a u8 k_ring";
    }
}

// The raw int8 cache is a single batch slice: the stages read its dim 1 as the cache's own Lk_cache, and the mask is
// computed once for batch 1, so a batched cache is rejected instead of silently reading batch 0.
TEST(DraftBlockMaskProviderLogic, RejectsABatchedInt8Ring) {
    DraftBlockMaskProvider provider;
    for (const char* layout : {"u8_by_token", "u8_by_channel"}) {
        auto v = make_dbm_view(2, layout);
        set_dim(v.inputs[1], 0, 2);
        EXPECT_FALSE(provider.validate(v)) << layout;
    }
}

// An empty ring (Nk_ring == 0) has no window for the ring pooling stage to write: it is skipped at run time instead of
// being dispatched with a zero-sized work group, and the stage list keeps every stage (its indices are the bindings of
// an already compiled model).
TEST(DraftBlockMaskProviderLogic, EmptyRingSkipsTheRingPoolingStage) {
    DraftBlockMaskProvider provider;
    for (const char* layout : {"uncompressed", "u8_by_token", "u8_by_channel"}) {
        auto v = make_dbm_view(2, layout);
        if (std::string(layout) == "uncompressed") {
            set_dim(v.inputs[1], 0, 0);
        } else {
            set_dim(v.inputs[1], 1, 0);
        }
        ASSERT_TRUE(provider.validate(v)) << layout;
        const auto stages = provider.make_stages(v);
        ASSERT_EQ(stages.size(), 5u) << layout;
        EXPECT_EQ(stages[1].name, std::string("pool_k")) << layout;  // stage index 1
        RuntimeView no_host_values;
        static_cast<NodeView&>(no_host_values) = v;
        EXPECT_EQ(provider.execution_order(no_host_values, stages.size()), (std::vector<uint32_t>{0, 2, 3, 4})) << layout;
    }
    // Every internal buffer stays non-empty: they are bound to the kernel arguments of the stages that do run, and a
    // zero-element buffer cannot be bound.
    {
        DraftBlockMaskProvider provider;
        auto v = make_dbm_view(2);
        set_dim(v.inputs[0], 0, 0);  // Nq = 0: nothing to mask
        set_dim(v.inputs[1], 0, 0);  // an empty ring leaves nothing for the K pooling stages to write
        RuntimeView rv;
        static_cast<NodeView&>(rv) = v;
        for (const auto& b : provider.internal_buffers(rv)) {
            EXPECT_GT(b.elements, 0u);
        }
    }
    // A dynamic ring length is not an empty ring: the uncompressed ring's own extent is its dim 0.
    {
        DraftBlockMaskProvider provider;
        for (const char* layout : {"uncompressed", "u8_by_token"}) {
            auto v = make_dbm_view(2, layout);
            set_dim(v.inputs[1], std::string(layout) == "uncompressed" ? 0 : 1, -1);
            RuntimeView rv;
            static_cast<NodeView&>(rv) = v;
            EXPECT_EQ(provider.execution_order(rv, 5), (std::vector<uint32_t>{0, 1, 2, 3, 4})) << layout;
        }
    }
// A non-empty ring keeps all five stages.
    DraftBlockMaskProvider provider_all;
    const auto all = provider_all.make_stages(make_dbm_view());
    ASSERT_EQ(all.size(), 5u);
    EXPECT_EQ(all[1].name, std::string("pool_k"));
}

TEST(DraftBlockMaskProviderLogic, InferOutputsHasASingleBatchSlice) {
    DraftBlockMaskProvider provider;
    for (const char* layout : {"uncompressed", "u8_by_token", "u8_by_channel"}) {
        auto v = make_dbm_view(2, layout);
        v.outputs.clear();  // empty in infer_outputs()
        const auto outputs = provider.infer_outputs(v);
        ASSERT_EQ(outputs.size(), 1u) << layout;
        EXPECT_EQ(outputs[0].type, ov::element::u8) << layout;
        // [1, num_heads, Nq, Nk]: Nq = 4, Nk = Nk_ring (4) + Nk_cur (2).
        EXPECT_EQ(dims_of(outputs[0]), (std::vector<int64_t>{1, 2, 4, 6})) << layout;
    }
    // Dynamic Nq / Nk_cur: the batch dimension stays 1, the unknown extents are dynamic.
    auto dynamic = make_dbm_view();
    dynamic.outputs.clear();
    set_dim(dynamic.inputs[0], 0, -1);
    set_dim(dynamic.inputs[2], 0, -1);
    const auto outputs = provider.infer_outputs(dynamic);
    ASSERT_EQ(outputs.size(), 1u);
    EXPECT_EQ(dims_of(outputs[0]), (std::vector<int64_t>{1, 2, -1, -1}));
}

TEST(DraftBlockMaskProviderLogic, FiveFixedStages) {
    DraftBlockMaskProvider provider;
    for (const char* layout : {"uncompressed", "u8_by_token", "u8_by_channel"}) {
        const auto stages = provider.make_stages(make_dbm_view(2, layout));
        ASSERT_EQ(stages.size(), 5u) << layout;
        const char* names[] = {"pool_q", "pool_k", "pool_k_cur", "score_softmax", "topk_mask"};
        for (size_t i = 0; i < 5; ++i) {
            EXPECT_EQ(stages[i].name, names[i]) << layout << " stage " << i;
        }
    }
}

// topk (4) is the only host read: valid_slots lives in device memory and is clamped on the device.
TEST(DraftBlockMaskProviderLogic, HostReadsOnlyTopk) {
    DraftBlockMaskProvider provider;
    for (const char* layout : {"uncompressed", "u8_by_token", "u8_by_channel"}) {
        EXPECT_EQ(provider.host_read_inputs(make_dbm_view(2, layout)), (std::vector<uint32_t>{4})) << layout;
    }
}

// Every stage runs every time: with no valid history the cache pooling stage still runs (it writes zeros for the masked
// ring windows) and score_softmax masks them, so the stage order cannot depend on a runtime value.
TEST(DraftBlockMaskProviderLogic, ExecutionOrderIsShapeAndValueIndependent) {
    DraftBlockMaskProvider provider;
    for (const char* layout : {"uncompressed", "u8_by_token", "u8_by_channel"}) {
        const auto view = make_dbm_view(2, layout);
        for (const int64_t valid_slots : {0, 1, 2}) {
            EXPECT_EQ(provider.execution_order(make_dbm_runtime(view, valid_slots), 5),
                      (std::vector<uint32_t>{0, 1, 2, 3, 4}))
                << layout << " valid_slots " << valid_slots;
        }
    }
}

// The stage product of a node with a dynamic ring must not depend on the extent that changes: the number of ring windows
// that hold history travels as a runtime scalar, and the ring length itself as a dispatch scalar. The two stages that
// mask ring windows read valid_slots (input 5) on the device.
TEST(DraftBlockMaskProviderLogic, DynamicRingBakesNoCacheLength) {
    DraftBlockMaskProvider provider;
    for (const char* layout : {"uncompressed", "u8_by_token", "u8_by_channel"}) {
        auto view = make_dbm_view(2, layout);
        // Dynamic ring: its window count (dim 0), or the raw cache's Lk_cache (dim 1) that derives it.
        // A dynamic ring length is not an empty ring: every stage stays, in the list's own order.
        set_dim(view.inputs[1], std::string(layout) == "uncompressed" ? 0 : 1, -1);
        const auto stages = provider.make_stages(view);
        ASSERT_EQ(stages.size(), 5u) << layout;
        for (const auto& s : stages) {
            for (const auto& d : s.defines) {
                EXPECT_NE(d.first, "NUM_K_WINDOWS_CACHE") << layout << " " << s.name;
            }
        }
        const std::vector<size_t> valid_slots_stages{1, 3};  // pool_k, score_softmax
        for (const size_t idx : valid_slots_stages) {
            const auto& args = stages[idx].args;
            EXPECT_TRUE(std::any_of(args.begin(), args.end(), [](const auto& a) {
                return a.kind == ArgKind::INPUT && a.index == 5u;
            })) << layout << " " << stages[idx].name;
        }
        EXPECT_EQ(provider.host_read_inputs(view), (std::vector<uint32_t>{4})) << layout;
        // No host value is needed for valid_slots: the stage order is fixed.
        RuntimeView no_host_values;
        static_cast<NodeView&>(no_host_values) = view;
        EXPECT_EQ(provider.execution_order(no_host_values, stages.size()),
                  (std::vector<uint32_t>{0, 1, 2, 3, 4}))
            << layout;
    }
}

// The ring length reaches the kernels as a dispatch scalar: pool_k and score_softmax carry the window count of the ring
// (Nk_ring) that is read at run time and must not be baked into the JIT defines.
TEST(DraftBlockMaskProviderLogic, DynamicRingPassesTheCacheExtentAtRunTime) {
    DraftBlockMaskProvider provider;
    const auto view = make_dbm_view(2);  // Nk_ring = 4 windows over 2 slots
    DispatchSpec pool;
    provider.dispatch(1, make_dbm_runtime(view, 1), pool);
    ASSERT_FALSE(pool.scalars.empty());
    EXPECT_EQ(pool.scalars.back().v.i32, 4);  // num_k_windows_cache (uncompressed: no lk_cache_raw)
    DispatchSpec score;
    provider.dispatch(3, make_dbm_runtime(view, 1), score);
    ASSERT_EQ(score.scalars.size(), 6u);
    EXPECT_EQ(score.scalars[0].v.i32, 4);  // num_q_windows
    EXPECT_EQ(score.scalars[1].v.i32, 6);  // num_k_windows (ring + cur)
    EXPECT_EQ(score.scalars[5].v.i32, 4);  // num_k_windows_cache
}

TEST(DraftBlockMaskProviderLogic, DispatchesEveryStage) {
    DraftBlockMaskProvider provider;
    const auto rv = make_dbm_runtime(make_dbm_view(2), 2, 3);
    for (uint32_t stage = 0; stage < 5; ++stage) {
        DispatchSpec d;
        EXPECT_NO_THROW(provider.dispatch(stage, rv, d)) << "stage " << stage;
    }
    DispatchSpec d;
    EXPECT_THROW(provider.dispatch(5, rv, d), ov::Exception);
    // topk_mask carries topk as its last scalar.
    provider.dispatch(4, rv, d);
    ASSERT_EQ(d.scalars.size(), 4u);
    EXPECT_EQ(d.scalars[3].v.i32, 3);
}

// ---------------------------------------------------------------------------------------------------------------
// P3: the op and the provider read one resolution. The same malformed node must be refused by both, with the node's own
// validation failure reporting the malformed input and the provider's validate() returning false for that same view.
// ---------------------------------------------------------------------------------------------------------------

namespace {

using ov::op::extension::ve1::DraftBlockMask;

// Builds an op from static inputs and reports the
// validation failure, or "" when the op accepts the node.
template <class Make>
std::string op_error(Make&& make) {
    try {
        make();
    } catch (const ov::NodeValidationFailure& e) {
        return e.what();
    }
    return {};
}

ov::Output<ov::Node> p(const ov::element::Type& t, const ov::Shape& shape, const std::string& name) {
    auto param = std::make_shared<ov::op::v0::Parameter>(t, shape);
    param->set_friendly_name(name);
    param->output(0).set_names({name});
    return param->output(0);
}

// The two sides of one malformed node: the op's message (empty = accepted) and the provider's verdict.
struct TwoSides {
    std::string op;
    bool provider = false;
};

template <class MakeOp, class Provider>
TwoSides both_sides(MakeOp&& make_op, const Provider& provider, const NodeView& view) {
    TwoSides r;
    r.op = op_error(make_op);
    r.provider = provider.validate(view);
    return r;
}

}  // namespace

TEST(DraftBlockMaskProviderLogic, MalformedRingIsRefusedByTheOpAndTheProvider) {
    DraftBlockMaskProvider provider;
    const auto mask = ov::op::v0::Constant::create(ov::element::u8, {2, 2}, {1});
    const auto topk = ov::op::v0::Constant::create(ov::element::i64, {1}, {2});
    const auto slots = ov::op::v0::Constant::create(ov::element::i64, {1}, {2});
    const auto q = p(ov::element::f16, {4, 128, 4}, "q");
    const auto k_cur = p(ov::element::f16, {2, 128, 4}, "k_cur");
    // The raw int8 cache of the helper is [1, 512, 2, 6]: 512 is not a whole number of 128-token windows.
    auto view = make_dbm_view(2, "u8_by_token");
    set_dim(view.inputs[1], 1, 500);
    const auto ring = p(ov::element::u8, {1, 500, 2, 6}, "k");
    const auto sides = both_sides(
        [&] { DraftBlockMask(q, ring, k_cur, mask, topk, slots, 2, 2, DraftBlockMask::kLayoutU8ByToken); },
        provider,
        view);
    EXPECT_EQ(sides.op.empty(), sides.provider) << "op: " << sides.op;
    EXPECT_FALSE(sides.op.empty()) << "the cache is not a whole number of windows: neither side may accept it";

    // A batched raw cache (one batch slice only).
    auto batched = make_dbm_view(2, "u8_by_token");
    set_dim(batched.inputs[1], 0, 2);
    const auto batched_ring = p(ov::element::u8, {2, 512, 2, 6}, "k");
    const auto batched_sides = both_sides(
        [&] { DraftBlockMask(q, batched_ring, k_cur, mask, topk, slots, 2, 2, DraftBlockMask::kLayoutU8ByToken); },
        provider,
        batched);
    EXPECT_EQ(batched_sides.op.empty(), batched_sides.provider) << "op: " << batched_sides.op;
    EXPECT_FALSE(batched_sides.op.empty());

    // The well-formed ring: both accept.
    const auto ok_ring = p(ov::element::u8, {1, 512, 2, 6}, "k");
    EXPECT_TRUE(op_error([&] { DraftBlockMask(q, ok_ring, k_cur, mask, topk, slots, 2, 2, DraftBlockMask::kLayoutU8ByToken); }).empty());
    EXPECT_TRUE(provider.validate(make_dbm_view(2, "u8_by_token")));
}

// R5 makes a dynamic dimension unreadable (static_dim() throws), so validate() cannot see the run-time batch at compile
// time. P4: a dynamic ring is only valid for a run-time batch of 1; at run time the plugin calls infer_outputs() with the
// real shapes, and its throw is the only guard.
TEST(DraftBlockMaskProviderLogic, DynamicRingRejectsRunTimeBatchAboveOne) {
    DraftBlockMaskProvider provider;
    // The helper's batch-1 geometry: Nq = 4 windows, Nk_cur = 2 windows, HW = 2, Nk_ring = 4 windows over 2 slots.
    for (const char* layout : {"uncompressed", "u8_by_token", "u8_by_channel"}) {
        const bool compressed = std::string(layout) != "uncompressed";
        auto view = make_dbm_view(2, layout);
        set_dim(view.inputs[0], 0, 4);
        set_dim(view.inputs[2], 0, 2);
        set_dim(view.inputs[1], compressed ? 1 : 0, -1);  // the ring length: the node's only dynamic extent
        ASSERT_TRUE(provider.validate(view)) << layout;
        EXPECT_NO_THROW(provider.infer_outputs(view)) << layout << " a dynamic ring at batch 1";
        if (compressed) {
            // The raw cache carries the batch: its slice axis is read by the pooling stage, and a dynamic ring supports
            // one slice only.
            for (const int64_t batch : {2, 4}) {
                auto batched = view;
                set_dim(batched.inputs[1], 0, batch);
                EXPECT_FALSE(provider.validate(batched)) << layout << " run-time batch " << batch;
                EXPECT_THROW(provider.infer_outputs(batched), ov::Exception) << layout << " run-time batch " << batch;
            }
        }
        // A node without a dynamic ring keeps whatever extent it was compiled for.
        auto static_ring = view;
        set_dim(static_ring.inputs[1], compressed ? 1 : 0, compressed ? 512 : 4);
        EXPECT_NO_THROW(provider.infer_outputs(static_ring)) << layout << " a static ring";
    }
}

// P4: the rejection is reachable and carries the resolution's own reason, i.e. the resolution's message (not a bare
// "unsupported node") is what an operator reading the failure gets.
TEST(DraftBlockMaskProviderLogic, BatchedRingIsReportedAsASingleBatchSlice) {
    DraftBlockMaskProvider provider;
    for (const char* layout : {"u8_by_token", "u8_by_channel"}) {
        auto view = make_dbm_view(2, layout);
        set_dim(view.inputs[1], 0, 2);
        EXPECT_FALSE(provider.validate(view)) << layout;
        // The provider's infer_outputs() reports the same resolution failure with its reason; the plugin never gets
        // there for this node (validate() already refused it), so this only checks the message is not lost.
        try {
            provider.infer_outputs(view);
            ADD_FAILURE() << layout << ": a batched raw cache resolved";
        } catch (const ov::Exception& e) {
            EXPECT_NE(std::string(e.what()).find("single batch slice"), std::string::npos) << e.what();
        }
    }
}
