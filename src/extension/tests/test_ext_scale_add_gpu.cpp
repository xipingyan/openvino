// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// UT-3 / UT-4: ve1::SampleScaleAdd (mocks/sample) end-to-end on GPU: requires an Intel GPU and the GPU plugin kernel
// provider support. The operation lives in the sample extension, the shipped library carries the framework only.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>

#include "openvino/core/except.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convolution.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/relu.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/variadic_split.hpp"
#include "openvino/runtime/core.hpp"
#include "openvino/runtime/internal_properties.hpp"
#include "openvino/runtime/properties.hpp"
#include "test_utils.hpp"

using namespace ov_ext_test;

namespace {

bool has_gpu(ov::Core& core) {
    for (const auto& d : core.get_available_devices()) {
        if (d.rfind("GPU", 0) == 0) {
            return true;
        }
    }
    return false;
}

class SampleScaleAddGpu : public ::testing::Test {
protected:
    void SetUp() override {
        m_core = std::make_unique<ov::Core>();
        if (!has_gpu(*m_core)) {
            GTEST_SKIP() << "No GPU device available";
        }
        m_core->add_extension(sample_library());
    }

    std::shared_ptr<ov::Model> read(const std::shared_ptr<ov::Model>& model) {
        const auto ir = serialize(model);
        return m_core->read_model(ir.xml, ir.weights());
    }

    std::shared_ptr<ov::Model> make_model(ov::element::Type et, const ov::PartialShape& shape, float a, float b) {
        return make_scale_add_model(et, shape, a, b);
    }

    std::unique_ptr<ov::Core> m_core;
};

void check_scale_add(ov::InferRequest& req, const ov::Shape& shape, float a, float b, float tol) {
    ov::Tensor in(ov::element::f32, shape);
    auto* p = in.data<float>();
    for (size_t i = 0; i < in.get_size(); ++i) {
        p[i] = static_cast<float>(i % 17) * 0.25f - 2.0f;
    }
    req.set_input_tensor(in);
    req.infer();
    auto out = req.get_output_tensor();
    ASSERT_EQ(out.get_shape(), shape);
    const auto* o = out.data<float>();
    for (size_t i = 0; i < in.get_size(); ++i) {
        ASSERT_NEAR(o[i], p[i] * a + b, tol) << "index " << i;
    }
}

// y = x * a + b, either through SampleScaleAdd (created by name) or through standard Multiply + Add
ov::Output<ov::Node> scale_add(bool use_extension, const ov::Output<ov::Node>& x, float a, float b) {
    if (use_extension) {
        return create_op(sample_library(), "SampleScaleAdd", "ve1", {x}, {{"alpha", a}, {"beta", b}})[0];
    }
    auto mul = std::make_shared<ov::op::v1::Multiply>(x, ov::op::v0::Constant::create(ov::element::f32, {}, {a}));
    return std::make_shared<ov::op::v1::Add>(mul, ov::op::v0::Constant::create(ov::element::f32, {}, {b}));
}

std::shared_ptr<ov::Node> conv3x3(const ov::Output<ov::Node>& x, size_t channels, float seed) {
    std::vector<float> w(channels * channels * 9);
    for (size_t i = 0; i < w.size(); ++i) {
        w[i] = std::sin(seed + static_cast<float>(i)) * 0.1f;
    }
    auto weights = ov::op::v0::Constant::create(ov::element::f32, {channels, channels, 3, 3}, w);
    return std::make_shared<ov::op::v1::Convolution>(x,
                                                     weights,
                                                     ov::Strides{1, 1},
                                                     ov::CoordinateDiff{1, 1},
                                                     ov::CoordinateDiff{1, 1},
                                                     ov::Strides{1, 1});
}

// Padded convolutions around SampleScaleAdd: the producer of SampleScaleAdd is shared with a padded convolution and the
// output of SampleScaleAdd feeds a padded convolution. The extension kernel only supports dense tensors.
std::shared_ptr<ov::Model> make_conv_model(const ov::Core* ext_core) {
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 8, 16, 16});
    auto relu = std::make_shared<ov::op::v0::Relu>(conv3x3(x, 8, 0.0f));
    auto ext = scale_add(ext_core, relu, 2.0f, 0.5f);
    auto out0 = conv3x3(ext, 8, 1.0f);
    auto out1 = conv3x3(relu, 8, 2.0f);
    return std::make_shared<ov::Model>(ov::OutputVector{out0, out1}, ov::ParameterVector{x});
}

// SampleScaleAdd consumes a dynamic VariadicSplit output (candidate for in-place crop with a padded view).
std::shared_ptr<ov::Model> make_split_model(const ov::Core* ext_core) {
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, 8, -1, -1});
    auto split =
        std::make_shared<ov::op::v1::VariadicSplit>(x,
                                                    ov::op::v0::Constant::create(ov::element::i64, {}, {1}),
                                                    ov::op::v0::Constant::create(ov::element::i64, {2}, {3, 5}));
    auto ext0 = scale_add(ext_core, split->output(0), 2.0f, 0.5f);
    auto ext1 = scale_add(ext_core, split->output(1), -1.0f, 3.0f);
    return std::make_shared<ov::Model>(ov::OutputVector{ext0, ext1}, ov::ParameterVector{x});
}

// A dynamic VariadicSplit along the feature axis into size-1 slices, each squeezed by a Reshape (the pattern whose
// in-place crop propagates a padded view through the Reshape) before it feeds SampleScaleAdd.
std::shared_ptr<ov::Model> make_split_reshape_model(const ov::Core* ext_core) {
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, 3, 4, 8});
    auto split =
        std::make_shared<ov::op::v1::VariadicSplit>(x,
                                                    ov::op::v0::Constant::create(ov::element::i64, {}, {1}),
                                                    ov::op::v0::Constant::create(ov::element::i64, {3}, {1, 1, 1}));
    ov::OutputVector outputs;
    for (size_t i = 0; i < 3; ++i) {
        auto squeezed = std::make_shared<ov::op::v1::Reshape>(
            split->output(i),
            ov::op::v0::Constant::create(ov::element::i64, {3}, std::vector<int64_t>{0, 4, 8}),
            true);
        outputs.push_back(scale_add(ext_core, squeezed, 1.0f + static_cast<float>(i), 0.5f));
    }
    return std::make_shared<ov::Model>(outputs, ov::ParameterVector{x});
}

void compare_with_reference(ov::CompiledModel& actual,
                            ov::CompiledModel& expected,
                            const ov::Shape& in_shape,
                            float tol = 1e-3f) {
    ov::Tensor in(ov::element::f32, in_shape);
    auto* p = in.data<float>();
    for (size_t i = 0; i < in.get_size(); ++i) {
        p[i] = std::cos(static_cast<float>(i) * 0.37f);
    }
    auto req = actual.create_infer_request();
    auto ref = expected.create_infer_request();
    req.set_input_tensor(in);
    ref.set_input_tensor(in);
    req.infer();
    ref.infer();
    for (size_t o = 0; o < actual.outputs().size(); ++o) {
        const auto out = req.get_output_tensor(o);
        const auto exp = ref.get_output_tensor(o);
        ASSERT_EQ(out.get_shape(), exp.get_shape()) << "output " << o;
        const auto* a = out.data<float>();
        const auto* e = exp.data<float>();
        for (size_t i = 0; i < out.get_size(); ++i) {
            ASSERT_NEAR(a[i], e[i], tol) << "output " << o << " index " << i;
        }
    }
}

}  // namespace

namespace {

size_t count_layer_type(const ov::CompiledModel& compiled, const std::string& layer_type) {
    size_t n = 0;
    for (const auto& op : compiled.get_runtime_model()->get_ordered_ops()) {
        const auto& rt = op->get_rt_info();
        auto it = rt.find("layerType");
        n += (it != rt.end() && it->second.as<std::string>() == layer_type) ? 1 : 0;
    }
    return n;
}

// Relu(x * a + b); SampleScaleAdd (created by name) when ext_core is set, standard operations otherwise.
std::shared_ptr<ov::Model> make_scale_add_relu_model(const ov::Core* ext_core, const ov::PartialShape& shape) {
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, shape);
    auto sa = scale_add(ext_core, x, 2.0f, -0.5f);
    sa.get_node()->set_friendly_name("scale_add");
    auto relu = std::make_shared<ov::op::v0::Relu>(sa);
    relu->set_friendly_name("relu");
    return std::make_shared<ov::Model>(ov::OutputVector{relu}, ov::ParameterVector{x});
}

// Compilation configuration that asks for the plugin passes of the extension.
ov::AnyMap with_extension_passes(ov::element::Type precision = ov::element::f32) {
    return {ov::hint::inference_precision(precision), ov::internal::enable_runtime_extension_passes(true)};
}

}  // namespace

TEST_F(SampleScaleAddGpu, StaticFp32) {
    auto model = read(make_model(ov::element::f32, {1, 3, 8, 8}, 2.5f, -1.0f));
    auto compiled = m_core->compile_model(model, "GPU", ov::hint::inference_precision(ov::element::f32));
    auto req = compiled.create_infer_request();
    check_scale_add(req, {1, 3, 8, 8}, 2.5f, -1.0f, 1e-5f);
}

TEST_F(SampleScaleAddGpu, DefaultPrecision) {
    auto model = read(make_model(ov::element::f32, {1, 3, 8, 8}, 2.5f, -1.0f));
    auto compiled = m_core->compile_model(model, "GPU");
    auto req = compiled.create_infer_request();
    check_scale_add(req, {1, 3, 8, 8}, 2.5f, -1.0f, 1e-2f);
}

TEST_F(SampleScaleAddGpu, DynamicShape) {
    auto model = read(make_model(ov::element::f32, {-1, 4, -1, -1}, 0.5f, 3.0f));
    auto compiled = m_core->compile_model(model, "GPU", ov::hint::inference_precision(ov::element::f32));
    auto req = compiled.create_infer_request();
    check_scale_add(req, {1, 4, 5, 6}, 0.5f, 3.0f, 1e-5f);
    check_scale_add(req, {2, 4, 3, 7}, 0.5f, 3.0f, 1e-5f);
}

TEST_F(SampleScaleAddGpu, QueryModel) {
    auto model = read(make_model(ov::element::f32, {1, 3, 8, 8}, 1.0f, 0.0f));
    std::string name;
    for (const auto& op : model->get_ordered_ops()) {
        if (std::string(op->get_type_name()) == "SampleScaleAdd") {
            name = op->get_friendly_name();
        }
    }
    EXPECT_EQ(m_core->query_model(model, "GPU").count(name), 1u);
}

TEST_F(SampleScaleAddGpu, CompiledModelOutlivesCore) {
    auto model = read(make_model(ov::element::f32, {1, 3, 8, 8}, 2.0f, 1.0f));
    auto compiled = m_core->compile_model(model, "GPU", ov::hint::inference_precision(ov::element::f32));
    m_core.reset();
    auto req = compiled.create_infer_request();
    check_scale_add(req, {1, 3, 8, 8}, 2.0f, 1.0f, 1e-5f);
}

TEST_F(SampleScaleAddGpu, ModelCacheRoundTrip) {
    TempDir cache;
    auto model = read(make_model(ov::element::f32, {1, 3, 8, 8}, 2.0f, 1.0f));
    const ov::AnyMap cfg{ov::cache_dir(cache.path().string()), ov::hint::inference_precision(ov::element::f32)};
    {
        auto compiled = m_core->compile_model(model, "GPU", cfg);
        EXPECT_FALSE(compiled.get_property(ov::loaded_from_cache));
    }
    auto compiled = m_core->compile_model(model, "GPU", cfg);
    EXPECT_TRUE(compiled.get_property(ov::loaded_from_cache));
    auto req = compiled.create_infer_request();
    check_scale_add(req, {1, 3, 8, 8}, 2.0f, 1.0f, 1e-5f);
}

// The plugin passes of the extension run only for a compilation that asks for them
// (ov::internal::enable_runtime_extension_passes). A model with standard operations is cached separately with and
// without them, in one Core.
TEST_F(SampleScaleAddGpu, ModelCacheDependsOnEnableRuntimeExtension) {
    TempDir cache;
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 3, 8, 8});
    auto mul = std::make_shared<ov::op::v1::Multiply>(x, ov::op::v0::Constant::create(ov::element::f32, {}, {3.0f}));
    auto add = std::make_shared<ov::op::v1::Add>(mul, ov::op::v0::Constant::create(ov::element::f32, {}, {-0.5f}));
    auto model = std::make_shared<ov::Model>(ov::OutputVector{add}, ov::ParameterVector{x});
    const ov::AnyMap plain_cfg{ov::cache_dir(cache.path().string()), ov::hint::inference_precision(ov::element::f32)};
    const ov::AnyMap ext_cfg{ov::cache_dir(cache.path().string()),
                             ov::hint::inference_precision(ov::element::f32),
                             ov::internal::enable_runtime_extension_passes(true)};

    const auto has_external_op = [](const ov::CompiledModel& compiled) {
        for (const auto& op : compiled.get_runtime_model()->get_ordered_ops()) {
            const auto& rt = op->get_rt_info();
            auto it = rt.find("layerType");
            if (it != rt.end() && it->second.as<std::string>() == "SampleScaleAdd") {
                return true;
            }
        }
        return false;
    };

    {
        auto compiled = m_core->compile_model(model, "GPU", plain_cfg);
        EXPECT_FALSE(compiled.get_property(ov::loaded_from_cache));
        EXPECT_FALSE(has_external_op(compiled));
    }
    {
        auto compiled = m_core->compile_model(model, "GPU", ext_cfg);
        EXPECT_FALSE(compiled.get_property(ov::loaded_from_cache));
        EXPECT_TRUE(has_external_op(compiled));
    }
    {
        auto compiled = m_core->compile_model(model, "GPU", ext_cfg);
        EXPECT_TRUE(compiled.get_property(ov::loaded_from_cache));
        EXPECT_TRUE(has_external_op(compiled));
        auto req = compiled.create_infer_request();
        check_scale_add(req, {1, 3, 8, 8}, 3.0f, -0.5f, 1e-5f);
    }
    {
        auto compiled = m_core->compile_model(model, "GPU", plain_cfg);
        EXPECT_TRUE(compiled.get_property(ov::loaded_from_cache));
        EXPECT_FALSE(has_external_op(compiled));
    }
}

// Extension passes are opt-in per compilation and that opt-in is the only caching property they add: loading an
// extension must not change the cache key of any other compilation.
TEST_F(SampleScaleAddGpu, ExtensionPassesOptInIsTheOnlyCachingProperty) {
    const auto caching = m_core->get_property("GPU", ov::internal::caching_properties);
    const auto opt_in = std::find_if(caching.begin(),
                                     caching.end(),
                                     [](const ov::PropertyName& p) {
                                         return p == ov::internal::enable_runtime_extension_passes.name();
                                     });
    ASSERT_NE(opt_in, caching.end());
    EXPECT_EQ(opt_in->is_mutable(), true);
    const auto fingerprint = std::find_if(caching.begin(),
                                          caching.end(),
                                          [](const ov::PropertyName& p) {
                                              return p == "GPU_EXTENSION_FINGERPRINT";
                                          });
    EXPECT_EQ(fingerprint, caching.end());
}

// UT-4: the GPU plugin pass of the extension fuses Mul+Add only for a compilation that asks for it, on GPU only.
// Both compilations use the same Core, as a pipeline that compiles several models does.
TEST_F(SampleScaleAddGpu, PluginPassIsOptInPerCompilation) {
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 3, 8, 8});
    auto mul = std::make_shared<ov::op::v1::Multiply>(x, ov::op::v0::Constant::create(ov::element::f32, {}, {3.0f}));
    auto add = std::make_shared<ov::op::v1::Add>(mul, ov::op::v0::Constant::create(ov::element::f32, {}, {-0.5f}));
    auto model = std::make_shared<ov::Model>(ov::OutputVector{add}, ov::ParameterVector{x});

    auto not_requested = m_core->compile_model(model, "GPU", ov::hint::inference_precision(ov::element::f32));
    EXPECT_EQ(count_layer_type(not_requested, "SampleScaleAdd"), 0u);
    auto plain_req = not_requested.create_infer_request();
    check_scale_add(plain_req, {1, 3, 8, 8}, 3.0f, -0.5f, 1e-5f);

    auto gpu = m_core->compile_model(
        model,
        "GPU",
        {ov::hint::inference_precision(ov::element::f32), ov::internal::enable_runtime_extension_passes(true)});
    // Operations executed by runtime extension kernel providers appear with the type of the extension operation
    EXPECT_EQ(count_layer_type(gpu, "SampleScaleAdd"), 1u);
    auto gpu_req = gpu.create_infer_request();
    check_scale_add(gpu_req, {1, 3, 8, 8}, 3.0f, -0.5f, 1e-5f);

    auto cpu = m_core->compile_model(model, "CPU");
    auto cpu_req = cpu.create_infer_request();
    check_scale_add(cpu_req, {1, 3, 8, 8}, 3.0f, -0.5f, 1e-5f);
}

// Operations of the extension compile without asking for its passes; the passes do not run then.
TEST_F(SampleScaleAddGpu, ExtensionOpsDoNotNeedOptIn) {
    const ov::AnyMap cfg{ov::hint::inference_precision(ov::element::f32)};
    auto actual = m_core->compile_model(make_scale_add_relu_model(m_core.get(), {1, 4, 8, 8}), "GPU", cfg);
    EXPECT_EQ(count_layer_type(actual, "SampleScaleAdd"), 1u);
    EXPECT_GE(count_layer_type(actual, "Activation"), 1u);
    auto expected = m_core->compile_model(make_scale_add_relu_model(nullptr, {1, 4, 8, 8}), "CPU");
    compare_with_reference(actual, expected, {1, 4, 8, 8});
}

// Asking for the extension passes without a loaded extension has no effect on the model (a warning is logged in builds
// with OpenVINO logging enabled).
TEST_F(SampleScaleAddGpu, EnableRuntimeExtensionWithoutExtensionIsNoOp) {
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 3, 8, 8});
    auto mul = std::make_shared<ov::op::v1::Multiply>(x, ov::op::v0::Constant::create(ov::element::f32, {}, {3.0f}));
    auto add = std::make_shared<ov::op::v1::Add>(mul, ov::op::v0::Constant::create(ov::element::f32, {}, {-0.5f}));
    auto model = std::make_shared<ov::Model>(ov::OutputVector{add}, ov::ParameterVector{x});

    ov::Core plain;  // no extension loaded
    auto compiled = plain.compile_model(model, "GPU", with_extension_passes());
    EXPECT_EQ(count_layer_type(compiled, "SampleScaleAdd"), 0u);
    auto req = compiled.create_infer_request();
    check_scale_add(req, {1, 3, 8, 8}, 3.0f, -0.5f, 1e-5f);
}

// Padding required by neighbouring OpenCL convolutions must not reach the dense external_op kernel. On devices where
// convolutions run through oneDNN (no padded inputs) the model must still compile and match the reference.
TEST_F(SampleScaleAddGpu, ConvolutionPaddingAroundExtensionOp) {
    const ov::AnyMap cfg{ov::hint::inference_precision(ov::element::f32)};
    auto actual = m_core->compile_model(make_conv_model(m_core.get()), "GPU", cfg);
    auto expected = m_core->compile_model(make_conv_model(nullptr), "CPU");
    compare_with_reference(actual, expected, {1, 8, 16, 16});
}

// Sub-views produced by (runtime) in-place crop optimization must not be passed to the dense external_op kernel.
TEST_F(SampleScaleAddGpu, DynamicSplitFeedsExtensionOp) {
    const ov::AnyMap cfg{ov::hint::inference_precision(ov::element::f32)};
    auto actual = m_core->compile_model(make_split_model(m_core.get()), "GPU", cfg);
    auto expected = m_core->compile_model(make_split_model(nullptr), "CPU");
    compare_with_reference(actual, expected, {1, 8, 5, 7});
    compare_with_reference(actual, expected, {2, 8, 3, 4});
}

// The padded view of an in-place crop must not reach the dense external_op kernel through a Reshape either.
TEST_F(SampleScaleAddGpu, DynamicSplitReshapeFeedsExtensionOp) {
    const ov::AnyMap cfg{ov::hint::inference_precision(ov::element::f32)};
    auto actual = m_core->compile_model(make_split_reshape_model(m_core.get()), "GPU", cfg);
    auto expected = m_core->compile_model(make_split_reshape_model(nullptr), "CPU");
    compare_with_reference(actual, expected, {5, 3, 4, 8});
    compare_with_reference(actual, expected, {2, 3, 4, 8});
}

// PRE_GPU_TRANSFORMATIONS pass FuseSampleScaleAddRelu (registered right after FuseSampleScaleAdd):
// SampleScaleAdd + Relu become one
// external_op.
TEST_F(SampleScaleAddGpu, ReluPassFusesRelu) {
    const auto cfg = with_extension_passes();
    auto actual = m_core->compile_model(make_scale_add_relu_model(m_core.get(), {1, 4, 8, 8}), "GPU", cfg);
    EXPECT_EQ(count_layer_type(actual, "SampleScaleAdd"), 1u);
    EXPECT_EQ(count_layer_type(actual, "Activation"), 0u);
    // The execution graph reports the extension operation with its attributes and the fused operation names.
    bool found = false;
    for (const auto& op : actual.get_runtime_model()->get_ordered_ops()) {
        const auto& rt = op->get_rt_info();
        auto type = rt.find("layerType");
        if (type == rt.end() || type->second.as<std::string>() != "SampleScaleAdd") {
            continue;
        }
        found = true;
        EXPECT_EQ(rt.at("ext_attr.relu").as<std::string>(), "true");
        const auto names = rt.at("originalLayersNames").as<std::string>();
        EXPECT_NE(names.find("scale_add"), std::string::npos) << names;
        EXPECT_NE(names.find("relu"), std::string::npos) << names;
    }
    EXPECT_TRUE(found);
    auto expected = m_core->compile_model(make_scale_add_relu_model(nullptr, {1, 4, 8, 8}), "CPU");
    compare_with_reference(actual, expected, {1, 4, 8, 8});
}

// Both PRE passes in registration order (Mul + Add -> SampleScaleAdd -> + Relu): the chain of the sample binder.
TEST_F(SampleScaleAddGpu, PassesChainInRegistrationOrder) {
    const auto cfg = with_extension_passes();
    auto actual = m_core->compile_model(make_scale_add_relu_model(nullptr, {1, 4, 8, 8}), "GPU", cfg);
    EXPECT_EQ(count_layer_type(actual, "SampleScaleAdd"), 1u);
    EXPECT_EQ(count_layer_type(actual, "Activation"), 0u);
    auto expected = m_core->compile_model(make_scale_add_relu_model(nullptr, {1, 4, 8, 8}), "CPU");
    compare_with_reference(actual, expected, {1, 4, 8, 8});
}

// SampleScaleAdd with two consumers must not absorb the Relu: both outputs stay correct.
TEST_F(SampleScaleAddGpu, ReluNotFusedWhenScaleAddIsShared) {
    const auto make = [](const ov::Core* ext_core) {
        auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 4, 8, 8});
        auto sa = scale_add(ext_core, x, 2.0f, -0.5f);
        auto relu = std::make_shared<ov::op::v0::Relu>(sa);
        return std::make_shared<ov::Model>(ov::OutputVector{relu, sa}, ov::ParameterVector{x});
    };
    const auto cfg = with_extension_passes();
    auto actual = m_core->compile_model(make(m_core.get()), "GPU", cfg);
    EXPECT_EQ(count_layer_type(actual, "SampleScaleAdd"), 1u);
    EXPECT_GE(count_layer_type(actual, "Activation"), 1u);
    auto expected = m_core->compile_model(make(nullptr), "CPU");
    compare_with_reference(actual, expected, {1, 4, 8, 8});
}

TEST_F(SampleScaleAddGpu, FusedReluDynamicShape) {
    const auto cfg = with_extension_passes();
    auto actual = m_core->compile_model(make_scale_add_relu_model(m_core.get(), {-1, 4, -1, -1}), "GPU", cfg);
    auto expected = m_core->compile_model(make_scale_add_relu_model(nullptr, {-1, 4, -1, -1}), "CPU");
    compare_with_reference(actual, expected, {1, 4, 5, 6});
    compare_with_reference(actual, expected, {2, 4, 3, 7});
}

TEST_F(SampleScaleAddGpu, FusedReluFp16) {
    const auto cfg = with_extension_passes(ov::element::f16);
    auto actual = m_core->compile_model(make_scale_add_relu_model(m_core.get(), {1, 4, 8, 8}), "GPU", cfg);
    EXPECT_EQ(count_layer_type(actual, "SampleScaleAdd"), 1u);
    EXPECT_EQ(count_layer_type(actual, "Activation"), 0u);
    auto expected = m_core->compile_model(make_scale_add_relu_model(nullptr, {1, 4, 8, 8}), "CPU");
    compare_with_reference(actual, expected, {1, 4, 8, 8}, 1e-2f);
}

// The relu attribute of the fused operation survives the compiled model export / import.
TEST_F(SampleScaleAddGpu, FusedReluModelCacheRoundTrip) {
    TempDir cache;
    auto cfg = with_extension_passes();
    cfg[ov::cache_dir.name()] = cache.path().string();
    {
        auto compiled = m_core->compile_model(make_scale_add_relu_model(nullptr, {1, 4, 8, 8}), "GPU", cfg);
        EXPECT_FALSE(compiled.get_property(ov::loaded_from_cache));
    }
    auto actual = m_core->compile_model(make_scale_add_relu_model(nullptr, {1, 4, 8, 8}), "GPU", cfg);
    EXPECT_TRUE(actual.get_property(ov::loaded_from_cache));
    auto expected = m_core->compile_model(make_scale_add_relu_model(nullptr, {1, 4, 8, 8}), "CPU");
    compare_with_reference(actual, expected, {1, 4, 8, 8});
}
