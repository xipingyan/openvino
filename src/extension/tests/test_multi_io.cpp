// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// Multi-input / multi-output / multi-stage runtime extension operations on GPU and ov::create_op attribute
// handling. The operations (ExtPair, ExtPair2) come from the test-only extension mocks/pair_extension.cpp, which is
// loaded like any other runtime extension library.
//
// GPU tests run with OV_GPU_USE_ONEDNN=0 (effective in builds with GPU debug capabilities): convolutions then use
// OpenCL kernels that need padded inputs, which is the situation where the plugin has to keep the inputs and outputs
// of runtime extension operations dense.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <functional>
#include <map>
#include <random>

#include "openvino/core/except.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convolution.hpp"
#include "openvino/op/if.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/relu.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/runtime/core.hpp"
#include "openvino/runtime/properties.hpp"
#include "test_utils.hpp"

using namespace ov_ext_test;

namespace {

using Out = ov::Output<ov::Node>;
using PairFn = std::function<ov::OutputVector(const Out&, const Out&)>;
using Topology = std::function<std::shared_ptr<ov::Model>(const PairFn&)>;

bool has_gpu(ov::Core& core) {
    for (const auto& d : core.get_available_devices()) {
        if (d.rfind("GPU", 0) == 0) {
            return true;
        }
    }
    return false;
}

std::shared_ptr<ov::op::v0::Parameter> param(const ov::PartialShape& shape, ov::element::Type type = ov::element::f32) {
    return std::make_shared<ov::op::v0::Parameter>(type, shape);
}

// out0 = a + b, out1 = a - b with standard operations
PairFn reference_pair() {
    return [](const Out& a, const Out& b) {
        return ov::OutputVector{std::make_shared<ov::op::v1::Add>(a, b), std::make_shared<ov::op::v1::Subtract>(a, b)};
    };
}

PairFn extension_pair(const ov::Core& core, const std::string& type = "ExtPair") {
    return [&core, type](const Out& a, const Out& b) {
        return ov::create_op(core, type, "test", {a, b});
    };
}

std::shared_ptr<ov::Node> conv3x3(const Out& x, size_t channels, float seed) {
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

std::shared_ptr<ov::Node> relu_conv(const ov::Output<ov::Node>& x, float seed) {
    return std::make_shared<ov::op::v0::Relu>(conv3x3(x, 8, seed));
}

std::vector<float> random_data(size_t size, unsigned seed) {
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> dist(-1.f, 1.f);
    std::vector<float> data(size);
    for (auto& v : data) {
        v = dist(gen);
    }
    return data;
}

class PairExtensionGpu : public ::testing::Test {
protected:
    // The guards must outlive the Core: the environment is read when the GPU plugin is created.
    PairExtensionGpu() : m_discovery(disable_discovery()), m_ocl_convolutions("OV_GPU_USE_ONEDNN", std::string("0")) {}

    void SetUp() override {
        m_core = std::make_unique<ov::Core>();
        if (!has_gpu(*m_core)) {
            GTEST_SKIP() << "No GPU device available";
        }
        m_core->add_extension(mock_library("pair"));
    }

    // Runs the model on GPU with random inputs; models are compiled one after another.
    std::vector<std::vector<float>> run(const std::shared_ptr<ov::Model>& model, const ov::AnyMap& config = {}) {
        auto cfg = config;
        cfg[ov::hint::inference_precision.name()] = ov::element::f32;
        auto compiled = m_core->compile_model(model, "GPU", cfg);
        return infer(compiled);
    }

    static std::vector<std::vector<float>> infer(ov::CompiledModel& compiled) {
        auto request = compiled.create_infer_request();
        for (size_t i = 0; i < compiled.inputs().size(); ++i) {
            ov::Tensor t(ov::element::f32, compiled.input(i).get_shape());
            const auto data = random_data(t.get_size(), 1 + static_cast<unsigned>(i));
            std::copy(data.begin(), data.end(), t.data<float>());
            request.set_input_tensor(i, t);
        }
        request.infer();
        std::vector<std::vector<float>> outputs;
        for (size_t i = 0; i < compiled.outputs().size(); ++i) {
            const auto t = request.get_output_tensor(i);
            outputs.emplace_back(t.data<float>(), t.data<float>() + t.get_size());
        }
        return outputs;
    }

    // Compares the model built with the extension operation against the same model built with standard operations.
    void expect_same_as_reference(const Topology& topology, const std::string& pair_type = "ExtPair") {
        const auto actual = run(topology(extension_pair(*m_core, pair_type)));
        const auto expected = run(topology(reference_pair()));
        ASSERT_EQ(actual.size(), expected.size());
        for (size_t o = 0; o < actual.size(); ++o) {
            ASSERT_EQ(actual[o].size(), expected[o].size()) << "output " << o;
            for (size_t i = 0; i < actual[o].size(); ++i) {
                ASSERT_NEAR(actual[o][i], expected[o][i], 1e-3f) << "output " << o << " index " << i;
            }
        }
    }

    EnvGuard m_discovery;
    EnvGuard m_ocl_convolutions;
    std::unique_ptr<ov::Core> m_core;
};

Topology basic_topology() {
    return [](const PairFn& pair) {
        auto a = param({1, 8, 16, 16});
        auto b = param({1, 8, 16, 16});
        return std::make_shared<ov::Model>(pair(a, b), ov::ParameterVector{a, b});
    };
}

// The same output feeds both inputs of the operation and a convolution that needs a padded input
Topology same_dependency_topology() {
    return [](const PairFn& pair) {
        auto x = param({1, 8, 16, 16});
        auto shared = relu_conv(x, 0.f);
        auto outputs = pair(shared, shared);
        return std::make_shared<ov::Model>(ov::OutputVector{conv3x3(outputs[0], 8, 1.f), conv3x3(shared, 8, 2.f)},
                                           ov::ParameterVector{x});
    };
}

// Output `port` of the operation feeds a convolution that needs a padded input
Topology output_to_convolution_topology(size_t port) {
    return [port](const PairFn& pair) {
        auto x = param({1, 8, 16, 16});
        auto y = param({1, 8, 16, 16});
        auto outputs = pair(relu_conv(x, 0.f), relu_conv(y, 3.f));
        return std::make_shared<ov::Model>(ov::OutputVector{conv3x3(outputs[port], 8, 1.f)}, ov::ParameterVector{x, y});
    };
}

// If whose then-branch contains the operation
std::shared_ptr<ov::Model> make_if_model(const PairFn& pair) {
    const ov::PartialShape shape{1, 4, 8, 8};
    auto cond = param({1}, ov::element::boolean);
    auto a = param(shape);
    auto b = param(shape);
    auto then_a = param(shape);
    auto then_b = param(shape);
    auto then_body =
        std::make_shared<ov::Model>(ov::OutputVector{std::make_shared<ov::op::v0::Relu>(pair(then_a, then_b)[1])},
                                    ov::ParameterVector{then_a, then_b});
    auto else_a = param(shape);
    auto else_b = param(shape);
    auto else_body = std::make_shared<ov::Model>(
        ov::OutputVector{std::make_shared<ov::op::v0::Relu>(std::make_shared<ov::op::v1::Subtract>(else_a, else_b))},
        ov::ParameterVector{else_a, else_b});
    auto if_op = std::make_shared<ov::op::v8::If>(cond);
    if_op->set_then_body(then_body);
    if_op->set_else_body(else_body);
    if_op->set_input(a, then_a, else_a);
    if_op->set_input(b, then_b, else_b);
    auto result = if_op->set_output(then_body->get_results()[0], else_body->get_results()[0]);
    return std::make_shared<ov::Model>(ov::OutputVector{result}, ov::ParameterVector{cond, a, b});
}

std::vector<float> infer_if_model(ov::CompiledModel& compiled) {
    auto request = compiled.create_infer_request();
    ov::Tensor cond(ov::element::boolean, ov::Shape{1});
    cond.data<char>()[0] = 1;
    request.set_input_tensor(0, cond);
    for (size_t i = 1; i < 3; ++i) {
        ov::Tensor t(ov::element::f32, ov::Shape{1, 4, 8, 8});
        const auto data = random_data(t.get_size(), static_cast<unsigned>(i));
        std::copy(data.begin(), data.end(), t.data<float>());
        request.set_input_tensor(i, t);
    }
    request.infer();
    const auto out = request.get_output_tensor(0);
    return std::vector<float>(out.data<float>(), out.data<float>() + out.get_size());
}

}  // namespace

TEST_F(PairExtensionGpu, TwoInputsTwoOutputs) {
    expect_same_as_reference(basic_topology());
}

TEST_F(PairExtensionGpu, TwoStagesWithEqualSanitizedNames) {
    expect_same_as_reference(basic_topology(), "ExtPair2");
}

// One dependency connected to two inputs of the operation must not create the same reorder twice
TEST_F(PairExtensionGpu, SameDependencyOnTwoInputs) {
    expect_same_as_reference(same_dependency_topology());
}

TEST_F(PairExtensionGpu, FirstOutputFeedsPaddedConvolution) {
    expect_same_as_reference(output_to_convolution_topology(0));
}

// The reorder that removes the padding must read the output port the convolution is connected to
TEST_F(PairExtensionGpu, SecondOutputFeedsPaddedConvolution) {
    expect_same_as_reference(output_to_convolution_topology(1));
}

// The test kernels support f32 only: query_model converts the model to the default inference precision (f16)
TEST_F(PairExtensionGpu, QueryModelOfIfWithSecondOutputConsumer) {
    auto model = make_if_model(extension_pair(*m_core));
    const auto supported = m_core->query_model(model, "GPU", {ov::hint::inference_precision(ov::element::f32)});
    for (const auto& op : model->get_ordered_ops()) {
        if (ov::is_type<ov::op::v8::If>(op)) {
            EXPECT_EQ(supported.count(op->get_friendly_name()), 1u);
        }
    }
}

// The body of an If is imported with the configuration of the outer program: the kernel provider is found
TEST_F(PairExtensionGpu, IfBodyModelCacheRoundTrip) {
    TempDir cache;
    const ov::AnyMap cfg{ov::cache_dir(cache.path().string()), ov::hint::inference_precision(ov::element::f32)};
    auto model = make_if_model(extension_pair(*m_core));
    std::vector<float> first;
    {
        auto compiled = m_core->compile_model(model, "GPU", cfg);
        EXPECT_FALSE(compiled.get_property(ov::loaded_from_cache));
        first = infer_if_model(compiled);
    }
    auto compiled = m_core->compile_model(model, "GPU", cfg);
    EXPECT_TRUE(compiled.get_property(ov::loaded_from_cache));
    const auto second = infer_if_model(compiled);
    ASSERT_EQ(first.size(), second.size());
    for (size_t i = 0; i < first.size(); ++i) {
        ASSERT_NEAR(first[i], second[i], 1e-5f) << "index " << i;
    }
}

// The provider captures attributes of the types std::vector<std::string> and std::vector<double>: they have to
// survive the export / import of the compiled model (the provider verifies them on every execution).
TEST_F(PairExtensionGpu, ModelCacheRoundTrip) {
    TempDir cache;
    const ov::AnyMap cfg{ov::cache_dir(cache.path().string()), ov::hint::inference_precision(ov::element::f32)};
    auto model = basic_topology()(extension_pair(*m_core));
    {
        auto compiled = m_core->compile_model(model, "GPU", cfg);
        EXPECT_FALSE(compiled.get_property(ov::loaded_from_cache));
        EXPECT_NO_THROW(infer(compiled));
    }
    auto compiled = m_core->compile_model(model, "GPU", cfg);
    EXPECT_TRUE(compiled.get_property(ov::loaded_from_cache));
    EXPECT_NO_THROW(infer(compiled));
}

//
// ov::create_op attribute handling (no GPU required)
//

namespace {

// Reads attributes through the accessor types: integers as int64_t, element types as strings.
class AttributeReader : public ov::AttributeVisitor {
public:
    void on_adapter(const std::string&, ov::ValueAccessor<void>&) override {}
    void on_adapter(const std::string& name, ov::ValueAccessor<int64_t>& adapter) override {
        integers[name] = adapter.get();
    }
    void on_adapter(const std::string& name, ov::ValueAccessor<std::string>& adapter) override {
        strings[name] = adapter.get();
    }
    void on_adapter(const std::string& name, ov::ValueAccessor<std::vector<int64_t>>& adapter) override {
        vectors[name] = adapter.get();
    }
    std::map<std::string, int64_t> integers;
    std::map<std::string, std::string> strings;
    std::map<std::string, std::vector<int64_t>> vectors;
};

class CreateOpAttributes : public ::testing::Test {
protected:
    CreateOpAttributes() : m_discovery(disable_discovery()) {
        m_core.add_extension(mock_library("pair"));
    }

    ov::OutputVector create(const ov::AnyMap& attributes) {
        return ov::create_op(m_core, "ExtPair", "test", {param({1, 2}), param({1, 2})}, attributes);
    }

    AttributeReader read(const ov::AnyMap& attributes) {
        AttributeReader reader;
        create(attributes)[0].get_node_shared_ptr()->visit_attributes(reader);
        return reader;
    }

    EnvGuard m_discovery;
    ov::Core m_core;
};

}  // namespace

TEST_F(CreateOpAttributes, ElementTypeAsTypeOrString) {
    EXPECT_EQ(read({{"dtype", ov::element::f16}}).strings["dtype"], "f16");
    EXPECT_EQ(read({{"dtype", std::string("i32")}}).strings["dtype"], "i32");
}

TEST_F(CreateOpAttributes, IntegersAreCheckedAgainstTheAttributeType) {
    EXPECT_EQ(read({{"u32", int64_t(5)}}).integers["u32"], 5);
    EXPECT_EQ(read({{"u32", uint32_t(7)}}).integers["u32"], 7);
    EXPECT_EQ(read({{"u32", int64_t(4294967295)}}).integers["u32"], 4294967295);
    EXPECT_THROW(create({{"u32", int64_t(-1)}}), ov::Exception);
    EXPECT_THROW(create({{"u32", int64_t(4294967296)}}), ov::Exception);
    EXPECT_EQ(read({{"count", int64_t(3)}}).integers["count"], 3);
    EXPECT_THROW(create({{"count", int64_t(-1)}}), ov::Exception);
}

TEST_F(CreateOpAttributes, ShapeRejectsNegativeDimensions) {
    EXPECT_EQ(read({{"shape", std::vector<int64_t>{2, 3}}}).vectors["shape"], (std::vector<int64_t>{2, 3}));
    EXPECT_EQ(read({{"shape", ov::Shape{4, 5}}}).vectors["shape"], (std::vector<int64_t>{4, 5}));
    EXPECT_THROW(create({{"shape", std::vector<int64_t>{2, -1}}}), ov::Exception);
}
