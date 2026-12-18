// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// ArgKind::INOUT: an input of a runtime extension kernel that the kernel also writes in place. The plugin records the
// INOUT inputs in the external_op primitive, fails the compilation when the write could not reach the caller's tensor
// or would be unordered against other readers, and rejects at inference time a tensor that the plugin would copy into a
// separate device buffer (the in-place write would be lost).

#include <gtest/gtest.h>

#include <filesystem>
#include <sstream>

#include "intel_gpu/graph/serialization/binary_buffer.hpp"
#include "intel_gpu/primitives/external_op.hpp"
#include "intel_gpu/runtime/device_query.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/assign.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/op.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/read_value.hpp"
#include "openvino/op/relu.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/util/variable.hpp"
#include "openvino/runtime/core.hpp"
#include "openvino/runtime/extension/gpu_extension_api.hpp"
#include "openvino/runtime/extension/kernel_provider_extension.hpp"
#include "openvino/runtime/intel_gpu/properties.hpp"
#include "test_utils.h"

using namespace cldnn;
using namespace ::tests;

// The operation is declared outside of an anonymous namespace: OPENVINO_OP needs external linkage.
namespace inout_test {

// out = x + cache; cache += 1 (the cache is written in place)
class InoutTestOp : public ov::op::Op {
public:
    OPENVINO_OP("InoutTestOp", "test");

    InoutTestOp() = default;
    InoutTestOp(const ov::Output<ov::Node>& x, const ov::Output<ov::Node>& cache) : Op({x, cache}) {
        constructor_validate_and_infer_types();
    }
    void validate_and_infer_types() override {
        set_output_type(0, get_input_element_type(0), get_input_partial_shape(0));
    }
    std::shared_ptr<ov::Node> clone_with_new_inputs(const ov::OutputVector& args) const override {
        return std::make_shared<InoutTestOp>(args.at(0), args.at(1));
    }
    bool visit_attributes(ov::AttributeVisitor&) override {
        return true;
    }
};

}  // namespace inout_test

namespace {

using namespace ov::intel_gpu::ext;
using inout_test::InoutTestOp;

constexpr size_t kN = 16;

/// The device of the test engine (--device_suffix) for tests that compile through ov::Core.
std::string test_device_name() {
    const int id = cldnn::device_query::device_id;
    return id >= 0 ? "GPU." + std::to_string(id) : "GPU";
}

class InoutProvider final : public IGpuKernelProvider {
public:
    std::string provider_id() const override {
        return "InoutTest@test";
    }
    std::string content_hash() const override {
        return "inout-test-1";
    }
    bool validate(const NodeView& view) const override {
        return view.inputs.size() == 2 && view.inputs[0].type == ov::element::f32 && view.inputs[1].type == ov::element::f32;
    }
    std::vector<TensorDesc> infer_outputs(const NodeView& view) const override {
        return {view.inputs.at(0)};
    }
    std::vector<StageSpec> make_stages(const NodeView&) const override {
        StageSpec stage;
        stage.name = "update";
        stage.language = KernelLanguage::OCL;
        stage.source = "__kernel void KERNEL_NAME(const __global float* restrict x, __global float* restrict cache, __global float* restrict y, uint n) {\n"
                       "    const uint i = get_global_id(0);\n"
                       "    if (i < n) {\n"
                       "        y[i] = x[i] + cache[i];\n"
                       "        cache[i] = cache[i] + 1.0f;\n"
                       "    }\n"
                       "}\n";
        stage.args = {{ArgKind::INPUT, 0}, {ArgKind::INOUT, 1}, {ArgKind::OUTPUT, 0}, {ArgKind::SCALAR, 0}};
        return {stage};
    }
    void dispatch(uint32_t, const RuntimeView& view, DispatchSpec& out) const override {
        const size_t n = view.outputs.at(0).element_count();
        out.lws = {16, 1, 1};
        out.gws = {(n + 15) / 16 * 16, 1, 1};
        out.scalars = {Scalar::make_u32(static_cast<uint32_t>(n))};
    }
};

class InoutBinder final : public IGpuExtensionBinder_v1 {
public:
    bool bind_kernels(IGpuKernelRegistry& registry) const override {
        return registry.register_provider(ov::DiscreteTypeInfo{"InoutTestOp", "test"}, std::make_shared<InoutProvider>());
    }
    bool bind_passes(IGpuPassRegistry&) const override {
        return true;
    }
};

class InoutExtension final : public ov::KernelProviderExtension {
public:
    const char* get_target_device() const noexcept override {
        return "GPU";
    }
    const void* query_interface(const char* interface_id, uint32_t version) const noexcept override {
        if (interface_id && std::string(interface_id) == kGpuExtensionBinderV1Id && version == kGpuExtensionBinderV1Version) {
            return static_cast<const IGpuExtensionBinder_v1*>(&m_binder);
        }
        return nullptr;
    }

private:
    InoutBinder m_binder;
};

enum class Cache {
    PARAMETER,             // the cache is a Parameter
    CONVERTED_PARAMETER,   // f16 Parameter -> Convert -> cache
    RELU_OF_PARAMETER,     // Parameter -> Relu -> cache
    SIBLING_NOT_ANCESTOR,  // the Parameter is also read by an operation that is not an ancestor of the writer
    SIBLING_ANCESTOR,      // the Parameter is also read by an ancestor of the writer
    READ_VALUE,            // the cache is the output of a ReadValue
};

std::shared_ptr<ov::op::v0::Parameter> make_param(ov::element::Type type, const std::string& name) {
    auto p = std::make_shared<ov::op::v0::Parameter>(type, ov::Shape{1, kN});
    p->set_friendly_name(name);
    p->output(0).set_names({name});
    return p;
}

std::shared_ptr<ov::Model> make_model(Cache kind) {
    auto x = make_param(ov::element::f32, "x");
    ov::ParameterVector params{x};
    ov::SinkVector sinks;
    std::shared_ptr<ov::Node> cache;
    ov::ResultVector results;
    std::shared_ptr<ov::Node> x_input = x;

    switch (kind) {
    case Cache::PARAMETER: {
        auto p = make_param(ov::element::f32, "cache");
        params.push_back(p);
        cache = p;
        break;
    }
    case Cache::CONVERTED_PARAMETER: {
        auto p = make_param(ov::element::f16, "cache");
        params.push_back(p);
        cache = std::make_shared<ov::op::v0::Convert>(p, ov::element::f32);
        break;
    }
    case Cache::RELU_OF_PARAMETER: {
        auto p = make_param(ov::element::f32, "cache");
        params.push_back(p);
        cache = std::make_shared<ov::op::v0::Relu>(p);
        break;
    }
    case Cache::SIBLING_NOT_ANCESTOR: {
        auto p = make_param(ov::element::f32, "cache");
        params.push_back(p);
        cache = p;
        results.push_back(std::make_shared<ov::op::v0::Result>(std::make_shared<ov::op::v0::Relu>(p)));
        break;
    }
    case Cache::SIBLING_ANCESTOR: {
        auto p = make_param(ov::element::f32, "cache");
        params.push_back(p);
        cache = p;
        x_input = std::make_shared<ov::op::v1::Add>(x, std::make_shared<ov::op::v0::Relu>(p));
        break;
    }
    case Cache::READ_VALUE: {
        auto variable = std::make_shared<ov::op::util::Variable>(ov::op::util::VariableInfo{ov::Shape{1, kN}, ov::element::f32, "cache"});
        auto init = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1, kN}, std::vector<float>(kN, 0.0f));
        cache = std::make_shared<ov::op::v6::ReadValue>(init, variable);
        auto op = std::make_shared<InoutTestOp>(x_input, cache);
        sinks.push_back(std::make_shared<ov::op::v6::Assign>(op, variable));
        results.push_back(std::make_shared<ov::op::v0::Result>(op));
        return std::make_shared<ov::Model>(results, sinks, params);
    }
    }

    auto op = std::make_shared<InoutTestOp>(x_input, cache);
    results.push_back(std::make_shared<ov::op::v0::Result>(op));
    return std::make_shared<ov::Model>(results, params);
}

ov::AnyMap f32_config() {
    return {ov::hint::inference_precision(ov::element::f32)};
}

class ExternalOpInout : public ::testing::Test {
protected:
    void SetUp() override {
        m_core.add_extension(std::make_shared<InoutExtension>());
    }

    ov::Core m_core;
};

// The error that a violated INOUT rule gives: names the operation and the input.
void expect_inout_error(ov::Core& core, const std::shared_ptr<ov::Model>& model, const std::string& what) {
    try {
        core.compile_model(model, test_device_name(), f32_config());
        ADD_FAILURE() << "compile_model unexpectedly succeeded, expected an error about " << what;
    } catch (const ov::Exception& e) {
        const std::string message = e.what();
        EXPECT_NE(message.find("written in place"), std::string::npos) << message;
        EXPECT_NE(message.find("input 1"), std::string::npos) << message;
        EXPECT_NE(message.find(what), std::string::npos) << message;
    }
}

}  // namespace

// (i) The INOUT inputs are part of the primitive: they take part in hash and comparison and survive serialization.
TEST(external_op_inout_primitive, inout_inputs_take_part_in_hash_compare_and_serialization) {
    const std::vector<input_info> inputs = {input_info("x"), input_info("cache")};
    const external_op plain("ext", inputs, "InoutTest@test", {}, 1, {data_types::f32}, {});
    const external_op inout("ext", inputs, "InoutTest@test", {}, 1, {data_types::f32}, {}, {1});
    EXPECT_TRUE(plain.inout_inputs.empty());
    EXPECT_EQ(inout.inout_inputs, (std::vector<uint32_t>{1}));
    EXPECT_NE(plain.hash(), inout.hash());
    EXPECT_FALSE(plain == inout);
    EXPECT_TRUE(inout == external_op("ext", inputs, "InoutTest@test", {}, 1, {data_types::f32}, {}, {1}));

    auto& engine = get_test_engine();
    std::stringstream storage;
    BinaryOutputBuffer ob(storage);
    inout.save(ob);
    BinaryInputBuffer ib(storage, engine);
    external_op loaded;
    loaded.load(ib);
    EXPECT_EQ(loaded.inout_inputs, (std::vector<uint32_t>{1}));
    EXPECT_EQ(loaded.hash(), inout.hash());
    EXPECT_TRUE(loaded == inout);
}

// (ii) The compliant graph compiles and the kernel's write reaches the caller's device tensor.
TEST_F(ExternalOpInout, compliant_graph_writes_the_callers_device_tensor) {
    auto compiled = m_core.compile_model(make_model(Cache::PARAMETER), test_device_name(), f32_config());
    auto request = compiled.create_infer_request();

    std::vector<float> x(kN), cache0(kN);
    for (size_t i = 0; i < kN; ++i) {
        x[i] = static_cast<float>(i);
        cache0[i] = 10.0f + static_cast<float>(i);
    }
    ov::Tensor x_host(ov::element::f32, ov::Shape{1, kN}, x.data());
    ov::Tensor cache_host(ov::element::f32, ov::Shape{1, kN}, cache0.data());
    auto cache_dev = compiled.get_context().create_tensor(ov::element::f32, ov::Shape{1, kN});
    cache_dev.copy_from(cache_host);
    request.set_input_tensor(0, x_host);
    request.set_input_tensor(1, cache_dev);

    for (size_t step = 0; step < 2; ++step) {
        request.infer();
        const auto* out = request.get_output_tensor(0).data<const float>();
        for (size_t i = 0; i < kN; ++i) {
            ASSERT_FLOAT_EQ(out[i], x[i] + cache0[i] + static_cast<float>(step)) << "step " << step << " index " << i;
        }
    }
    ov::Tensor cache_after(ov::element::f32, ov::Shape{1, kN});
    cache_dev.copy_to(cache_after);
    for (size_t i = 0; i < kN; ++i) {
        ASSERT_FLOAT_EQ(cache_after.data<const float>()[i], cache0[i] + 2.0f) << "index " << i;
    }
}

// (iii) A plain host tensor bound to an INOUT input is copied into a separate device buffer on every device (an integrated
// GPU too), so the in-place write would be lost: infer() rejects it. An input that is not INOUT may still be a host tensor.
TEST_F(ExternalOpInout, plain_host_tensor_on_an_inout_input_is_rejected) {
    auto compiled = m_core.compile_model(make_model(Cache::PARAMETER), test_device_name(), f32_config());
    auto request = compiled.create_infer_request();
    std::vector<float> x(kN, 1.0f), cache(kN, 2.0f);
    request.set_input_tensor(0, ov::Tensor(ov::element::f32, ov::Shape{1, kN}, x.data()));
    request.set_input_tensor(1, ov::Tensor(ov::element::f32, ov::Shape{1, kN}, cache.data()));
    try {
        request.infer();
        ADD_FAILURE() << "a plain host tensor bound to an INOUT input is accepted";
    } catch (const ov::Exception& e) {
        const std::string message = e.what();
        EXPECT_NE(message.find("cache"), std::string::npos) << message;
        EXPECT_NE(message.find("written in place"), std::string::npos) << message;
        EXPECT_NE(message.find("copied"), std::string::npos) << message;
    }
    EXPECT_EQ(cache, std::vector<float>(kN, 2.0f));
}

// (iii) A tensor the plugin uses directly is accepted: the one the infer request allocates, and a USM host tensor of the
// compiled model's context, whose memory the kernel writes (checked on the tensor the caller holds).
TEST_F(ExternalOpInout, tensors_used_directly_by_the_plugin_are_accepted) {
    auto compiled = m_core.compile_model(make_model(Cache::PARAMETER), test_device_name(), f32_config());
    {
        auto request = compiled.create_infer_request();
        request.get_input_tensor(0).data<float>()[0] = 1.0f;
        request.get_input_tensor(1).data<float>()[0] = 1.0f;
        EXPECT_NO_THROW(request.infer());
    }
    auto request = compiled.create_infer_request();
    auto context = compiled.get_context();
    auto x_usm = context.create_host_tensor(ov::element::f32, ov::Shape{1, kN});
    auto cache_usm = context.create_host_tensor(ov::element::f32, ov::Shape{1, kN});
    for (size_t i = 0; i < kN; ++i) {
        x_usm.data<float>()[i] = 1.0f;
        cache_usm.data<float>()[i] = 2.0f;
    }
    request.set_input_tensor(0, x_usm);
    request.set_input_tensor(1, cache_usm);
    ASSERT_NO_THROW(request.infer());
    EXPECT_FLOAT_EQ(request.get_output_tensor(0).data<const float>()[0], 3.0f);
    for (size_t i = 0; i < kN; ++i) {
        ASSERT_FLOAT_EQ(cache_usm.data<const float>()[i], 3.0f) << "index " << i;
    }
}

// (ii) A conversion in front of the cache makes the kernel write a temporary tensor.
TEST_F(ExternalOpInout, converted_producer_is_rejected) {
    expect_inout_error(m_core, make_model(Cache::CONVERTED_PARAMETER), "Parameter or a ReadValue");
}

// (ii) Only a Parameter or a ReadValue is the memory of the caller / of a state.
TEST_F(ExternalOpInout, non_parameter_producer_is_rejected) {
    expect_inout_error(m_core, make_model(Cache::RELU_OF_PARAMETER), "Parameter or a ReadValue");
}

// (ii) Another reader of the Parameter that is not ordered before the write would see either value.
TEST_F(ExternalOpInout, sibling_consumer_that_is_not_an_ancestor_is_rejected) {
    expect_inout_error(m_core, make_model(Cache::SIBLING_NOT_ANCESTOR), "does not run before the write");
}

// (ii) A reader that is an ancestor of the writer runs before it by its data dependency: accepted.
TEST_F(ExternalOpInout, sibling_consumer_that_is_an_ancestor_is_accepted) {
    EXPECT_NO_THROW(m_core.compile_model(make_model(Cache::SIBLING_ANCESTOR), test_device_name(), f32_config()));
}

// (ii) The output of a ReadValue is the memory of a state: accepted.
TEST_F(ExternalOpInout, read_value_producer_is_accepted) {
    EXPECT_NO_THROW(m_core.compile_model(make_model(Cache::READ_VALUE), test_device_name(), f32_config()));
}

// The INOUT inputs are part of the compiled blob: an imported model still computes and writes in place.
TEST_F(ExternalOpInout, model_cache_round_trip_keeps_the_in_place_write) {
    const auto cache_dir = std::filesystem::temp_directory_path() / "ov_gpu_external_op_inout_cache";
    std::filesystem::remove_all(cache_dir);
    auto config = f32_config();
    config.emplace(ov::cache_dir.name(), cache_dir.string());

    const auto write_once = [&](bool expect_cached) {
        auto compiled = m_core.compile_model(make_model(Cache::PARAMETER), test_device_name(), config);
        EXPECT_EQ(compiled.get_property(ov::loaded_from_cache), expect_cached);
        auto request = compiled.create_infer_request();
        std::vector<float> x(kN, 1.0f), cache0(kN, 2.0f);
        ov::Tensor x_host(ov::element::f32, ov::Shape{1, kN}, x.data());
        ov::Tensor cache_host(ov::element::f32, ov::Shape{1, kN}, cache0.data());
        auto cache_dev = compiled.get_context().create_tensor(ov::element::f32, ov::Shape{1, kN});
        cache_dev.copy_from(cache_host);
        request.set_input_tensor(0, x_host);
        request.set_input_tensor(1, cache_dev);
        request.infer();
        EXPECT_FLOAT_EQ(request.get_output_tensor(0).data<const float>()[0], 3.0f);
        ov::Tensor cache_after(ov::element::f32, ov::Shape{1, kN});
        cache_dev.copy_to(cache_after);
        EXPECT_FLOAT_EQ(cache_after.data<const float>()[0], 3.0f);
    };
    write_once(false);
    write_once(true);
    std::filesystem::remove_all(cache_dir);
}
