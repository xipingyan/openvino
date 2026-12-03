// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// A runtime extension kernel (external_op) reads its inputs and writes its outputs as dense arrays. The graph passes
// must not hand it padded inputs (padding requested by neighbouring OpenCL convolutions, in-place crop views) and must
// not merge padding into its outputs. The tests use an in-process kernel provider and force OpenCL convolutions, so
// that the padding paths are reached on every device.

#include <numeric>

#include "convolution_inst.h"
#include "crop_inst.h"
#include "data_inst.h"
#include "external_op_inst.h"
#include "intel_gpu/graph/network.hpp"
#include "intel_gpu/primitives/activation.hpp"
#include "intel_gpu/primitives/convolution.hpp"
#include "intel_gpu/primitives/crop.hpp"
#include "intel_gpu/primitives/external_op.hpp"
#include "intel_gpu/primitives/input_layout.hpp"
#include "intel_gpu/runtime/extension_registry.hpp"
#include "intel_gpu/runtime/internal_properties.hpp"
#include "openvino/runtime/extension/gpu_extension_api.hpp"
#include "openvino/runtime/extension/kernel_provider_extension.hpp"
#include "random_generator.hpp"
#include "test_utils.h"

using namespace cldnn;
using namespace ::tests;

namespace {

using namespace ov::intel_gpu::ext;

constexpr const char* kProviderId = "DenseIoCopy@test";

// out = in, one stage, dense f32 tensors
class CopyProvider final : public IGpuKernelProvider {
public:
    std::string provider_id() const override {
        return kProviderId;
    }
    std::string content_hash() const override {
        return "dense-io-test-1";
    }
    ov::AnyMap capture_attrs(const ov::Node&) const override {
        return {};
    }
    bool validate(const NodeView& view) const override {
        return view.inputs.size() == 1 && view.inputs[0].type == ov::element::f32;
    }
    std::vector<TensorDesc> infer_outputs(const NodeView& view) const override {
        return {view.inputs.at(0)};
    }
    std::vector<StageSpec> make_stages(const NodeView&) const override {
        StageSpec stage;
        stage.name = "copy";
        stage.language = KernelLanguage::OCL;
        stage.source = "__kernel void KERNEL_NAME(const __global float* restrict x, __global float* restrict y, uint n) {\n"
                       "    const uint i = get_global_id(0);\n"
                       "    if (i < n) {\n"
                       "        y[i] = x[i];\n"
                       "    }\n"
                       "}\n";
        stage.args = {{ArgKind::INPUT, 0}, {ArgKind::OUTPUT, 0}, {ArgKind::SCALAR, 0}};
        return {stage};
    }
    void dispatch(uint32_t, const RuntimeView& view, DispatchSpec& out) const override {
        const auto& dims = view.outputs.at(0).dims;
        const size_t n = std::accumulate(dims.begin(), dims.end(), size_t{1}, [](size_t a, int64_t d) {
            return a * static_cast<size_t>(d);
        });
        out.lws = {64, 1, 1};
        out.gws = {(n + 63) / 64 * 64, 1, 1};
        out.scalars = {Scalar::make_u32(static_cast<uint32_t>(n))};
    }
};

class TestBinder final : public IGpuExtensionBinder_v1 {
public:
    bool bind_kernels(IGpuKernelRegistry& registry) const override {
        return registry.register_provider(ov::DiscreteTypeInfo{"DenseIoCopy", "test"}, std::make_shared<CopyProvider>());
    }
    bool bind_passes(IGpuPassRegistry&) const override {
        return true;
    }
};

class TestExtension final : public ov::KernelProviderExtension {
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
    TestBinder m_binder;
};

// With `has_conv`, the topology contains a convolution with id "conv" that is forced to the OpenCL implementation.
ExecutionConfig make_config(engine& engine, bool has_conv = true) {
    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::optimize_data(true));
    if (has_conv) {
        config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{{"conv", {format::bfyx, "", impl_types::ocl}}}));
    }
    config.set_extension_registry(ov::intel_gpu::GpuExtensionRegistry::create({std::make_shared<TestExtension>()}));
    return config;
}

external_op copy_op(const primitive_id& id, const input_info& input) {
    return external_op(id, {input}, kProviderId, {}, 1, {data_types::f32}, {});
}

std::vector<float> read(const memory::ptr& mem) {
    mem_lock<float, mem_lock_type::read> lock(mem, get_test_stream());
    return {lock.begin(), lock.end()};
}

}  // namespace

// The producer of the extension kernel is shared with a padded OpenCL convolution: the kernel must get a dense copy.
TEST(external_op_dense_io, padded_producer_is_not_fed_to_the_kernel) {
    tests::random_generator rg(GET_SUITE_NAME);
    auto& engine = get_test_engine();
    const layout in_layout{{1, 4, 8, 8}, data_types::f32, format::bfyx};
    auto input = engine.allocate_memory(in_layout);
    set_values(input, rg.generate_random_1d<float>(in_layout.count(), -1, 1));
    auto weights = engine.allocate_memory({{4, 4, 3, 3}, data_types::f32, format::bfyx});
    set_values(weights, rg.generate_random_1d<float>(4 * 4 * 9, -1, 1));

    topology topology;
    topology.add(input_layout("input", in_layout));
    topology.add(data("weights", weights));
    topology.add(activation("producer", input_info("input"), activation_func::relu));
    topology.add(convolution("conv", input_info("producer"), "weights", "", 1, {1, 1}, {1, 1}, {1, 1}, {1, 1}, false));
    topology.add(copy_op("ext", input_info("producer")));

    network network(engine, topology, make_config(engine));
    network.set_input_data("input", input);
    auto outputs = network.execute();

    const auto& ext = network.get_program()->get_node("ext");
    EXPECT_FALSE(ext.get_input_layout(0).data_padding);
    EXPECT_FALSE(ext.get_output_layout(0).data_padding);

    const auto in_values = read(input);
    const auto out_values = read(outputs.at("ext").get_memory());
    ASSERT_EQ(out_values.size(), in_values.size());
    for (size_t i = 0; i < in_values.size(); ++i) {
        ASSERT_FLOAT_EQ(out_values[i], std::max(in_values[i], 0.0f)) << "index " << i;
    }
}

// A padded OpenCL convolution consumes the output of the extension kernel: the padding must not be merged into it.
TEST(external_op_dense_io, padding_is_not_merged_into_the_kernel_output) {
    tests::random_generator rg(GET_SUITE_NAME);
    auto& engine = get_test_engine();
    const layout in_layout{{1, 4, 8, 8}, data_types::f32, format::bfyx};
    auto input = engine.allocate_memory(in_layout);
    set_values(input, rg.generate_random_1d<float>(in_layout.count(), -1, 1));
    auto weights = engine.allocate_memory({{4, 4, 3, 3}, data_types::f32, format::bfyx});
    set_values(weights, rg.generate_random_1d<float>(4 * 4 * 9, -1, 1));

    topology topology;
    topology.add(input_layout("input", in_layout));
    topology.add(data("weights", weights));
    topology.add(copy_op("ext", input_info("input")));
    topology.add(convolution("conv", input_info("ext"), "weights", "", 1, {1, 1}, {1, 1}, {1, 1}, {1, 1}, false));
    topology.add(activation("tap", input_info("ext"), activation_func::relu));

    network network(engine, topology, make_config(engine));
    network.set_input_data("input", input);
    auto outputs = network.execute();

    const auto& ext = network.get_program()->get_node("ext");
    EXPECT_FALSE(ext.get_output_layout(0).data_padding);
    EXPECT_NE(network.get_program()->get_node("conv").get_dependency(0).id(), "ext");

    const auto in_values = read(input);
    const auto tap_values = read(outputs.at("tap").get_memory());
    ASSERT_EQ(tap_values.size(), in_values.size());
    for (size_t i = 0; i < in_values.size(); ++i) {
        ASSERT_FLOAT_EQ(tap_values[i], std::max(in_values[i], 0.0f)) << "index " << i;
    }
}

// A feature slice that would be an in-place view (padded) must be copied before it is passed to the kernel.
TEST(external_op_dense_io, crop_feeding_the_kernel_is_not_in_place) {
    tests::random_generator rg(GET_SUITE_NAME);
    auto& engine = get_test_engine();
    const layout in_layout{{1, 6, 4, 4}, data_types::f32, format::bfyx};
    auto input = engine.allocate_memory(in_layout);
    set_values(input, rg.generate_random_1d<float>(in_layout.count(), -1, 1));

    topology topology;
    topology.add(input_layout("input", in_layout));
    topology.add(crop("crop", input_info("input"), tensor{1, 3, 4, 4}, tensor{0, 3, 0, 0}));
    topology.add(copy_op("ext", input_info("crop")));

    network network(engine, topology, make_config(engine, false));
    network.set_input_data("input", input);
    auto outputs = network.execute();

    EXPECT_FALSE(network.get_program()->get_node("crop").can_be_optimized());
    const auto in_values = read(input);
    const auto out_values = read(outputs.at("ext").get_memory());
    ASSERT_EQ(out_values.size(), 3u * 16u);
    for (size_t i = 0; i < out_values.size(); ++i) {
        ASSERT_FLOAT_EQ(out_values[i], in_values[3 * 16 + i]) << "index " << i;
    }
}

// A runtime extension that cannot be bound (here: the same extension is registered twice) must not make the registry
// creation fail: compilations that do not use extensions stay unaffected, the error is kept for those that do.
TEST(extension_registry, binding_failure_is_recorded_and_not_thrown) {
    ov::intel_gpu::GpuExtensionRegistry::Ptr registry;
    ASSERT_NO_THROW(registry = ov::intel_gpu::GpuExtensionRegistry::create({std::make_shared<TestExtension>(), std::make_shared<TestExtension>()}));
    ASSERT_NE(registry, nullptr);
    EXPECT_FALSE(registry->errors().empty());
    EXPECT_NE(registry->find_provider(std::string(kProviderId)), nullptr);

    const auto healthy = ov::intel_gpu::GpuExtensionRegistry::create({std::make_shared<TestExtension>()});
    ASSERT_NE(healthy, nullptr);
    EXPECT_TRUE(healthy->errors().empty());
}
