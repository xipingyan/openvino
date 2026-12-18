// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// SPI binding of the GPU adapter layer. This file is compiled twice: against the SPI of this OpenVINO tree
// (ov_runtime_extension_unit_tests) and against the frozen SPI of the previous release (N-1,
// ov_runtime_extension_prev_spi_tests, see mocks/sdk_prev/README.md). Both must give the same result. The mock host
// below is what the GPU plugin does: ask for the binder by interface id and version, then bind kernels and passes.

#include <gtest/gtest.h>

#include <map>
#include <set>

#include "gpu/binder/gpu_runtime_kernel_extension.hpp"
#include "openvino/extension/dev/ops/ve1/ext_scale_add.hpp"
#include "openvino/runtime/extension/gpu_extension_api.hpp"

namespace {

using namespace ov::intel_gpu::ext;

class MockKernelRegistry final : public IGpuKernelRegistry {
public:
    bool register_provider(const ov::DiscreteTypeInfo& op_type,
                           std::shared_ptr<const IGpuKernelProvider> provider) override {
        if (!provider || providers.count(op_type.name)) {
            return false;
        }
        provider_ids.insert(provider->provider_id());
        providers.emplace(op_type.name, std::move(provider));
        return true;
    }
    std::map<std::string, std::shared_ptr<const IGpuKernelProvider>> providers;
    std::set<std::string> provider_ids;
};

class MockPassRegistry final : public IGpuPassRegistry {
public:
    bool register_pass(const std::string& name, GpuPassStage stage, GpuPassRegisterFn fn) override {
        if (!fn || passes.count(name)) {
            return false;
        }
        passes.emplace(name, stage);
        return true;
    }
    std::map<std::string, GpuPassStage> passes;
};

const IGpuExtensionBinder_v1* query_binder(const ov::KernelProviderExtension& ext) {
    return static_cast<const IGpuExtensionBinder_v1*>(
        ext.query_interface(kGpuExtensionBinderV1Id, kGpuExtensionBinderV1Version));
}

}  // namespace

TEST(SpiBinding, SpiVersionIsDefined) {
    EXPECT_GE(OV_GPU_EXTENSION_SPI_VERSION, 1);
}

// ArgKind::INOUT exists from SPI version 3. The adapter layer declares an in-place written input INOUT there and INPUT
// (without the plugin protection) on the SPI of the previous release.
TEST(SpiBinding, InoutArgKindFollowsTheSpiVersion) {
#if OV_GPU_EXTENSION_SPI_VERSION >= 3
    EXPECT_EQ(ov::op::extension::gpu::inout_arg_kind(), ArgKind::INOUT);
    // Appended after the existing kinds: the values of the previous SPI do not change
    EXPECT_EQ(static_cast<int>(ArgKind::SCALAR) + 1, static_cast<int>(ArgKind::INOUT));
#else
    EXPECT_EQ(ov::op::extension::gpu::inout_arg_kind(), ArgKind::INPUT);
#endif
}

// BlockSparseAttention writes key_cache / value_cache in place in its cache write stages, and only there.
TEST(SpiBinding, BlockSparseAttentionDeclaresOnlyTheCacheWritesInout) {
    ov::op::extension::gpu::GpuRuntimeKernelExtension ext;
    const auto* binder = query_binder(ext);
    ASSERT_NE(binder, nullptr);
    MockKernelRegistry kernels;
    ASSERT_TRUE(binder->bind_kernels(kernels));
    const auto provider = kernels.providers.at("BlockSparseAttention");

    constexpr int64_t E = 64;
    NodeView view;
    view.provider_id = "BlockSparseAttention@ve1";
    view.attrs = {{"causal", false},
                  {"write_to_cache", true},
                  {"key_cache_by_channel", false},
                  {"block_size_q", int64_t{128}},
                  {"block_size_kv", int64_t{128}}};
    const TensorDesc tokens{ov::element::f16, {1, 256, 2, E}};
    view.inputs = {tokens,
                   tokens,
                   tokens,
                   tokens,
                   tokens,
                   TensorDesc{ov::element::u8, {1, 2, 2, 4}},
                   TensorDesc{ov::element::i32, {2}}};
    view.outputs = {tokens};

    const auto inout_kind = ov::op::extension::gpu::inout_arg_kind();
    size_t cache_writes = 0;
    for (const auto& stage : provider->make_stages(view)) {
        const bool is_key_write = stage.name == "cache_write_k";
        const bool is_cache_write = is_key_write || stage.name == "cache_write_v";
        cache_writes += is_cache_write ? 1 : 0;
        const uint32_t cache_idx = is_key_write ? 1 : 2;
        for (const auto& arg : stage.args) {
            if (is_cache_write && arg.kind != ArgKind::SCALAR && arg.index == cache_idx) {
                EXPECT_EQ(arg.kind, inout_kind) << stage.name;
            }
#if OV_GPU_EXTENSION_SPI_VERSION >= 3
            else {
                EXPECT_NE(arg.kind, ArgKind::INOUT) << stage.name << " argument " << arg.index;
            }
#endif
        }
    }
    EXPECT_EQ(cache_writes, 2u);
}

TEST(SpiBinding, TargetDeviceAndInterface) {
    ov::op::extension::gpu::GpuRuntimeKernelExtension ext;
    EXPECT_STREQ(ext.get_target_device(), "GPU");
    EXPECT_NE(query_binder(ext), nullptr);
    EXPECT_EQ(ext.query_interface("IGpuExtensionBinder_unknown", kGpuExtensionBinderV1Version), nullptr);
    EXPECT_EQ(ext.query_interface(kGpuExtensionBinderV1Id, kGpuExtensionBinderV1Version + 100), nullptr);
}

TEST(SpiBinding, BindsExpectedProvidersAndPasses) {
    ov::op::extension::gpu::GpuRuntimeKernelExtension ext;
    const auto* binder = query_binder(ext);
    ASSERT_NE(binder, nullptr);

    MockKernelRegistry kernels;
    MockPassRegistry passes;
    EXPECT_TRUE(binder->bind_kernels(kernels));
    EXPECT_TRUE(binder->bind_passes(passes));

    EXPECT_EQ(kernels.providers.size(), 3u);
    for (const char* op : {"ExtScaleAdd", "BlockSparseAttention", "DraftBlockMask"}) {
        EXPECT_EQ(kernels.providers.count(op), 1u) << op;
    }
    EXPECT_EQ(kernels.provider_ids,
              (std::set<std::string>{"ExtScaleAdd@ve1", "BlockSparseAttention@ve1", "DraftBlockMask@ve1"}));

    EXPECT_EQ(passes.passes.size(), 2u);
    EXPECT_EQ(passes.passes.at("ov_ext.FuseScaleAdd"), GpuPassStage::PRE_GPU_TRANSFORMATIONS);
    EXPECT_EQ(passes.passes.at("ov_ext.FuseScaleAddRelu"), GpuPassStage::POST_GPU_TRANSFORMATIONS);
}

// Binding the same binder twice into one registry is a duplicate registration for both SPIs.
TEST(SpiBinding, SecondBindingIntoTheSameRegistryFails) {
    ov::op::extension::gpu::GpuRuntimeKernelExtension ext;
    const auto* binder = query_binder(ext);
    ASSERT_NE(binder, nullptr);
    MockKernelRegistry kernels;
    MockPassRegistry passes;
    EXPECT_TRUE(binder->bind_kernels(kernels));
    EXPECT_TRUE(binder->bind_passes(passes));
    EXPECT_FALSE(binder->bind_kernels(kernels));
    EXPECT_FALSE(binder->bind_passes(passes));
}
