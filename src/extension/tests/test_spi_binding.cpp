// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// SPI binding of the GPU adapter layer. This file is compiled twice: against the SPI of this OpenVINO tree
// (ov_runtime_extension_unit_tests) and against the frozen SPI of the previous release (N-1,
// ov_runtime_extension_prev_spi_tests, see mocks/sdk_prev/README.md). Both must give the same result. The mock host
// below is what the GPU plugin does: ask for each capability interface by id, then bind kernels and passes.

#include <gtest/gtest.h>

#include <map>
#include <set>

#include "embedded_kernels.hpp"
#include "gpu/binder/gpu_runtime_kernel_extension.hpp"
#include "openvino/extension/dev/ops/ve1/ext_scale_add.hpp"
#include "openvino/runtime/extension/gpu_extension_api.hpp"

namespace {

using namespace ov::intel_gpu::ext;

#if OV_GPU_EXTENSION_SPI_VERSION >= 1

class MockKernelRegistry final : public IGpuKernelRegistry {
public:
    bool register_provider(const ov::DiscreteTypeInfo& op_type,
                           std::shared_ptr<const IGpuKernelProvider> provider,
                           std::string& error) override {
        if (!provider) {
            error = "null provider";
            return false;
        }
        if (providers.count(op_type.name)) {
            error = std::string("operation type '") + op_type.name + "' is registered twice";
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
    bool register_pass(GpuPassDescriptor desc, std::string& error) override {
        if (!desc.register_fn) {
            error = "pass '" + desc.name + "' has no register function";
            return false;
        }
        if (passes.count(desc.name)) {
            error = "pass '" + desc.name + "' is registered twice";
            return false;
        }
        passes.emplace(desc.name, desc.stage);
        return true;
    }
    std::map<std::string, GpuPassStage> passes;
};

const IGpuKernelBinder_v1* query_kernel_binder(const ov::KernelProviderExtension& ext) {
    return static_cast<const IGpuKernelBinder_v1*>(ext.query_interface(kGpuKernelBinderV1Id));
}

const IGpuPassBinder_v1* query_pass_binder(const ov::KernelProviderExtension& ext) {
    return static_cast<const IGpuPassBinder_v1*>(ext.query_interface(kGpuPassBinderV1Id));
}

#else

// N-1 (SPI 0) binder id: the interface the previous release exports and whose layout is not compatible with SPI 1.
constexpr const char* kGpuExtensionBinderV0Id = "IGpuExtensionBinder_v1";

#endif

}  // namespace

#if OV_GPU_EXTENSION_SPI_VERSION >= 1

TEST(SpiBinding, SpiVersionIsDefined) {
    EXPECT_GE(OV_GPU_EXTENSION_SPI_VERSION, 1);
}

TEST(SpiBinding, TargetDeviceAndInterface) {
    ov::op::extension::gpu::GpuRuntimeKernelExtension ext;
    EXPECT_STREQ(ext.get_target_device(), "GPU");
    EXPECT_NE(query_kernel_binder(ext), nullptr);
    EXPECT_NE(query_pass_binder(ext), nullptr);
    EXPECT_EQ(ext.query_interface("IGpuKernelBinder_unknown"), nullptr);
    EXPECT_EQ(ext.query_interface(nullptr), nullptr);
}

TEST(SpiBinding, BindsExpectedProvidersAndPasses) {
    ov::op::extension::gpu::GpuRuntimeKernelExtension ext;
    const auto* kernel_binder = query_kernel_binder(ext);
    const auto* pass_binder = query_pass_binder(ext);
    ASSERT_NE(kernel_binder, nullptr);
    ASSERT_NE(pass_binder, nullptr);

    MockKernelRegistry kernels;
    MockPassRegistry passes;
    std::string error;
    EXPECT_TRUE(kernel_binder->bind_kernels(kernels, error)) << error;
    EXPECT_TRUE(pass_binder->bind_passes(passes, error)) << error;

    EXPECT_EQ(kernels.providers.size(), 1u);
    EXPECT_EQ(kernels.providers.count("ExtScaleAdd"), 1u);
    EXPECT_EQ(kernels.provider_ids, (std::set<std::string>{"ExtScaleAdd@ve1"}));

    EXPECT_EQ(passes.passes.size(), 2u);
    EXPECT_EQ(passes.passes.at("ov_ext.FuseScaleAdd"), GpuPassStage::PRE_GPU_TRANSFORMATIONS);
    EXPECT_EQ(passes.passes.at("ov_ext.FuseScaleAddRelu"), GpuPassStage::PRE_GPU_TRANSFORMATIONS);
    EXPECT_STRNE(pass_binder->content_hash(), "");
}

// The pass content hash covers the pass sources: it is the hash of every source of the extension.
TEST(SpiBinding, PassContentHashIsTheSourcesHash) {
    ov::op::extension::gpu::GpuRuntimeKernelExtension ext;
    const auto* pass_binder = query_pass_binder(ext);
    ASSERT_NE(pass_binder, nullptr);
    EXPECT_STREQ(pass_binder->content_hash(), ov::op::extension::gpu::kernels::sources_hash);
}

// Binding the same binder twice into one registry is a duplicate registration for both SPIs.
TEST(SpiBinding, SecondBindingIntoTheSameRegistryFails) {
    ov::op::extension::gpu::GpuRuntimeKernelExtension ext;
    const auto* kernel_binder = query_kernel_binder(ext);
    const auto* pass_binder = query_pass_binder(ext);
    ASSERT_NE(kernel_binder, nullptr);
    ASSERT_NE(pass_binder, nullptr);
    MockKernelRegistry kernels;
    MockPassRegistry passes;
    std::string error;
    EXPECT_TRUE(kernel_binder->bind_kernels(kernels, error)) << error;
    EXPECT_TRUE(pass_binder->bind_passes(passes, error)) << error;
    error.clear();
    EXPECT_FALSE(kernel_binder->bind_kernels(kernels, error));
    EXPECT_FALSE(error.empty());
    error.clear();
    EXPECT_FALSE(pass_binder->bind_passes(passes, error));
    EXPECT_FALSE(error.empty());
}

#else

TEST(SpiBinding, PreviousReleaseSpiOffersNoGpuCapability) {
    ov::op::extension::gpu::GpuRuntimeKernelExtension ext;
    EXPECT_STREQ(ext.get_target_device(), "GPU");
    // N-1 SPI: the binder interface and the plugin passes do not exist. The extension reports no capability instead of
    // exposing structs whose layout the plugin of the previous release would misread.
    EXPECT_EQ(ext.query_interface(kGpuExtensionBinderV0Id, 1u), nullptr);
    EXPECT_EQ(ext.query_interface("IGpuKernelBinder_v1", 1u), nullptr);
    EXPECT_EQ(ext.query_interface("IGpuPassBinder_v1", 1u), nullptr);
    EXPECT_EQ(ext.query_interface(nullptr, 1u), nullptr);
}

#endif
