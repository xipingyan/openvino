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

    EXPECT_EQ(kernels.providers.size(), 1u);
    EXPECT_EQ(kernels.providers.count("ExtScaleAdd"), 1u);
    EXPECT_EQ(kernels.provider_ids, (std::set<std::string>{"ExtScaleAdd@ve1"}));

    EXPECT_EQ(passes.passes.size(), 2u);
    EXPECT_EQ(passes.passes.at("ov_ext.FuseScaleAdd"), GpuPassStage::PRE_GPU_TRANSFORMATIONS);
    EXPECT_EQ(passes.passes.at("ov_ext.FuseScaleAddRelu"), GpuPassStage::POST_GPU_TRANSFORMATIONS);
}

// Every binder interface version the extension supports gives the binder; versions above the SPI give nothing.
TEST(SpiBinding, BinderIsReturnedForEverySupportedVersion) {
    ov::op::extension::gpu::GpuRuntimeKernelExtension ext;
    for (uint32_t version = 1; version <= kGpuExtensionBinderV1Version; ++version) {
        EXPECT_NE(ext.query_interface(kGpuExtensionBinderV1Id, version), nullptr) << "version " << version;
    }
    EXPECT_EQ(ext.query_interface(kGpuExtensionBinderV1Id, 0), nullptr);
}

#if OV_GPU_EXTENSION_SPI_VERSION >= 2
// N-1 (SPI 1) has no content_id(): this part of the adapter layer exists for the SPI of master only.
TEST(SpiBinding, ContentIdIsStableAndNotEmpty) {
    ov::op::extension::gpu::GpuRuntimeKernelExtension first;
    ov::op::extension::gpu::GpuRuntimeKernelExtension second;
    const auto id = query_binder(first)->content_id();
    EXPECT_FALSE(id.empty());
    EXPECT_EQ(id, query_binder(second)->content_id());
}
#endif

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
