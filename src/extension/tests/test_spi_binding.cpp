// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// SPI binding of the GPU adapter layer. This file is compiled twice: against the SPI of this OpenVINO tree
// (ov_runtime_extension_unit_tests) and against the SPI 0 snapshot of the previous release
// (ov_runtime_extension_prev_spi_tests, see mocks/sdk_synthetic_v0/README.md). The SPI 1 binary checks:
//  - the GPU adapter layer of the library (src/extension/src/gpu/binder) answers both capability interfaces and binds
//    the providers of the ve1 operations;
//  - the sample extension (mocks/sample/sample_extension.cpp) binds one provider and two PRE passes, in that order;
//  - the only version conditional of the repository, the synthetic branch of the sample, is compiled on SPI 1.
// The SPI 0 binary has its own test, compiled only there (test_prev_spi.cpp).

#include <gtest/gtest.h>

#include <map>
#include <string>
#include <vector>

#include "openvino/core/extension.hpp"
#include "openvino/runtime/extension/gpu_extension_api.hpp"

static_assert(OV_GPU_EXTENSION_SPI_VERSION >= 1,
              "this file is the SPI 1 half; the SPI 0 test is test_prev_spi.cpp");

#include "embedded_kernels.hpp"
#include "gpu/binder/gpu_runtime_kernel_extension.hpp"

namespace {

using namespace ov::intel_gpu::ext;

// The sample extension (and its synthetic branch) lives in the anonymous namespace of
// mocks/sample/sample_extension.cpp, which this executable compiles in (sample_extension_under_test.cpp).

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
        provider_ids.push_back(provider->provider_id());
        providers.emplace(op_type.name, std::move(provider));
        return true;
    }
    std::map<std::string, std::shared_ptr<const IGpuKernelProvider>> providers;
    std::vector<std::string> provider_ids;
};

class MockPassRegistry final : public IGpuPassRegistry {
public:
    bool register_pass(GpuPassDescriptor desc, std::string& error) override {
        if (!desc.register_fn) {
            error = "pass '" + desc.name + "' has no register function";
            return false;
        }
        if (std::find(names.begin(), names.end(), desc.name) != names.end()) {
            error = "pass '" + desc.name + "' is registered twice";
            return false;
        }
        names.push_back(desc.name);
        stages.push_back(desc.stage);
        return true;
    }
    std::vector<std::string> names;  // registration order == execution order
    std::vector<GpuPassStage> stages;
};

const IGpuKernelBinder_v1* query_kernel_binder(const ov::KernelProviderExtension& ext) {
    return static_cast<const IGpuKernelBinder_v1*>(ext.query_interface(kGpuKernelBinderV1Id));
}

const IGpuPassBinder_v1* query_pass_binder(const ov::KernelProviderExtension& ext) {
    return static_cast<const IGpuPassBinder_v1*>(ext.query_interface(kGpuPassBinderV1Id));
}

/// The GPU extension object of the sample extension.
ov::KernelProviderExtension& sample_gpu_extension() {
    static const std::vector<ov::Extension::Ptr> extensions = make_sample_extensions();
    for (const auto& ext : extensions) {
        if (auto* gpu = dynamic_cast<ov::KernelProviderExtension*>(ext.get())) {
            return *gpu;
        }
    }
    OPENVINO_THROW("the sample extension provides no ov::KernelProviderExtension");
}

}  // namespace

TEST(SpiBinding, SpiVersionIsDefined) {
    EXPECT_GE(OV_GPU_EXTENSION_SPI_VERSION, 1);
}

//
// GPU adapter layer of the library (src/extension/src/gpu/binder): no version conditional. It binds the providers of
// the ve1 operations; the cache write-back declares ArgKind::INOUT directly (see the provider logic test).
//

TEST(SpiBinding, LibraryExposesBothCapabilityInterfaces) {
    ov::op::extension::gpu::GpuRuntimeKernelExtension ext;
    EXPECT_STREQ(ext.get_target_device(), "GPU");
    EXPECT_NE(query_kernel_binder(ext), nullptr);
    EXPECT_NE(query_pass_binder(ext), nullptr);
    EXPECT_EQ(ext.query_interface("IGpuKernelBinder_unknown"), nullptr);
    EXPECT_EQ(ext.query_interface(nullptr), nullptr);
}

TEST(SpiBinding, LibraryBindsTheVe1Providers) {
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
    // One provider per ve1 operation class (R31-6: the cache-write form is its own class, not an input-count overload).
    EXPECT_EQ(kernels.providers.size(), 3u);
    for (const char* op : {"BlockSparseAttention", "BlockSparseAttentionWithCacheWrite", "DraftBlockMask"}) {
        EXPECT_EQ(kernels.providers.count(op), 1u) << op;
    }
    EXPECT_EQ(kernels.provider_ids,
              (std::vector<std::string>{"BlockSparseAttention@ve1",
                                        "BlockSparseAttentionWithCacheWrite@ve1",
                                        "DraftBlockMask@ve1"}));
    // The library ships no plugin-side pass: the FlashVSR ops are not produced by a fusion.
    EXPECT_TRUE(passes.names.empty());
    // The hash covers every source of the library (embed_kernels.py --hash-dir) and therefore exists even with no .cl
    // kernel: it is still a valid, non-empty sha256 of those sources.
    ASSERT_NE(pass_binder->content_hash(), nullptr);
    EXPECT_STREQ(pass_binder->content_hash(), ov::op::extension::gpu::kernels::sources_hash);
    EXPECT_EQ(std::string(pass_binder->content_hash()).size(), 64u);
}

//
// Sample extension (mocks/sample): one provider, two PRE passes registered in a deliberate order.
//

TEST(SpiBinding, SampleExtensionBindsItsProviderAndPasses) {
    auto& ext = sample_gpu_extension();
    const auto* kernel_binder = query_kernel_binder(ext);
    const auto* pass_binder = query_pass_binder(ext);
    ASSERT_NE(kernel_binder, nullptr);
    ASSERT_NE(pass_binder, nullptr);

    MockKernelRegistry kernels;
    MockPassRegistry passes;
    std::string error;
    EXPECT_TRUE(kernel_binder->bind_kernels(kernels, error)) << error;
    EXPECT_TRUE(pass_binder->bind_passes(passes, error)) << error;

    ASSERT_EQ(kernels.providers.size(), 1u);
    EXPECT_EQ(kernels.providers.count("SampleScaleAdd"), 1u);
    ASSERT_EQ(kernels.provider_ids.size(), 1u);
    EXPECT_EQ(kernels.provider_ids.front(), std::string("SampleScaleAdd@ve1"));

    // Both passes are PRE and FuseSampleScaleAddRelu is registered right after FuseSampleScaleAdd (D4): the registration
    // order is the execution order, so the Relu pass also fuses the SampleScaleAdd of the first one.
    ASSERT_EQ(passes.names.size(), 2u);
    EXPECT_EQ(passes.names.at(0), std::string("ov_ext_sample.FuseSampleScaleAdd"));
    EXPECT_EQ(passes.names.at(1), std::string("ov_ext_sample.FuseSampleScaleAddRelu"));
    EXPECT_EQ(passes.stages.at(0), GpuPassStage::PRE_GPU_TRANSFORMATIONS);
    EXPECT_EQ(passes.stages.at(1), GpuPassStage::PRE_GPU_TRANSFORMATIONS);
    EXPECT_STRNE(pass_binder->content_hash(), "");
}

TEST(SpiBinding, SampleExtensionHasInterfaceForUnknownId) {
    auto& ext = sample_gpu_extension();
    EXPECT_EQ(ext.query_interface(nullptr), nullptr);
    EXPECT_EQ(ext.query_interface("IGpuKernelBinder_v2"), nullptr);
    EXPECT_EQ(ext.query_interface("IGpuPassBinder_v2"), nullptr);
}

// Binding the same binder twice into one registry is a duplicate registration.
TEST(SpiBinding, SecondBindingIntoTheSameRegistryFails) {
    auto& ext = sample_gpu_extension();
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

// SPI 1 carries ArgKind::INOUT: a provider that needs an input written in place can express it, and the sample shows
// both providers of its file.
TEST(SpiBinding, InoutInputIsExpressible) {
    static const ArgKind inout = ArgKind::INOUT;
    EXPECT_EQ(static_cast<uint8_t>(inout), 4u);
    EXPECT_NE(static_cast<uint8_t>(inout), static_cast<uint8_t>(ArgKind::INPUT));
    EXPECT_NE(static_cast<uint8_t>(inout), static_cast<uint8_t>(ArgKind::OUTPUT));
}
