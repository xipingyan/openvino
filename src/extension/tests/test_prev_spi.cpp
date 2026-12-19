// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// SPI 0 half of the two-release mechanism (R31-5): compiled only by ov_runtime_extension_prev_spi_tests, against the
// snapshot of mocks/sdk_synthetic_v0 (the sample source is compiled in as well, so its synthetic branch is used). The
// SPI 1 half is test_spi_binding.cpp.

#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "openvino/runtime/extension/gpu_extension_api.hpp"

static_assert(OV_GPU_EXTENSION_SPI_VERSION == 0,
              "this file is the SPI 0 half; the SPI 1 test is test_spi_binding.cpp");

#include "openvino/core/except.hpp"
#include "openvino/core/extension.hpp"
#include "openvino/runtime/extension/kernel_provider_extension.hpp"

namespace {

using namespace ov::intel_gpu::ext;

// The SPI 1 capability ids: SPI 0 does not answer them, the extension reports no GPU capability instead.
constexpr const char* kGpuKernelBinderV1Id = "IGpuKernelBinder_v1";
constexpr const char* kGpuPassBinderV1Id = "IGpuPassBinder_v1";

// The SPI 0 branch of mocks/sample/sample_extension.cpp (compiled in by sample_extension_prev_under_test.cpp) is the
// only definition of these types; this executable is their only user.

NodeView make_node_view() {
    NodeView view;
    view.provider_id = "SampleInout@ve1";
    view.inputs = {TensorDesc{ov::element::f32, {2, 4}}};
    view.outputs = {TensorDesc{ov::element::f32, {2, 4}}};
    return view;
}

const ov::KernelProviderExtension* sample_gpu_extension(const std::vector<ov::Extension::Ptr>& extensions) {
    for (const auto& ext : extensions) {
        if (const auto* gpu = dynamic_cast<const ov::KernelProviderExtension*>(ext.get())) {
            return gpu;
        }
    }
    return nullptr;
}

}  // namespace

// The snapshot really is the SPI 0 layout: no ArgKind::INOUT, no SPI 1 binder interfaces.
//
// The framework skeleton (src/extension/src/gpu/binder) is SPI 1 code by construction: it derives from
// IGpuKernelBinder_v1 / IGpuPassBinder_v1, which SPI 0 does not declare, and it carries no version conditional, so it is
// built against master only (check_purity.py --no-version-ifs, R9). What SPI 0 sees is the extension object and the
// binder of the sample, both built against the snapshot.
TEST(PrevSpi, SnapshotIsTheSpi0Layout) {
    static_assert(OV_GPU_EXTENSION_SPI_VERSION == 0, "this binary must be built against the SPI 0 snapshot");
    // SPI 1 ids exist only as strings in this test: SPI 0 answers none of them.
    EXPECT_STREQ(kGpuKernelBinderV1Id, "IGpuKernelBinder_v1");
    EXPECT_STREQ(kGpuPassBinderV1Id, "IGpuPassBinder_v1");
}

// The synthetic branch of the sample keeps the layout of the previous release instead of exposing a binder struct the
// old plugin would misread: the extension reports no GPU capability at all.
TEST(PrevSpi, SampleExtensionSyntheticBranchExposesNoSpi1Binder) {
    const auto extensions = make_sample_extensions();
    ASSERT_FALSE(extensions.empty());
    const auto* gpu = sample_gpu_extension(extensions);
    ASSERT_NE(gpu, nullptr);
    EXPECT_EQ(gpu->query_interface(kGpuKernelBinderV1Id), nullptr);
    EXPECT_EQ(gpu->query_interface(kGpuPassBinderV1Id), nullptr);
}

// R31-5: an operation that needs an input written in place cannot be expressed by SPI 0. Degrading it silently to
// ArgKind::INPUT would let the kernel write a read-only input, so the provider fails fast with the reason.
TEST(PrevSpi, InoutRequirementFailsFastInsteadOfDegradingToInput) {
    const SampleInoutProvider provider;
    try {
        provider.validate(make_node_view());
        FAIL() << "validate() must reject a node that needs ArgKind::INOUT under SPI 0";
    } catch (const ov::Exception& e) {
        const std::string what = e.what();
        EXPECT_NE(what.find("INOUT"), std::string::npos) << what;
        EXPECT_NE(what.find("OV_GPU_EXTENSION_SPI_VERSION"), std::string::npos) << what;
    }
    // The rest of the SPI 0 surface still works: a provider without an INOUT input builds its stages.
    const auto stages = provider.make_stages(make_node_view());
    ASSERT_EQ(stages.size(), 1u);
    EXPECT_NE(stages[0].source.find("KERNEL_NAME"), std::string::npos);
    EXPECT_EQ(provider.provider_id(), std::string("SampleInout@ve1"));
    EXPECT_STRNE(provider.content_hash().c_str(), "");
}

// The synthetic binder of the sample: SPI 0 has a single binder interface, its kernel registry takes no error string and
// the SPI 1 pass registration slot does not exist, so binding passes is a no-op.
TEST(PrevSpi, SyntheticBinderRegistersNoPass) {
    struct KernelRegistry final : IGpuKernelRegistry {
        bool register_provider(const ov::DiscreteTypeInfo& op_type,
                               std::shared_ptr<const IGpuKernelProvider> provider) override {
            (void)provider;
            names.push_back(op_type.name);
            return true;
        }
        std::vector<std::string> names;
    } kernels;
    struct PassRegistry final : IGpuPassRegistry {
        bool register_pass(const std::string& name, GpuPassStage, GpuPassRegisterFn) override {
            names.push_back(name);
            return true;
        }
        std::vector<std::string> names;
    } passes;

    const SampleSpi0Binder binder;
    EXPECT_TRUE(binder.bind_kernels(kernels));
    EXPECT_TRUE(binder.bind_passes(passes));
    ASSERT_EQ(kernels.names.size(), 1u);
    EXPECT_EQ(kernels.names.front(), std::string("SampleScaleAdd"));
    EXPECT_TRUE(passes.names.empty());
}
