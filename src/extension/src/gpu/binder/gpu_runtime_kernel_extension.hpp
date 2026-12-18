// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/runtime/extension/gpu_extension_api.hpp"
#include "openvino/runtime/extension/kernel_provider_extension.hpp"

namespace ov::op::extension::gpu {

// The only two SPI generations: 0 is the SPI of the previous release (tests/mocks/sdk_synthetic_v0), 1 the current one.
// bind_ve1_kernels() / bind_ve1_passes() below have the signature of the current SPI; with SPI 0 the adapter discarded
// these extensions before registration, so the sources are not even compiled.
#if OV_GPU_EXTENSION_SPI_VERSION >= 1

/// @brief Registers the GPU kernel providers of the runtime extension.
class GpuKernelBinder final : public ov::intel_gpu::ext::IGpuKernelBinder_v1 {
public:
    bool bind_kernels(ov::intel_gpu::ext::IGpuKernelRegistry& registry, std::string& error) const override;
};

/// @brief Registers the GPU plugin passes of the runtime extension.
class GpuPassBinder final : public ov::intel_gpu::ext::IGpuPassBinder_v1 {
public:
    const char* content_hash() const noexcept override;
    bool bind_passes(ov::intel_gpu::ext::IGpuPassRegistry& registry, std::string& error) const override;
};

#endif

/// @brief KernelProviderExtension("GPU") exported by the runtime extension library.
class GpuRuntimeKernelExtension final : public ov::KernelProviderExtension {
public:
    const char* get_target_device() const noexcept override {
        return "GPU";
    }

#if OV_GPU_EXTENSION_SPI_VERSION >= 1
    const void* query_interface(const char* interface_id) const noexcept override;

private:
    GpuKernelBinder m_kernel_binder;
    GpuPassBinder m_pass_binder;
#else
    // N-1 (SPI 0) carries the interface version as a separate argument; the interface id already carries it here.
    const void* query_interface(const char* interface_id, uint32_t /*version*/) const noexcept override;
#endif
};

}  // namespace ov::op::extension::gpu
