// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/runtime/extension/gpu_extension_api.hpp"
#include "openvino/runtime/extension/kernel_provider_extension.hpp"

namespace ov::op::extension::gpu {

/// @brief Argument kind of an input that a kernel also writes in place (SPI adaptation, see AGENTS.md R9).
/// @details SPI >= 3 has ArgKind::INOUT, for which the GPU plugin enforces the in-place write conditions. The SPI of
/// the previous release (N-1) has none: the input is declared as INPUT there, without that protection.
inline constexpr ov::intel_gpu::ext::ArgKind inout_arg_kind() {
#if OV_GPU_EXTENSION_SPI_VERSION >= 3
    return ov::intel_gpu::ext::ArgKind::INOUT;
#else
    return ov::intel_gpu::ext::ArgKind::INPUT;
#endif
}

/// @brief Registers every GPU kernel provider and GPU plugin pass of the runtime extension.
class GpuExtensionBinder final : public ov::intel_gpu::ext::IGpuExtensionBinder_v1 {
public:
    bool bind_kernels(ov::intel_gpu::ext::IGpuKernelRegistry& registry) const override;
    bool bind_passes(ov::intel_gpu::ext::IGpuPassRegistry& registry) const override;
};

/// @brief KernelProviderExtension("GPU") exported by the runtime extension library.
class GpuRuntimeKernelExtension final : public ov::KernelProviderExtension {
public:
    const char* get_target_device() const noexcept override {
        return "GPU";
    }
    const void* query_interface(const char* interface_id, uint32_t version) const noexcept override;

private:
    GpuExtensionBinder m_binder;
};

}  // namespace ov::op::extension::gpu
