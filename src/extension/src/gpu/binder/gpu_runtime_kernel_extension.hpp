// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <string>

#include "openvino/runtime/extension/gpu_extension_api.hpp"
#include "openvino/runtime/extension/kernel_provider_extension.hpp"

namespace ov::op::extension::gpu {

/// @brief Registers every GPU kernel provider and GPU plugin pass of the runtime extension.
class GpuExtensionBinder final : public ov::intel_gpu::ext::IGpuExtensionBinder_v1 {
public:
    bool bind_kernels(ov::intel_gpu::ext::IGpuKernelRegistry& registry) const override;
    bool bind_passes(ov::intel_gpu::ext::IGpuPassRegistry& registry) const override;
#if OV_GPU_EXTENSION_SPI_VERSION >= \
    2  // N-1 = 2026.3.0 (SPI 1, placeholder) has no content_id(); delete when N-1 leaves the window
    /// Everything this binder registers is derived from the sources of the library: the same library loaded twice
    /// (e.g. by path and through a loader) has the same id and is bound once.
    std::string content_id() const override;
#endif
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
