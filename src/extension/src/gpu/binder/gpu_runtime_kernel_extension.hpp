// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstdint>
#include <string>

#include "openvino/runtime/extension/gpu_extension_api.hpp"
#include "openvino/runtime/extension/kernel_provider_extension.hpp"

// The GPU adapter layer of the runtime extension library: the framework that binds what a release of the extension
// ships to the GPU plugin. It contains no operation, kernel provider or pass and, deliberately, no version conditional
// at all: the SPI the library is built against is the one of the OpenVINO it is built for (the first released SPI
// already carries ArgKind::INOUT and IGpuPassBinder_v1, see AGENTS.md R9). Adapting one source to two releases is
// exercised by the test mock tests/mocks/sample/sample_extension.cpp only.

namespace ov::op::extension::gpu {

/// @brief Registers the GPU kernel providers shipped by libopenvino_runtime_extension.
///
/// The FlashVSR operations (ve1::*) bind their providers here; see src/gpu/ve1/registrations.hpp.
class GpuKernelBinder final : public ov::intel_gpu::ext::IGpuKernelBinder_v1 {
public:
    bool bind_kernels(ov::intel_gpu::ext::IGpuKernelRegistry& registry, std::string& error) const override;
};

/// @brief Registers the GPU plugin passes shipped by libopenvino_runtime_extension.
class GpuPassBinder final : public ov::intel_gpu::ext::IGpuPassBinder_v1 {
public:
    const char* content_hash() const noexcept override;
    bool bind_passes(ov::intel_gpu::ext::IGpuPassRegistry& registry, std::string& error) const override;
};

/// @brief KernelProviderExtension("GPU") exported by the runtime extension library.
class GpuRuntimeKernelExtension final : public ov::KernelProviderExtension {
public:
    const char* get_target_device() const noexcept override {
        return "GPU";
    }

    const void* query_interface(const char* interface_id) const noexcept override;

private:
    GpuKernelBinder m_kernel_binder;
    GpuPassBinder m_pass_binder;
};

}  // namespace ov::op::extension::gpu
