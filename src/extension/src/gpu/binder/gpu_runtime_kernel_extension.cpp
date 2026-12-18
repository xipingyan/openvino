// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "gpu_runtime_kernel_extension.hpp"

#include <cstring>

#include "embedded_kernels.hpp"
#include "ve1/registrations.hpp"

namespace ov::op::extension::gpu {

#if OV_GPU_EXTENSION_SPI_VERSION >= 1

using namespace ov::intel_gpu::ext;

bool GpuKernelBinder::bind_kernels(IGpuKernelRegistry& registry, std::string& error) const {
    return bind_ve1_kernels(registry, error);
}

const char* GpuPassBinder::content_hash() const noexcept {
    // Every file under src/ feeds sources_hash (see embed_kernels.py --hash-dir), so the passes are covered as well.
    return kernels::sources_hash;
}

bool GpuPassBinder::bind_passes(IGpuPassRegistry& registry, std::string& error) const {
    return bind_ve1_passes(registry, error);
}

const void* GpuRuntimeKernelExtension::query_interface(const char* interface_id) const noexcept {
    if (interface_id == nullptr) {
        return nullptr;
    }
    if (std::strcmp(interface_id, kGpuKernelBinderV1Id) == 0) {
        return static_cast<const IGpuKernelBinder_v1*>(&m_kernel_binder);
    }
    if (std::strcmp(interface_id, kGpuPassBinderV1Id) == 0) {
        return static_cast<const IGpuPassBinder_v1*>(&m_pass_binder);
    }
    return nullptr;
}

#else

// N-1 (SPI 0): the binder interface and the plugin passes do not exist. The extension reports no capability instead of
// exposing structs whose layout the plugin of the previous release would misread; a provider that needs them rejects the
// node in validate(), so an extension built for N-1 offers no GPU acceleration rather than misbehaving.
const void* GpuRuntimeKernelExtension::query_interface(const char* /*interface_id*/, uint32_t /*version*/) const noexcept {
    return nullptr;
}

#endif

}  // namespace ov::op::extension::gpu
