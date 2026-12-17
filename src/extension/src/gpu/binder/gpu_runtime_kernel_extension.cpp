// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "gpu_runtime_kernel_extension.hpp"

#include <cstring>

#include "embedded_kernels.hpp"
#include "ve1/registrations.hpp"

namespace ov::op::extension::gpu {

using namespace ov::intel_gpu::ext;

bool GpuExtensionBinder::bind_kernels(IGpuKernelRegistry& registry) const {
    bool ok = true;
    ok &= bind_ve1_kernels(registry);
    return ok;
}

bool GpuExtensionBinder::bind_passes(IGpuPassRegistry& registry) const {
    bool ok = true;
    ok &= bind_ve1_passes(registry);
    return ok;
}

#if OV_GPU_EXTENSION_SPI_VERSION >= 2  // N-1 = 2026.3.0 (SPI 1, placeholder); delete when N-1 leaves the window
std::string GpuExtensionBinder::content_id() const {
    // kernels::sources_hash covers every file under src/ and include/ (providers and passes included): generated at
    // build time, never written by hand.
    return std::string("openvino_runtime_extension:") + OV_RUNTIME_EXTENSION_VERSION + ":" + kernels::sources_hash;
}
#endif

const void* GpuRuntimeKernelExtension::query_interface(const char* interface_id, uint32_t version) const noexcept {
    // The binder is returned for every binder interface version it supports: 1 .. kGpuExtensionBinderV1Version (the
    // SPI of N-1 only knows version 1; the SPI of master adds content_id() in version 2).
    if (interface_id && std::strcmp(interface_id, kGpuExtensionBinderV1Id) == 0 && version >= 1 &&
        version <= kGpuExtensionBinderV1Version) {
        return static_cast<const IGpuExtensionBinder_v1*>(&m_binder);
    }
    return nullptr;
}

}  // namespace ov::op::extension::gpu
