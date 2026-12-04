// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "gpu_runtime_kernel_extension.hpp"

#include <cstring>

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

const void* GpuRuntimeKernelExtension::query_interface(const char* interface_id, uint32_t version) const noexcept {
    if (interface_id && std::strcmp(interface_id, kGpuExtensionBinderV1Id) == 0 &&
        version == kGpuExtensionBinderV1Version) {
        return static_cast<const IGpuExtensionBinder_v1*>(&m_binder);
    }
    return nullptr;
}

}  // namespace ov::op::extension::gpu
