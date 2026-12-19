// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "gpu_runtime_kernel_extension.hpp"

#include <cstring>

#include "embedded_kernels.hpp"
#include "ve1/registrations.hpp"

namespace ov::op::extension::gpu {

using namespace ov::intel_gpu::ext;

// The ve1 operations of the library bind their providers in a single call: their own sources are covered by
// kernels::sources_hash (embed_kernels.py --hash-dir), so no file needs to be listed here.

bool GpuKernelBinder::bind_kernels(IGpuKernelRegistry& registry, std::string& error) const {
    return bind_ve1_kernels(registry, error);
}

const char* GpuPassBinder::content_hash() const noexcept {
    // Every file under src/ and include/ feeds sources_hash (see embed_kernels.py --hash-dir), so the passes and the
    // providers of a later release are covered as well; with no kernel the hash still exists and is non-empty.
    return kernels::sources_hash;
}

bool GpuPassBinder::bind_passes(IGpuPassRegistry& /*registry*/, std::string& /*error*/) const {
    return true;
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

}  // namespace ov::op::extension::gpu
