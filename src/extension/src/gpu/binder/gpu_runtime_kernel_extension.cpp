// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "gpu_runtime_kernel_extension.hpp"

#include "embedded_kernels.hpp"
#include "ve1/registrations.hpp"

namespace ov::op::extension::gpu {

const char* GpuRuntimeKernelExtension::content_hash() const noexcept {
    // Every file under src/ and include/ feeds sources_hash (see embed_kernels.py --hash-dir), so the providers and
    // passes of a later release are covered as well; with no kernel the hash still exists and is non-empty.
    return kernels::sources_hash;
}

bool GpuRuntimeKernelExtension::bind(ov::intel_gpu::ext::IGpuExtensionRegistry& registry, std::string& error) const {
    // The ve1 operations of the library bind their providers in a single call: their own sources are covered by
    // kernels::sources_hash, so no file needs to be listed here.
    return bind_ve1_kernels(registry, error);
}

}  // namespace ov::op::extension::gpu
