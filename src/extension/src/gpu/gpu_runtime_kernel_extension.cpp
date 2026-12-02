// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "gpu_runtime_kernel_extension.hpp"

#include <cstring>

#include "embedded_kernels.hpp"
#include "openvino/op/extension/ve1/ext_scale_add.hpp"
#include "passes/fuse_scale_add.hpp"
#include "passes/fuse_scale_add_relu.hpp"
#include "providers/ext_scale_add_provider.hpp"

namespace ov::op::extension::gpu {

using namespace ov::intel_gpu::ext;

bool GpuExtensionBinder::bind_kernels(IGpuKernelRegistry& registry) const {
    bool ok = true;
    ok &= registry.register_provider(ve1::ExtScaleAdd::get_type_info_static(), std::make_shared<ExtScaleAddProvider>());
    return ok;
}

bool GpuExtensionBinder::bind_passes(IGpuPassRegistry& registry) const {
    bool ok = true;
    ok &= registry.register_pass("ov_ext.FuseScaleAdd",
                                 GpuPassStage::PRE_GPU_TRANSFORMATIONS,
                                 [](ov::pass::Manager& manager, const GpuPassContext&) {
                                     manager.register_pass<ov::op::extension::pass::FuseScaleAdd>();
                                 });
    // Runs after the core GPU transformations: also fuses the ExtScaleAdd produced by FuseScaleAdd.
    ok &= registry.register_pass("ov_ext.FuseScaleAddRelu",
                                 GpuPassStage::POST_GPU_TRANSFORMATIONS,
                                 [](ov::pass::Manager& manager, const GpuPassContext&) {
                                     manager.register_pass<ov::op::extension::pass::FuseScaleAddRelu>();
                                 });
    return ok;
}

std::string GpuExtensionBinder::content_hash() const {
    // Generated from every source of the library (passes and providers included), see CMakeLists.txt.
    return kernels::sources_hash;
}

const void* GpuRuntimeKernelExtension::query_interface(const char* interface_id, uint32_t version) const noexcept {
    if (interface_id && std::strcmp(interface_id, kGpuExtensionBinderV1Id) == 0 &&
        version == kGpuExtensionBinderV1Version) {
        return static_cast<const IGpuExtensionBinder_v1*>(&m_binder);
    }
    return nullptr;
}

}  // namespace ov::op::extension::gpu
