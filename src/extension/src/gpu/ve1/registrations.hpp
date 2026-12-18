// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>

#include "openvino/extension/dev/ops/ve1/ext_scale_add.hpp"
#include "openvino/pass/manager.hpp"
#include "openvino/runtime/extension/gpu_extension_api.hpp"
#include "ve1/passes/fuse_scale_add.hpp"
#include "ve1/passes/fuse_scale_add_relu.hpp"
#include "ve1/providers/ext_scale_add_provider.hpp"

// Everything the GPU side of the ve1 operations registers. The binder (binder/) calls these functions and knows
// nothing else about ve1: removing an operation is a deletion of its files plus its line here.

namespace ov::op::extension::gpu {

#if OV_GPU_EXTENSION_SPI_VERSION >= 1

inline bool bind_ve1_kernels(ov::intel_gpu::ext::IGpuKernelRegistry& registry, std::string& error) {
    return registry.register_provider(ve1::ExtScaleAdd::get_type_info_static(), std::make_shared<ExtScaleAddProvider>(), error);
}

inline bool bind_ve1_passes(ov::intel_gpu::ext::IGpuPassRegistry& registry, std::string& error) {
    using ov::intel_gpu::ext::GpuPassContext;
    using ov::intel_gpu::ext::GpuPassDescriptor;
    using ov::intel_gpu::ext::GpuPassStage;
    // Registration order is the execution order. FuseScaleAddRelu runs second, so it also fuses the ExtScaleAdd
    // produced by FuseScaleAdd.
    if (!registry.register_pass(GpuPassDescriptor{"ov_ext.FuseScaleAdd",
                                                  GpuPassStage::PRE_GPU_TRANSFORMATIONS,
                                                  [](ov::pass::Manager& manager, const GpuPassContext&) {
                                                      manager.register_pass<ov::op::extension::pass::FuseScaleAdd>();
                                                  }},
                                error)) {
        return false;
    }
    return registry.register_pass(GpuPassDescriptor{"ov_ext.FuseScaleAddRelu",
                                                    GpuPassStage::PRE_GPU_TRANSFORMATIONS,
                                                    [](ov::pass::Manager& manager, const GpuPassContext&) {
                                                        manager.register_pass<ov::op::extension::pass::FuseScaleAddRelu>();
                                                    }},
                                  error);
}

#endif  // OV_GPU_EXTENSION_SPI_VERSION >= 1

}  // namespace ov::op::extension::gpu
