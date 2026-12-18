// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>

#include "openvino/extension/dev/ops/ve1/block_sparse_attention.hpp"
#include "openvino/extension/dev/ops/ve1/draft_block_mask.hpp"
#include "openvino/extension/dev/ops/ve1/ext_scale_add.hpp"
#include "openvino/pass/manager.hpp"
#include "openvino/runtime/extension/gpu_extension_api.hpp"
#include "ve1/passes/fuse_scale_add.hpp"
#include "ve1/passes/fuse_scale_add_relu.hpp"
#include "ve1/providers/block_sparse_attention_provider.hpp"
#include "ve1/providers/draft_block_mask_provider.hpp"
#include "ve1/providers/ext_scale_add_provider.hpp"

// Everything the GPU side of the ve1 operations registers. The binder (binder/) calls these functions and knows
// nothing else about ve1: removing an operation is a deletion of its files plus its line here.

namespace ov::op::extension::gpu {

inline bool bind_ve1_kernels(ov::intel_gpu::ext::IGpuKernelRegistry& registry) {
    bool ok = true;
    ok &= registry.register_provider(ve1::ExtScaleAdd::get_type_info_static(), std::make_shared<ExtScaleAddProvider>());
    ok &= registry.register_provider(ve1::BlockSparseAttention::get_type_info_static(),
                                     std::make_shared<BlockSparseAttentionProvider>());
    ok &= registry.register_provider(ve1::DraftBlockMask::get_type_info_static(),
                                     std::make_shared<DraftBlockMaskProvider>());
    return ok;
}

inline bool bind_ve1_passes(ov::intel_gpu::ext::IGpuPassRegistry& registry) {
    using ov::intel_gpu::ext::GpuPassContext;
    using ov::intel_gpu::ext::GpuPassStage;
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

}  // namespace ov::op::extension::gpu
