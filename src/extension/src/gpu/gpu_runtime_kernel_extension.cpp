// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "gpu_runtime_kernel_extension.hpp"

#include <cstring>

#include "embedded_kernels.hpp"
#include "openvino/op/extension/ve1/block_sparse_attention.hpp"
#include "openvino/op/extension/ve1/draft_block_mask.hpp"
#include "openvino/op/extension/ve1/ext_scale_add.hpp"
#include "passes/fuse_scale_add.hpp"
#include "providers/block_sparse_attention_provider.hpp"
#include "providers/draft_block_mask_provider.hpp"
#include "providers/ext_scale_add_provider.hpp"

namespace ov::op::extension::gpu {

using namespace ov::intel_gpu::ext;

bool GpuExtensionBinder::bind_kernels(IGpuKernelRegistry& registry) const {
    bool ok = true;
    ok &= registry.register_provider(ve1::ExtScaleAdd::get_type_info_static(), std::make_shared<ExtScaleAddProvider>());
    ok &= registry.register_provider(ve1::BlockSparseAttention::get_type_info_static(),
                                     std::make_shared<BlockSparseAttentionProvider>());
    ok &= registry.register_provider(ve1::DraftBlockMask::get_type_info_static(),
                                     std::make_shared<DraftBlockMaskProvider>());
    return ok;
}

bool GpuExtensionBinder::bind_passes(IGpuPassRegistry& registry) const {
    return registry.register_pass("ov_ext.FuseScaleAdd",
                                  GpuPassStage::PRE_GPU_TRANSFORMATIONS,
                                  [](ov::pass::Manager& manager, const GpuPassContext&) {
                                      manager.register_pass<ov::op::extension::pass::FuseScaleAdd>();
                                  });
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
