// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>

#include "openvino/extension/dev/ops/ve1/block_sparse_attention.hpp"
#include "openvino/extension/dev/ops/ve1/block_sparse_attention_cache_write.hpp"
#include "openvino/extension/dev/ops/ve1/draft_block_mask.hpp"
#include "openvino/extension/dev/ops/ve1/dual_source_block_sparse_attention.hpp"
#include "openvino/runtime/extension/gpu_extension_api.hpp"
#include "ve1/providers/block_sparse_attention_provider.hpp"
#include "ve1/providers/draft_block_mask_provider.hpp"

// Everything the GPU side of the ve1 operations registers. The binder (binder/) calls these functions and knows nothing
// else about ve1: adding an operation is its files plus its line here.

namespace ov::op::extension::gpu {

inline bool bind_ve1_kernels(ov::intel_gpu::ext::IGpuKernelRegistry& registry, std::string& error) {
    bool ok = true;
    ok &= registry.register_provider(ve1::BlockSparseAttention::get_type_info_static(),
                                     std::make_shared<BlockSparseAttentionProvider>(),
                                     error);
    ok &= registry.register_provider(ve1::DualSourceBlockSparseAttention::get_type_info_static(),
                                     std::make_shared<DualSourceBlockSparseAttentionProvider>(),
                                     error);
    ok &= registry.register_provider(ve1::BlockSparseAttentionWithCacheWrite::get_type_info_static(),
                                     std::make_shared<BlockSparseAttentionWithCacheWriteProvider>(),
                                     error);
    ok &= registry.register_provider(ve1::DraftBlockMask::get_type_info_static(),
                                     std::make_shared<DraftBlockMaskProvider>(),
                                     error);
    return ok;
}

}  // namespace ov::op::extension::gpu
