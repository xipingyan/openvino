// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/runtime/extension/gpu_extension_api.hpp"

namespace ov::op::extension::gpu {

/// @brief The op class a BlockSparseAttention provider serves. It is a compile-time constant: each op class has a
/// fixed arity, so neither the input count nor an attribute selects the form.
enum class BsaVariant {
    SINGLE_SOURCE,  ///< ve1::BlockSparseAttention: 5 inputs, read only
    DUAL_SOURCE,    ///< ve1::DualSourceBlockSparseAttention: 7 inputs, read only
    CACHE_WRITE,    ///< ve1::BlockSparseAttentionWithCacheWrite: 8 inputs, key_cache / value_cache are ArgKind::INOUT
};

/**
 * @brief CM provider of the ve1 attention ops (ported from the FlashVSR OpenVINO fork).
 *
 * Stages (fixed per op variant so that indices stay valid after a compiled model is imported). A stage index is the
 * position in the list returned by make_stages(); the kernel at a position is the same for every form:
 *  - SINGLE_SOURCE: 0 decode, 1 decode_finalization, 2 prefill. The list follows the static Lq (input 0, dim 1), so
 *    only the kernels the node runs are compiled: Lq > 1 gives {prefill} (size 1, index 0), Lq == 1 gives
 *    {decode, decode_finalization} (size 2, indices 0 and 1, the split-KV decode that ignores block_mask exactly like
 *    the fork). With a dynamic Lq the list is the full {decode, decode_finalization, prefill} (size 3) and
 *    execution_order() selects {0, 1} for a run-time Lq == 1 and {2} otherwise. Index 0 is the only position whose
 *    kernel depends on the run-time extent: dispatch() runs decode there when is_decode() holds, prefill otherwise.
 *    internal_buffers() mirrors the list: the three decode scratch buffers exist only for a decode execution.
 *  - DUAL_SOURCE:   0 prefill_multisource;
 *  - CACHE_WRITE:   0 prefill_multisource, 1 cache_write_k, 2 cache_write_v.
 *
 * block_mask may carry a batch dimension of 1 (broadcast across B); the heads dimension is always Hq.
 */
template <BsaVariant variant>
class BlockSparseAttentionProviderImpl final : public ov::intel_gpu::ext::IGpuKernelProvider {
public:
    std::string provider_id() const override;
    std::string content_hash() const override;
    bool validate(const ov::intel_gpu::ext::NodeView& view) const override;
    std::vector<ov::intel_gpu::ext::TensorDesc> infer_outputs(const ov::intel_gpu::ext::NodeView& view) const override;
    std::vector<uint32_t> host_read_inputs(const ov::intel_gpu::ext::NodeView& view) const override;
    std::vector<uint32_t> inout_inputs(const ov::intel_gpu::ext::NodeView& view) const override;
    std::vector<ov::intel_gpu::ext::StageSpec> make_stages(const ov::intel_gpu::ext::NodeView& view) const override;
    std::vector<ov::intel_gpu::ext::BufferSpec> internal_buffers(
        const ov::intel_gpu::ext::RuntimeView& view) const override;
    std::vector<uint32_t> execution_order(const ov::intel_gpu::ext::RuntimeView& view, size_t n_stages) const override;
    void dispatch(uint32_t stage_idx,
                  const ov::intel_gpu::ext::RuntimeView& view,
                  ov::intel_gpu::ext::DispatchSpec& out) const override;
};

/// @brief Provider of ve1::BlockSparseAttention (single source, read only).
using BlockSparseAttentionProvider = BlockSparseAttentionProviderImpl<BsaVariant::SINGLE_SOURCE>;

/// @brief Provider of ve1::DualSourceBlockSparseAttention (dual source, read only).
using DualSourceBlockSparseAttentionProvider = BlockSparseAttentionProviderImpl<BsaVariant::DUAL_SOURCE>;

/// @brief Provider of ve1::BlockSparseAttentionWithCacheWrite (INOUT KV cache write-back).
using BlockSparseAttentionWithCacheWriteProvider = BlockSparseAttentionProviderImpl<BsaVariant::CACHE_WRITE>;

}  // namespace ov::op::extension::gpu
