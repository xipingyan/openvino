// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/runtime/extension/gpu_extension_api.hpp"

namespace ov::op::extension::gpu {

/**
 * @brief CM provider of ve1::BlockSparseAttention (ported from the FlashVSR OpenVINO fork).
 *
 * Stages (fixed per op variant so that indices stay valid after a compiled model is imported):
 *  - single source: 0 prefill, 1 decode, 2 decode_finalization; execution_order() runs {1, 2} when Lq == 1
 *    (split-KV decode, ignores block_mask exactly like the fork) and {0} otherwise;
 *  - dual source:   0 prefill_multisource, plus 1 cache_write_k and 2 cache_write_v when write_to_cache.
 */
class BlockSparseAttentionProvider final : public ov::intel_gpu::ext::IGpuKernelProvider {
public:
    std::string provider_id() const override;
    std::string content_hash() const override;
    ov::AnyMap capture_attrs(const ov::Node& node) const override;
    bool validate(const ov::intel_gpu::ext::NodeView& view) const override;
    std::vector<ov::intel_gpu::ext::TensorDesc> infer_outputs(const ov::intel_gpu::ext::NodeView& view) const override;
    std::vector<uint32_t> host_read_inputs(const ov::intel_gpu::ext::NodeView& view) const override;
    std::vector<uint32_t> mutated_inputs(const ov::intel_gpu::ext::NodeView& view) const override;
    std::vector<ov::intel_gpu::ext::StageSpec> make_stages(const ov::intel_gpu::ext::NodeView& view) const override;
    std::vector<ov::intel_gpu::ext::BufferSpec> internal_buffers(
        const ov::intel_gpu::ext::RuntimeView& view) const override;
    std::vector<uint32_t> execution_order(const ov::intel_gpu::ext::RuntimeView& view, size_t n_stages) const override;
    void dispatch(uint32_t stage_idx,
                  const ov::intel_gpu::ext::RuntimeView& view,
                  ov::intel_gpu::ext::DispatchSpec& out) const override;
};

}  // namespace ov::op::extension::gpu
