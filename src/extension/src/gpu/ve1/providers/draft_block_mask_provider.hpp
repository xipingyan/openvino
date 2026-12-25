// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/runtime/extension/gpu_extension_api.hpp"

namespace ov::op::extension::gpu {

/**
 * @brief CM provider of ve1::DraftBlockMask (ported from the FlashVSR OpenVINO fork).
 *
 * Stages: 0 pool_q, 1 pool_k (ring/cache K), 2 pool_k_cur, 3 score_softmax, 4 topk_mask, all of them every execution
 * except pool_k, which execution_order() skips for an empty ring (Nk_ring == 0).
 * valid_slots is read on the device and is clamped to [0, num_slots] there (no host synchronization). The output mask has
 * a single batch slice ([1, H, Nq, Nk]).
 */
class DraftBlockMaskProvider final : public ov::intel_gpu::ext::IGpuKernelProvider {
public:
    std::string provider_id() const override;
    std::string content_hash() const override;
    bool validate(const ov::intel_gpu::ext::NodeView& view) const override;
    std::vector<ov::intel_gpu::ext::TensorDesc> infer_outputs(const ov::intel_gpu::ext::NodeView& view) const override;
    std::vector<uint32_t> host_read_inputs(const ov::intel_gpu::ext::NodeView& view) const override;
    std::vector<ov::intel_gpu::ext::StageSpec> make_stages(const ov::intel_gpu::ext::NodeView& view) const override;
    std::vector<uint32_t> execution_order(const ov::intel_gpu::ext::RuntimeView& view, size_t n_stages) const override;
    std::vector<ov::intel_gpu::ext::BufferSpec> internal_buffers(
        const ov::intel_gpu::ext::RuntimeView& view) const override;
    void dispatch(uint32_t stage_idx,
                  const ov::intel_gpu::ext::RuntimeView& view,
                  ov::intel_gpu::ext::DispatchSpec& out) const override;
};

}  // namespace ov::op::extension::gpu
