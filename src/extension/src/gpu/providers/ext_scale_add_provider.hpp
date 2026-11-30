// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/runtime/extension/gpu_extension_api.hpp"

namespace ov::op::extension::gpu {

/// @brief Single stage OpenCL provider of ov::op::extension::ve1::ExtScaleAdd (milestone M1).
class ExtScaleAddProvider final : public ov::intel_gpu::ext::IGpuKernelProvider {
public:
    std::string provider_id() const override;
    std::string content_hash() const override;
    ov::AnyMap capture_attrs(const ov::Node& node) const override;
    bool validate(const ov::intel_gpu::ext::NodeView& view) const override;
    std::vector<ov::intel_gpu::ext::TensorDesc> infer_outputs(const ov::intel_gpu::ext::NodeView& view) const override;
    std::vector<ov::intel_gpu::ext::StageSpec> make_stages(const ov::intel_gpu::ext::NodeView& view) const override;
    void dispatch(uint32_t stage_idx,
                  const ov::intel_gpu::ext::RuntimeView& view,
                  ov::intel_gpu::ext::DispatchSpec& out) const override;
};

}  // namespace ov::op::extension::gpu
