// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/extension/dev/visibility.hpp"
#include "openvino/op/op.hpp"

namespace ov::op::extension::ve1 {

/**
 * @brief y = x * alpha + beta (element-wise), optionally followed by ReLU. Demonstration operation of the runtime
 * extension.
 *
 * Input 0:  x, f16 or f32, any shape.
 * Output 0: y, same type and shape as x.
 * Attributes: alpha (float, default 1), beta (float, default 0), relu (bool, default false): y = max(y, 0).
 * Devices: GPU only (no CPU evaluate, CPU reports the operation as unsupported).
 *
 * EXPERIMENTAL developer API: guaranteed for the current OpenVINO release and the previous one (N-1) only.
 */
class OV_RUNTIME_EXTENSION_API ExtScaleAdd : public ov::op::Op {
public:
    OPENVINO_OP("ExtScaleAdd", "ve1");

    ExtScaleAdd() = default;
    ExtScaleAdd(const ov::Output<ov::Node>& x, float alpha, float beta, bool relu = false);

    void validate_and_infer_types() override;
    bool visit_attributes(ov::AttributeVisitor& visitor) override;
    std::shared_ptr<ov::Node> clone_with_new_inputs(const ov::OutputVector& new_args) const override;
    bool has_evaluate() const override {
        return false;
    }

    float get_alpha() const {
        return m_alpha;
    }
    float get_beta() const {
        return m_beta;
    }
    bool get_relu() const {
        return m_relu;
    }

private:
    float m_alpha = 1.0f;
    float m_beta = 0.0f;
    bool m_relu = false;
};

}  // namespace ov::op::extension::ve1
