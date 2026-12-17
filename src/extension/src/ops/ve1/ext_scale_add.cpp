// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/extension/dev/ops/ve1/ext_scale_add.hpp"

#include "openvino/core/attribute_visitor.hpp"

namespace ov::op::extension::ve1 {

ExtScaleAdd::ExtScaleAdd(const ov::Output<ov::Node>& x, float alpha, float beta, bool relu)
    : ov::op::Op({x}),
      m_alpha(alpha),
      m_beta(beta),
      m_relu(relu) {
    constructor_validate_and_infer_types();
}

void ExtScaleAdd::validate_and_infer_types() {
    NODE_VALIDATION_CHECK(this, get_input_size() == 1, "ExtScaleAdd expects exactly one input");
    const auto& et = get_input_element_type(0);
    NODE_VALIDATION_CHECK(this,
                          et == ov::element::f32 || et == ov::element::f16 || et.is_dynamic(),
                          "ExtScaleAdd supports f32 and f16 inputs only, got ",
                          et);
    set_output_type(0, et, get_input_partial_shape(0));
}

bool ExtScaleAdd::visit_attributes(ov::AttributeVisitor& visitor) {
    visitor.on_attribute("alpha", m_alpha);
    visitor.on_attribute("beta", m_beta);
    visitor.on_attribute("relu", m_relu);
    return true;
}

std::shared_ptr<ov::Node> ExtScaleAdd::clone_with_new_inputs(const ov::OutputVector& new_args) const {
    check_new_args_count(this, new_args);
    return std::make_shared<ExtScaleAdd>(new_args.at(0), m_alpha, m_beta, m_relu);
}

}  // namespace ov::op::extension::ve1
