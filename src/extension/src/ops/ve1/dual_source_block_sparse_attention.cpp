// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/extension/dev/ops/ve1/dual_source_block_sparse_attention.hpp"

#include "openvino/core/validation_util.hpp"
#include "ops/common/block_sparse_attention_evaluate.hpp"
#include "ops/common/block_sparse_attention_shape_inference.hpp"
#include "ops/common/shape_infer_utils.hpp"

namespace ov::op::extension::ve1 {

DualSourceBlockSparseAttention::DualSourceBlockSparseAttention(const Output<Node>& query,
                                                               const Output<Node>& key_cache,
                                                               const Output<Node>& value_cache,
                                                               const Output<Node>& key_cur,
                                                               const Output<Node>& value_cur,
                                                               const Output<Node>& block_mask,
                                                               const Output<Node>& scale,
                                                               int64_t block_size_q,
                                                               int64_t block_size_kv,
                                                               bool causal)
    : Op({query, key_cache, value_cache, key_cur, value_cur, block_mask, scale}),
      m_causal(causal),
      m_block_size_q(block_size_q),
      m_block_size_kv(block_size_kv) {
    constructor_validate_and_infer_types();
}

void DualSourceBlockSparseAttention::validate_and_infer_types() {
    OV_OP_SCOPE(DualSourceBlockSparseAttention_validate_and_infer_types);

    NODE_VALIDATION_CHECK(this,
                          get_input_size() == kInputs,
                          "DualSourceBlockSparseAttention expects 7 inputs (query, key_cache, value_cache, key_cur, "
                          "value_cur, block_mask, scale), but it has ",
                          get_input_size());
    NODE_VALIDATION_CHECK(this, m_block_size_q > 0, "block_size_q must be positive, got: ", m_block_size_q);
    NODE_VALIDATION_CHECK(this, m_block_size_kv > 0, "block_size_kv must be positive, got: ", m_block_size_kv);

    input_check(this, QUERY, "query", {4});
    input_check(this, KEY_CACHE, "key_cache", {4});
    input_check(this, VALUE_CACHE, "value_cache", {4});
    input_check(this, KEY_CUR, "key_cur", {4});
    input_check(this, VALUE_CUR, "value_cur", {4});
    input_check(this, BLOCK_MASK, "block_mask", {4});
    input_check(this, SCALE, "scale", {0});

    // See BlockSparseAttention::validate_and_infer_types() for the u8 mask convention. There is no compressed (u8)
    // cache: every source must be floating-point.
    const auto& mask_type = get_input_element_type(BLOCK_MASK);
    NODE_VALIDATION_CHECK(this,
                          mask_type.is_dynamic() || mask_type == element::boolean || mask_type == element::u8,
                          "DualSourceBlockSparseAttention expects a boolean (or u8) block_mask element type.");

    auto out_type = get_input_element_type(QUERY);
    for (size_t i = KEY_CACHE; i < kInputs; ++i) {
        if (i == BLOCK_MASK) {
            continue;
        }
        NODE_VALIDATION_CHECK(this,
                              element::Type::merge(out_type, out_type, get_input_element_type(i)),
                              "Mixed input types are not supported.");
    }
    NODE_VALIDATION_CHECK(this,
                          out_type.is_real() || out_type.is_dynamic(),
                          "The element type of query/key_c*/value_c*/scale must be floating-point.");

    const auto output_shapes = shape_infer(this, node_input_partial_shapes(*this));
    set_output_type(0, out_type, output_shapes[0]);
}

bool DualSourceBlockSparseAttention::visit_attributes(AttributeVisitor& visitor) {
    OV_OP_SCOPE(DualSourceBlockSparseAttention_visit_attributes);
    visitor.on_attribute("causal", m_causal);
    visitor.on_attribute("block_size_q", m_block_size_q);
    visitor.on_attribute("block_size_kv", m_block_size_kv);
    return true;
}

std::shared_ptr<ov::Node> DualSourceBlockSparseAttention::clone_with_new_inputs(
    const ov::OutputVector& new_args) const {
    OV_OP_SCOPE(DualSourceBlockSparseAttention_clone_with_new_inputs);
    check_new_args_count(this, new_args);
    return std::make_shared<DualSourceBlockSparseAttention>(new_args.at(QUERY),
                                                            new_args.at(KEY_CACHE),
                                                            new_args.at(VALUE_CACHE),
                                                            new_args.at(KEY_CUR),
                                                            new_args.at(VALUE_CUR),
                                                            new_args.at(BLOCK_MASK),
                                                            new_args.at(SCALE),
                                                            m_block_size_q,
                                                            m_block_size_kv,
                                                            m_causal);
}

bool DualSourceBlockSparseAttention::has_evaluate() const {
    OV_OP_SCOPE(DualSourceBlockSparseAttention_has_evaluate);
    switch (get_input_element_type(QUERY)) {
    case element::f32:
    case element::f16:
    case element::bf16:
        return true;
    default:
        return false;
    }
}

bool DualSourceBlockSparseAttention::evaluate(ov::TensorVector& outputs, const ov::TensorVector& inputs) const {
    OV_OP_SCOPE(DualSourceBlockSparseAttention_evaluate);
    OPENVINO_ASSERT(inputs.size() == kInputs && outputs.size() == 1,
                    "DualSourceBlockSparseAttention::evaluate: unexpected input count");
    return evaluate_block_sparse_attention(inputs,
                                           outputs,
                                           true,
                                           static_cast<size_t>(m_block_size_q),
                                           static_cast<size_t>(m_block_size_kv),
                                           m_causal);
}

}  // namespace ov::op::extension::ve1
