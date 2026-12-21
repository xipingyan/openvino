// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/extension/dev/ops/ve1/block_sparse_attention.hpp"

#include "openvino/core/validation_util.hpp"
#include "ops/common/block_sparse_attention_evaluate.hpp"
#include "ops/common/block_sparse_attention_shape_inference.hpp"
#include "ops/common/shape_infer_utils.hpp"

namespace ov::op::extension::ve1 {

BlockSparseAttention::BlockSparseAttention(const Output<Node>& query,
                                           const Output<Node>& key,
                                           const Output<Node>& value,
                                           const Output<Node>& block_mask,
                                           const Output<Node>& scale,
                                           int64_t block_size_q,
                                           int64_t block_size_kv,
                                           bool causal)
    : Op({query, key, value, block_mask, scale}),
      m_causal(causal),
      m_block_size_q(block_size_q),
      m_block_size_kv(block_size_kv) {
    constructor_validate_and_infer_types();
}

void BlockSparseAttention::validate_and_infer_types() {
    OV_OP_SCOPE(BlockSparseAttention_validate_and_infer_types);

    // Fixed arity: [query, key, value, block_mask, scale]. The dual-source forms are separate ops
    // (DualSourceBlockSparseAttention, BlockSparseAttentionWithCacheWrite).
    NODE_VALIDATION_CHECK(this,
                          get_input_size() == kInputs,
                          "BlockSparseAttention expects 5 inputs (query, key, value, block_mask, scale), but it has ",
                          get_input_size(),
                          ". The dual-source forms are DualSourceBlockSparseAttention and "
                          "BlockSparseAttentionWithCacheWrite.");
    NODE_VALIDATION_CHECK(this, m_block_size_q > 0, "block_size_q must be positive, got: ", m_block_size_q);
    NODE_VALIDATION_CHECK(this, m_block_size_kv > 0, "block_size_kv must be positive, got: ", m_block_size_kv);

    input_check(this, QUERY, "query", {4});
    input_check(this, KEY, "key", {4});
    input_check(this, VALUE, "value", {4});
    input_check(this, BLOCK_MASK, "block_mask", {4});
    input_check(this, SCALE, "scale", {0});

    // `element::u8` is accepted alongside `element::boolean`: plugins (e.g. intel_gpu's
    // ConvertPrecision pass) may rewrite `boolean` block_mask edges to `u8` ahead of this op's
    // own validation, and both types share the same one-byte-per-element 0/1 layout the reference
    // and GPU kernels read as raw bytes.
    const auto& mask_type = get_input_element_type(BLOCK_MASK);
    NODE_VALIDATION_CHECK(this,
                          mask_type.is_dynamic() || mask_type == element::boolean || mask_type == element::u8,
                          "BlockSparseAttention expects a boolean (or u8) block_mask element type.");

    auto out_type = get_input_element_type(QUERY);
    for (size_t i = KEY; i < kInputs; ++i) {
        if (i == BLOCK_MASK) {
            continue;  // block_mask is boolean, excluded from the merged compute (float) dtype.
        }
        NODE_VALIDATION_CHECK(this,
                              element::Type::merge(out_type, out_type, get_input_element_type(i)),
                              "Mixed input types are not supported.");
    }
    NODE_VALIDATION_CHECK(this,
                          out_type.is_real() || out_type.is_dynamic(),
                          "The element type of query/key/value/scale must be floating-point.");

    const auto output_shapes = shape_infer(this, node_input_partial_shapes(*this));
    set_output_type(0, out_type, output_shapes[0]);
}

bool BlockSparseAttention::visit_attributes(AttributeVisitor& visitor) {
    OV_OP_SCOPE(BlockSparseAttention_visit_attributes);
    visitor.on_attribute("causal", m_causal);
    visitor.on_attribute("block_size_q", m_block_size_q);
    visitor.on_attribute("block_size_kv", m_block_size_kv);
    return true;
}

std::shared_ptr<ov::Node> BlockSparseAttention::clone_with_new_inputs(const ov::OutputVector& new_args) const {
    OV_OP_SCOPE(BlockSparseAttention_clone_with_new_inputs);
    check_new_args_count(this, new_args);
    return std::make_shared<BlockSparseAttention>(new_args.at(QUERY),
                                                  new_args.at(KEY),
                                                  new_args.at(VALUE),
                                                  new_args.at(BLOCK_MASK),
                                                  new_args.at(SCALE),
                                                  m_block_size_q,
                                                  m_block_size_kv,
                                                  m_causal);
}

bool BlockSparseAttention::has_evaluate() const {
    OV_OP_SCOPE(BlockSparseAttention_has_evaluate);
    switch (get_input_element_type(QUERY)) {
    case element::f32:
    case element::f16:
    case element::bf16:
        return true;
    default:
        return false;
    }
}

bool BlockSparseAttention::evaluate(ov::TensorVector& outputs, const ov::TensorVector& inputs) const {
    OV_OP_SCOPE(BlockSparseAttention_evaluate);
    OPENVINO_ASSERT(inputs.size() == kInputs && outputs.size() == 1,
                    "BlockSparseAttention::evaluate: unexpected input count");
    return evaluate_block_sparse_attention(inputs,
                                           outputs,
                                           false,
                                           static_cast<size_t>(m_block_size_q),
                                           static_cast<size_t>(m_block_size_kv),
                                           m_causal);
}

}  // namespace ov::op::extension::ve1
