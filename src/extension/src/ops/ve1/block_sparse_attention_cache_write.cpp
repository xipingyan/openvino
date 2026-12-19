// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/extension/dev/ops/ve1/block_sparse_attention_cache_write.hpp"

#include "openvino/extension/dev/ops/ve1/block_sparse_attention.hpp"
#include "ops/common/block_sparse_attention_shape_inference.hpp"
#include "ops/common/shape_infer_utils.hpp"

namespace ov::op::extension::ve1 {

namespace {

// Must match the packing constants of src/ops/ve1/block_sparse_attention.cpp (kByTokenMetaWidth /
// kByChannelGroupSize): both files convert the physical (packed) cache last dim back to the logical
// head size before shape inference.
constexpr int64_t kByTokenMetaWidth = 4;
constexpr int64_t kByChannelGroupSize = 16;

}  // namespace

// ---------------------------------------------------------------------------------------------------
// BlockSparseAttentionWithCacheWrite (dual source, INOUT KV cache write-back)
// ---------------------------------------------------------------------------------------------------

BlockSparseAttentionWithCacheWrite::BlockSparseAttentionWithCacheWrite(const Output<Node>& query,
                                                                       const Output<Node>& key_cache,
                                                                       const Output<Node>& value_cache,
                                                                       const Output<Node>& key_cur,
                                                                       const Output<Node>& value_cur,
                                                                       const Output<Node>& block_mask,
                                                                       const Output<Node>& write_indices,
                                                                       int64_t block_size_q,
                                                                       int64_t block_size_kv,
                                                                       bool causal,
                                                                       bool key_cache_by_channel)
    : Op({query, key_cache, value_cache, key_cur, value_cur, block_mask, write_indices}),
      m_causal(causal),
      m_block_size_q(block_size_q),
      m_block_size_kv(block_size_kv),
      m_key_cache_by_channel(key_cache_by_channel) {
    constructor_validate_and_infer_types();
}

BlockSparseAttentionWithCacheWrite::BlockSparseAttentionWithCacheWrite(const Output<Node>& query,
                                                                       const Output<Node>& key_cache,
                                                                       const Output<Node>& value_cache,
                                                                       const Output<Node>& key_cur,
                                                                       const Output<Node>& value_cur,
                                                                       const Output<Node>& block_mask,
                                                                       const Output<Node>& scale,
                                                                       const Output<Node>& write_indices,
                                                                       int64_t block_size_q,
                                                                       int64_t block_size_kv,
                                                                       bool causal,
                                                                       bool key_cache_by_channel)
    : Op({query, key_cache, value_cache, key_cur, value_cur, block_mask, scale, write_indices}),
      m_causal(causal),
      m_block_size_q(block_size_q),
      m_block_size_kv(block_size_kv),
      m_key_cache_by_channel(key_cache_by_channel) {
    constructor_validate_and_infer_types();
}

void BlockSparseAttentionWithCacheWrite::validate_and_infer_types() {
    OV_OP_SCOPE(BlockSparseAttentionWithCacheWrite_validate_and_infer_types);

    // Fixed arity (R31-6): 7 inputs without `scale`, 8 with it (the trailing `write_indices` always last).
    const auto& input_size = get_input_size();
    NODE_VALIDATION_CHECK(this,
                          input_size == kInputsNoScale || input_size == kInputsWithScale,
                          "BlockSparseAttentionWithCacheWrite expects 7 inputs (query, key_cache, value_cache, "
                          "key_cur, value_cur, block_mask, write_indices) or 8 inputs with an explicit scale before "
                          "write_indices, but it has ",
                          input_size);
    NODE_VALIDATION_CHECK(this, m_block_size_q > 0, "block_size_q must be positive, got: ", m_block_size_q);
    NODE_VALIDATION_CHECK(this, m_block_size_kv > 0, "block_size_kv must be positive, got: ", m_block_size_kv);

    const size_t mask_idx = BLOCK_MASK;
    const size_t write_idx = write_indices_idx();
    const bool scale_input = has_scale();

    input_check(this, QUERY, "query", {4});
    input_check(this, KEY_CACHE, "key_cache", {4});
    input_check(this, VALUE_CACHE, "value_cache", {4});
    input_check(this, KEY_CUR, "key_cur", {4});
    input_check(this, VALUE_CUR, "value_cur", {4});
    input_check(this, mask_idx, "block_mask", {4});
    if (scale_input) {
        input_check(this, SCALE, "scale", {0});
    }
    input_check(this, write_idx, "write_indices", {1});
    const auto& write_indices_type = get_input_element_type(write_idx);
    NODE_VALIDATION_CHECK(this,
                          write_indices_type.is_dynamic() || write_indices_type == element::i32 ||
                              write_indices_type == element::i64,
                          "BlockSparseAttentionWithCacheWrite expects an i32 or i64 write_indices element type.");

    // See BlockSparseAttention::validate_and_infer_types() for the u8 mask and int8-cache conventions.
    const auto& mask_type = get_input_element_type(mask_idx);
    NODE_VALIDATION_CHECK(this,
                          mask_type.is_dynamic() || mask_type == element::boolean || mask_type == element::u8,
                          "BlockSparseAttentionWithCacheWrite expects a boolean (or u8) block_mask element type.");

    const bool compressed = get_input_element_type(KEY_CACHE) == element::u8;
    if (compressed) {
        NODE_VALIDATION_CHECK(this,
                              get_input_element_type(VALUE_CACHE) == element::u8,
                              "BlockSparseAttentionWithCacheWrite expects value_cache to be u8 whenever key_cache "
                              "is (int8 KV-cache compresses key_cache/value_cache together).");
    }

    auto out_type = get_input_element_type(QUERY);
    for (size_t i = KEY_CACHE; i < input_size; ++i) {
        if (i == mask_idx || i == write_idx || (compressed && (i == KEY_CACHE || i == VALUE_CACHE))) {
            continue;
        }
        NODE_VALIDATION_CHECK(this,
                              element::Type::merge(out_type, out_type, get_input_element_type(i)),
                              "Mixed input types are not supported.");
    }
    NODE_VALIDATION_CHECK(this,
                          out_type.is_real() || out_type.is_dynamic(),
                          "The element type of query/key_c*/value_c*/scale must be floating-point.");

    auto input_shapes = node_input_partial_shapes(*this);
    if (compressed) {
        // Same physical -> logical last-dim conversion as BlockSparseAttention (see its comment).
        for (size_t idx : {KEY_CACHE, VALUE_CACHE}) {
            auto& shape = input_shapes[idx];
            if (shape.rank().is_static() && shape.rank().get_length() == 4 && shape[3].is_static()) {
                const int64_t physical = shape[3].get_length();
                const bool by_channel = (idx == KEY_CACHE) && m_key_cache_by_channel;
                if (by_channel) {
                    NODE_VALIDATION_CHECK(
                        this,
                        (physical * kByChannelGroupSize) % (kByChannelGroupSize + kByTokenMetaWidth) == 0,
                        "BlockSparseAttentionWithCacheWrite: key_cache's last dim (",
                        physical,
                        ") is not consistent with a BY_CHANNEL-packed logical head size (group size ",
                        kByChannelGroupSize,
                        ")");
                    shape[3] = Dimension(physical * kByChannelGroupSize / (kByChannelGroupSize + kByTokenMetaWidth));
                } else {
                    shape[3] = Dimension(physical - kByTokenMetaWidth);
                }
            }
        }
    }
    // `write_indices` never affects the output shape (it only names where the update is scattered), so
    // the shared shape inference of the dual-source form sees the 6/7-input prefix only.
    const std::vector<ov::PartialShape> shape_inputs(
        input_shapes.begin(),
        input_shapes.begin() + static_cast<std::ptrdiff_t>(scale_input ? BlockSparseAttention::kDualSourceInputsWithScale
                                                                      : BlockSparseAttention::kDualSourceInputs));
    const auto output_shapes = shape_infer(this, shape_inputs);
    set_output_type(0, out_type, output_shapes[0]);
}

bool BlockSparseAttentionWithCacheWrite::visit_attributes(AttributeVisitor& visitor) {
    OV_OP_SCOPE(BlockSparseAttentionWithCacheWrite_visit_attributes);
    visitor.on_attribute("causal", m_causal);
    visitor.on_attribute("block_size_q", m_block_size_q);
    visitor.on_attribute("block_size_kv", m_block_size_kv);
    visitor.on_attribute("key_cache_by_channel", m_key_cache_by_channel);
    return true;
}

std::shared_ptr<ov::Node> BlockSparseAttentionWithCacheWrite::clone_with_new_inputs(
    const ov::OutputVector& new_args) const {
    OV_OP_SCOPE(BlockSparseAttentionWithCacheWrite_clone_with_new_inputs);
    check_new_args_count(this, new_args);
    if (new_args.size() == kInputsWithScale) {
        return std::make_shared<BlockSparseAttentionWithCacheWrite>(new_args.at(0),
                                                                    new_args.at(1),
                                                                    new_args.at(2),
                                                                    new_args.at(3),
                                                                    new_args.at(4),
                                                                    new_args.at(5),
                                                                    new_args.at(6),
                                                                    new_args.at(7),
                                                                    m_block_size_q,
                                                                    m_block_size_kv,
                                                                    m_causal,
                                                                    m_key_cache_by_channel);
    }
    return std::make_shared<BlockSparseAttentionWithCacheWrite>(new_args.at(0),
                                                                new_args.at(1),
                                                                new_args.at(2),
                                                                new_args.at(3),
                                                                new_args.at(4),
                                                                new_args.at(5),
                                                                new_args.at(6),
                                                                m_block_size_q,
                                                                m_block_size_kv,
                                                                m_causal,
                                                                m_key_cache_by_channel);
}

bool BlockSparseAttentionWithCacheWrite::has_evaluate() const {
    OV_OP_SCOPE(BlockSparseAttentionWithCacheWrite_has_evaluate);
    // There is no host reference for the in-place KV-cache write-back (a GPU-side physical-memory side
    // effect), and the int8-cache layout has none either: a reference execution would silently leave
    // the cache stale, so it fails explicitly instead. Verify cache persistence at the functional/GPU
    // level (a device-bound RemoteTensor, as FlashVSR's streaming runtime exercises).
    return false;
}

int64_t BlockSparseAttentionWithCacheWrite::get_packed_cache_last_dim(int64_t head_dim,
                                                                     bool compressed,
                                                                     bool by_channel) {
    return BlockSparseAttention::get_packed_cache_last_dim(head_dim, compressed, by_channel);
}

}  // namespace ov::op::extension::ve1
