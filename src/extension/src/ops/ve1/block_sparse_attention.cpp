// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/extension/dev/ops/ve1/block_sparse_attention.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

#include "openvino/core/type/element_type_traits.hpp"
#include "openvino/core/validation_util.hpp"
#include "ops/common/block_sparse_attention_shape_inference.hpp"
#include "ops/common/shape_infer_utils.hpp"
#include "ops/reference/block_sparse_attention.hpp"

namespace {

// int8 KV-cache packing (see BlockSparseAttention::validate_and_infer_types()'s compression doc
// comment and BlockSparseAttention::get_packed_cache_last_dim()): BY_TOKEN appends a fixed packed
// (f16 scale, f16 zero-point) pair per token, kByTokenMetaWidth `u8` bytes wide; BY_CHANNEL appends
// one such pair per channel per kByChannelGroupSize-token group instead, so its total width scales
// with the logical head size rather than staying fixed.
constexpr int64_t kByTokenMetaWidth = 4;
constexpr int64_t kByChannelGroupSize = 16;

// Validates input rank. Dynamic rank always passes.
void input_check(const ov::Node* node,
                 size_t idx,
                 std::string_view input_name,
                 std::initializer_list<ov::Rank> allowed_ranks) {
    const auto& rank = node->get_input_partial_shape(idx).rank();
    NODE_VALIDATION_CHECK(node,
                          rank.is_dynamic() || ov::util::is_rank_compatible_any_of(rank, allowed_ranks),
                          "Rank of `",
                          input_name,
                          "` input is not compatible with the expected rank, got: ",
                          rank,
                          ".");
}

template <typename T>
void evaluate_block_sparse_attention(const T* query,
                                     const T* key,
                                     const T* value,
                                     const char* block_mask,
                                     T* output,
                                     size_t B,
                                     size_t Lq,
                                     size_t Lk,
                                     size_t Hq,
                                     size_t Hkv,
                                     size_t E,
                                     size_t Ev,
                                     size_t Bm,
                                     size_t Hm,
                                     size_t block_size_q,
                                     size_t block_size_kv,
                                     float scale,
                                     bool causal) {
    ov::op::extension::reference::block_sparse_attention<T>(query,
                                                            key,
                                                            value,
                                                            block_mask,
                                                            output,
                                                            B,
                                                            Lq,
                                                            Lk,
                                                            Hq,
                                                            Hkv,
                                                            E,
                                                            Ev,
                                                            Bm,
                                                            Hm,
                                                            block_size_q,
                                                            block_size_kv,
                                                            scale,
                                                            causal);
}

// Dual-source evaluate(): logically concatenates cache+cur along the sequence axis into a
// temporary contiguous buffer, then defers to the same single-source reference used above --
// mirrors the aboutSHW multisource test suite's own oracle construction
// (`k = torch.cat([k_cache, k_cur], dim=2)`), which is the only place "concatenate cache+cur" ever
// happens for this op: the real GPU kernel never materializes it (see the op's class doc comment).
template <typename T>
void evaluate_block_sparse_attention_multisource(const T* query,
                                                 const T* key_cache,
                                                 const T* value_cache,
                                                 const T* key_cur,
                                                 const T* value_cur,
                                                 const char* block_mask,
                                                 T* output,
                                                 size_t B,
                                                 size_t Lq,
                                                 size_t Lk_cache,
                                                 size_t Lk_cur,
                                                 size_t Hq,
                                                 size_t Hkv,
                                                 size_t E,
                                                 size_t Ev,
                                                 size_t Bm,
                                                 size_t Hm,
                                                 size_t block_size_q,
                                                 size_t block_size_kv,
                                                 float scale,
                                                 bool causal) {
    const size_t Lk = Lk_cache + Lk_cur;
    std::vector<T> key_cat(B * Lk * Hkv * E);
    std::vector<T> value_cat(B * Lk * Hkv * Ev);
    for (size_t b = 0; b < B; ++b) {
        std::copy_n(key_cache + b * Lk_cache * Hkv * E, Lk_cache * Hkv * E, key_cat.data() + b * Lk * Hkv * E);
        std::copy_n(key_cur + b * Lk_cur * Hkv * E, Lk_cur * Hkv * E, key_cat.data() + (b * Lk + Lk_cache) * Hkv * E);
        std::copy_n(value_cache + b * Lk_cache * Hkv * Ev, Lk_cache * Hkv * Ev, value_cat.data() + b * Lk * Hkv * Ev);
        std::copy_n(value_cur + b * Lk_cur * Hkv * Ev,
                    Lk_cur * Hkv * Ev,
                    value_cat.data() + (b * Lk + Lk_cache) * Hkv * Ev);
    }
    evaluate_block_sparse_attention<T>(query,
                                       key_cat.data(),
                                       value_cat.data(),
                                       block_mask,
                                       output,
                                       B,
                                       Lq,
                                       Lk,
                                       Hq,
                                       Hkv,
                                       E,
                                       Ev,
                                       Bm,
                                       Hm,
                                       block_size_q,
                                       block_size_kv,
                                       scale,
                                       causal);
}

}  // namespace

namespace ov::op::extension::ve1 {

BlockSparseAttention::BlockSparseAttention(const Output<Node>& query,
                                           const Output<Node>& key,
                                           const Output<Node>& value,
                                           const Output<Node>& block_mask,
                                           int64_t block_size_q,
                                           int64_t block_size_kv,
                                           bool causal)
    : Op({query, key, value, block_mask}),
      m_causal(causal),
      m_block_size_q(block_size_q),
      m_block_size_kv(block_size_kv) {
    constructor_validate_and_infer_types();
}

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

BlockSparseAttention::BlockSparseAttention(const Output<Node>& query,
                                           const Output<Node>& key_cache,
                                           const Output<Node>& value_cache,
                                           const Output<Node>& key_cur,
                                           const Output<Node>& value_cur,
                                           const Output<Node>& block_mask,
                                           int64_t block_size_q,
                                           int64_t block_size_kv,
                                           bool causal,
                                           bool key_cache_by_channel)
    : Op({query, key_cache, value_cache, key_cur, value_cur, block_mask}),
      m_causal(causal),
      m_block_size_q(block_size_q),
      m_block_size_kv(block_size_kv),
      m_key_cache_by_channel(key_cache_by_channel) {
    constructor_validate_and_infer_types();
}

BlockSparseAttention::BlockSparseAttention(const Output<Node>& query,
                                           const Output<Node>& key_cache,
                                           const Output<Node>& value_cache,
                                           const Output<Node>& key_cur,
                                           const Output<Node>& value_cur,
                                           const Output<Node>& block_mask,
                                           const Output<Node>& scale,
                                           int64_t block_size_q,
                                           int64_t block_size_kv,
                                           bool causal,
                                           bool key_cache_by_channel)
    : Op({query, key_cache, value_cache, key_cur, value_cur, block_mask, scale}),
      m_causal(causal),
      m_block_size_q(block_size_q),
      m_block_size_kv(block_size_kv),
      m_key_cache_by_channel(key_cache_by_channel) {
    constructor_validate_and_infer_types();
}

BlockSparseAttention::BlockSparseAttention(const Output<Node>& query,
                                           const Output<Node>& key_cache,
                                           const Output<Node>& value_cache,
                                           const Output<Node>& key_cur,
                                           const Output<Node>& value_cur,
                                           const Output<Node>& block_mask,
                                           const Output<Node>& write_indices,
                                           int64_t block_size_q,
                                           int64_t block_size_kv,
                                           bool causal,
                                           bool write_to_cache,
                                           bool key_cache_by_channel)
    : Op({query, key_cache, value_cache, key_cur, value_cur, block_mask, write_indices}),
      m_causal(causal),
      m_block_size_q(block_size_q),
      m_block_size_kv(block_size_kv),
      m_write_to_cache(write_to_cache),
      m_key_cache_by_channel(key_cache_by_channel) {
    constructor_validate_and_infer_types();
}

BlockSparseAttention::BlockSparseAttention(const Output<Node>& query,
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
                                           bool write_to_cache,
                                           bool key_cache_by_channel)
    : Op({query, key_cache, value_cache, key_cur, value_cur, block_mask, scale, write_indices}),
      m_causal(causal),
      m_block_size_q(block_size_q),
      m_block_size_kv(block_size_kv),
      m_write_to_cache(write_to_cache),
      m_key_cache_by_channel(key_cache_by_channel) {
    constructor_validate_and_infer_types();
}

void BlockSparseAttention::validate_and_infer_types() {
    OV_OP_SCOPE(BlockSparseAttention_validate_and_infer_types);

    const auto& input_size = get_input_size();
    NODE_VALIDATION_CHECK(this,
                          input_size == 4 || input_size == 5 || input_size == 6 || input_size == 7 || input_size == 8,
                          "BlockSparseAttention expects 4, 5, 6, 7, or 8 inputs, but it has ",
                          input_size);
    NODE_VALIDATION_CHECK(this, m_block_size_q > 0, "block_size_q must be positive, got: ", m_block_size_q);
    NODE_VALIDATION_CHECK(this, m_block_size_kv > 0, "block_size_kv must be positive, got: ", m_block_size_kv);

    // Dual-source layout: [query, key_cache, value_cache, key_cur, value_cur, block_mask(, scale)]
    // (6/7 inputs), optionally followed by a trailing `write_indices` input (7/8 inputs total) --
    // see the dual-source constructors' doc comments. Unlike an earlier revision of this design,
    // there is no separate `cache_k`/`cache_v` input: the write-back target IS `key_cache`/
    // `value_cache` (mirroring PagedAttention's own `key_cache`/`value_cache`, which likewise serve
    // as both the attention read source and the in-place write target -- see the class doc comment).
    // `m_write_to_cache` (set directly by the constructor used, not inferred from input count) is
    // what disambiguates a 7-input write-back op (no scale) from a 7-input no-write-back op (with
    // scale) -- input count alone is deliberately ambiguous between those two cases, same as
    // `has_scale` below already has to be for the no-write-back 6/7 split.
    //
    // Form table (the single source of truth; BlockSparseAttentionProvider::validate() enforces the
    // identical table, see docs/ops/block_sparse_attention.md):
    //   write_to_cache=false : 4/5 inputs (single-source, optional scale), 6/7 inputs (dual-source, optional scale)
    //   write_to_cache=true  : 7/8 inputs (dual-source + trailing write_indices, optional scale)
    // Every other (input count, write_to_cache) combination is rejected instead of silently ignoring inputs.
    const bool multisource = input_size >= 6;
    const bool write = m_write_to_cache;
    NODE_VALIDATION_CHECK(this,
                          write ? (input_size == 7 || input_size == 8) : input_size <= 7,
                          "BlockSparseAttention: unsupported combination of ",
                          input_size,
                          " inputs and write_to_cache=",
                          write ? "true" : "false",
                          ". Supported forms: 4/5/6/7 inputs without write_to_cache, 7/8 inputs with write_to_cache "
                          "(dual-source (cache+cur) form with a trailing write_indices input).");
    // Sentinel equal to `input_size` (never matched by `i < input_size` below) when !write.
    const size_t write_idx = write ? input_size - 1 : input_size;
    const size_t effective_size = write ? input_size - 1 : input_size;
    const size_t mask_idx = multisource ? 5 : 3;
    const bool has_scale = effective_size == 5 || effective_size == 7;
    const size_t scale_idx = multisource ? 6 : 4;

    input_check(this, 0, "query", {4});
    if (multisource) {
        input_check(this, 1, "key_cache", {4});
        input_check(this, 2, "value_cache", {4});
        input_check(this, 3, "key_cur", {4});
        input_check(this, 4, "value_cur", {4});
    } else {
        input_check(this, 1, "key", {4});
        input_check(this, 2, "value", {4});
    }
    input_check(this, mask_idx, "block_mask", {4});
    if (has_scale) {
        input_check(this, scale_idx, "scale", {0});
    }
    if (write) {
        input_check(this, write_idx, "write_indices", {1});
        const auto& write_indices_type = get_input_element_type(write_idx);
        NODE_VALIDATION_CHECK(
            this,
            write_indices_type.is_dynamic() || write_indices_type == element::i32 || write_indices_type == element::i64,
            "BlockSparseAttention expects an i32 or i64 write_indices element type.");
    }

    // `element::u8` is accepted alongside `element::boolean`: plugins (e.g. intel_gpu's
    // ConvertPrecision pass) may rewrite `boolean` block_mask edges to `u8` ahead of this op's
    // own validation, and both types share the same one-byte-per-element 0/1 layout the reference
    // and GPU kernels read as raw bytes.
    const auto& mask_type = get_input_element_type(mask_idx);
    NODE_VALIDATION_CHECK(this,
                          mask_type.is_dynamic() || mask_type == element::boolean || mask_type == element::u8,
                          "BlockSparseAttention expects a boolean (or u8) block_mask element type.");

    // int8 KV-cache: `key_cache`/`value_cache` may be `u8` instead of floating-point when this is
    // the dual-source write-back form -- the GPU kernel packs a per-(token, kv_head) affine
    // scale/zero-point pair directly into the tail of each `u8` entry's own (enlarged) last
    // dimension (see cache_write_stage() and prefill_multisource_stage() in
    // block_sparse_attention_provider.cpp), rather than requiring separate scale/zp inputs -- this keeps
    // `key_cache`/`value_cache` as the op's only cache-related inputs, matching
    // PagedAttention's own dtype-driven compression signal (`key_cache`/`value_cache`'s own
    // `element_type`, nothing else) and preserving the single Parameter/RemoteTensor FlashVSR's
    // cache manager already binds per cache tensor. Compressed-or-not is detected purely from dtype
    // (`key_cache`/`value_cache` are compressed together (both `u8`) or not at all); which affine
    // quantization GRANULARITY applies, BY_TOKEN vs BY_CHANNEL, is a separate attribute
    // (`m_key_cache_by_channel`/`get_key_cache_by_channel()`) since dtype alone cannot express it --
    // `value_cache` always stays BY_TOKEN when compressed (see `get_key_cache_by_channel()`'s doc
    // comment), mirroring PagedAttention's own K-only by-channel convention.
    const bool compressed = multisource && get_input_element_type(1) == element::u8;
    if (compressed) {
        NODE_VALIDATION_CHECK(this,
                              write,
                              "BlockSparseAttention: int8 (u8) key_cache/value_cache is only supported together with "
                              "write_to_cache (the write-back form).");
        NODE_VALIDATION_CHECK(this,
                              get_input_element_type(2) == element::u8,
                              "BlockSparseAttention expects value_cache to be u8 whenever key_cache "
                              "is (int8 KV-cache compresses key_cache/value_cache together).");
    }

    auto out_type = get_input_element_type(0);
    for (size_t i = 1; i < input_size; ++i) {
        if (i == mask_idx || i == write_idx || (compressed && (i == 1 || i == 2))) {
            continue;  // block_mask is boolean, write_indices is i32/i64, key_cache/value_cache are
                       // u8 when compressed -- all excluded from the merged compute (float) dtype.
        }
        NODE_VALIDATION_CHECK(this,
                              element::Type::merge(out_type, out_type, get_input_element_type(i)),
                              "Mixed input types are not supported.");
    }
    NODE_VALIDATION_CHECK(this,
                          out_type.is_real() || out_type.is_dynamic(),
                          "The element type of query/key/value/scale must be floating-point.");

    auto input_shapes = ov::util::get_node_input_partial_shapes(*this);
    if (compressed) {
        // key_cache/value_cache's own last dimension is wider than its logical E/Ev (room for the
        // packed scale/zp metadata -- see the compression doc comment above); shape_infer()
        // cross-validates key_cache/value_cache's last dim against query's E, so it must see the
        // LOGICAL width here, not the physical (packed) one. This is the inverse of
        // get_packed_cache_last_dim() (logical -> physical); see that function's doc comment and
        // kByTokenMetaWidth/kByChannelGroupSize's doc comment above for the packing formula itself.
        for (size_t idx : {static_cast<size_t>(1), static_cast<size_t>(2)}) {
            auto& shape = input_shapes[idx];
            if (shape.rank().is_static() && shape.rank().get_length() == 4 && shape[3].is_static()) {
                const int64_t physical = shape[3].get_length();
                const bool by_channel = (idx == 1) && m_key_cache_by_channel;
                if (by_channel) {
                    NODE_VALIDATION_CHECK(
                        this,
                        (physical * kByChannelGroupSize) % (kByChannelGroupSize + kByTokenMetaWidth) == 0,
                        "BlockSparseAttention: key_cache's last dim (",
                        physical,
                        ") is not consistent with a BY_CHANNEL-packed logical head size "
                        "(group size ",
                        kByChannelGroupSize,
                        ")");
                    shape[3] = Dimension(physical * kByChannelGroupSize / (kByChannelGroupSize + kByTokenMetaWidth));
                } else {
                    shape[3] = Dimension(physical - kByTokenMetaWidth);
                }
            }
        }
    }
    const auto output_shapes = shape_infer(this, input_shapes);
    set_output_type(0, out_type, output_shapes[0]);
}

bool BlockSparseAttention::visit_attributes(AttributeVisitor& visitor) {
    OV_OP_SCOPE(BlockSparseAttention_visit_attributes);
    visitor.on_attribute("causal", m_causal);
    visitor.on_attribute("block_size_q", m_block_size_q);
    visitor.on_attribute("block_size_kv", m_block_size_kv);
    visitor.on_attribute("write_to_cache", m_write_to_cache);
    visitor.on_attribute("key_cache_by_channel", m_key_cache_by_channel);
    return true;
}

std::shared_ptr<ov::Node> BlockSparseAttention::clone_with_new_inputs(const ov::OutputVector& new_args) const {
    OV_OP_SCOPE(BlockSparseAttention_clone_with_new_inputs);
    check_new_args_count(this, new_args);
    // Unlike the other cases below, 7 inputs is genuinely ambiguous between "dual-source + scale,
    // no write-back" and "dual-source, no scale, + write_indices (write-back)" -- `new_args.size()`
    // alone cannot disambiguate (see validate_and_infer_types()'s form table), so this one case
    // branches on `m_write_to_cache` directly. The 8-input case is only legal with write_to_cache=true
    // (validate_and_infer_types() rejects it otherwise), and `m_write_to_cache` is passed through.
    switch (new_args.size()) {
    case 8:
        return std::make_shared<BlockSparseAttention>(new_args.at(0),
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
                                                      m_write_to_cache,
                                                      m_key_cache_by_channel);
    case 7:
        if (m_write_to_cache) {
            return std::make_shared<BlockSparseAttention>(new_args.at(0),
                                                          new_args.at(1),
                                                          new_args.at(2),
                                                          new_args.at(3),
                                                          new_args.at(4),
                                                          new_args.at(5),
                                                          new_args.at(6),
                                                          m_block_size_q,
                                                          m_block_size_kv,
                                                          m_causal,
                                                          m_write_to_cache,
                                                          m_key_cache_by_channel);
        }
        return std::make_shared<BlockSparseAttention>(new_args.at(0),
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
    case 6:
        return std::make_shared<BlockSparseAttention>(new_args.at(0),
                                                      new_args.at(1),
                                                      new_args.at(2),
                                                      new_args.at(3),
                                                      new_args.at(4),
                                                      new_args.at(5),
                                                      m_block_size_q,
                                                      m_block_size_kv,
                                                      m_causal,
                                                      m_key_cache_by_channel);
    case 5:
        return std::make_shared<BlockSparseAttention>(new_args.at(0),
                                                      new_args.at(1),
                                                      new_args.at(2),
                                                      new_args.at(3),
                                                      new_args.at(4),
                                                      m_block_size_q,
                                                      m_block_size_kv,
                                                      m_causal);
    default:
        return std::make_shared<BlockSparseAttention>(new_args.at(0),
                                                      new_args.at(1),
                                                      new_args.at(2),
                                                      new_args.at(3),
                                                      m_block_size_q,
                                                      m_block_size_kv,
                                                      m_causal);
    }
}

bool BlockSparseAttention::has_evaluate() const {
    OV_OP_SCOPE(BlockSparseAttention_has_evaluate);
    // No CPU reference for the int8-cache (key_cache/value_cache are u8, packed with embedded
    // scale/zp -- not a layout evaluate()'s plain per-type dispatch can interpret) -- see this op's
    // class-level evaluate() doc comment: correctness for the compressed case is verified at the
    // functional/E2E GPU level instead, same as the write-back side effect already is.
    if (get_input_size() >= 6 && get_input_element_type(1) == element::u8) {
        return false;
    }
    // evaluate() never performs the cache write-back: reporting it as available would let a reference
    // execution (e.g. a CPU fallback) silently leave key_cache / value_cache stale. Fail explicitly instead.
    if (m_write_to_cache) {
        return false;
    }
    switch (get_input_element_type(0)) {
    case element::f32:
    case element::f16:
    case element::bf16:
        return true;
    default:
        return false;
    }
}

namespace {
template <typename T>
bool dispatch_evaluate(const ov::TensorVector& inputs,
                       ov::TensorVector& outputs,
                       bool multisource,
                       size_t mask_idx,
                       bool has_scale,
                       size_t scale_idx,
                       size_t block_size_q,
                       size_t block_size_kv,
                       bool causal) {
    const auto& q_shape = inputs[0].get_shape();  // [B, Lq, Hq, E]
    const size_t B = q_shape[0];
    const size_t Lq = q_shape[1];
    const size_t Hq = q_shape[2];
    const size_t E = q_shape[3];

    const auto& mask_shape = inputs[mask_idx].get_shape();  // [Bm, Hm, num_q_blocks, num_kv_blocks(_total)]
    const size_t Bm = mask_shape[0];
    const size_t Hm = mask_shape[1];

    const float default_scale = 1.0f / std::sqrt(static_cast<float>(E));
    const float scale = has_scale ? static_cast<float>(*inputs[scale_idx].data<const T>()) : default_scale;

    if (!multisource) {
        const auto& k_shape = inputs[1].get_shape();  // [B, Lk, Hkv, E]
        const auto& v_shape = inputs[2].get_shape();  // [B, Lk, Hkv, Ev]
        const size_t Lk = k_shape[1];
        const size_t Hkv = k_shape[2];
        const size_t Ev = v_shape[3];
        outputs[0].set_shape({B, Lq, Hq, Ev});
        evaluate_block_sparse_attention<T>(inputs[0].data<const T>(),
                                           inputs[1].data<const T>(),
                                           inputs[2].data<const T>(),
                                           inputs[mask_idx].data<const char>(),
                                           outputs[0].data<T>(),
                                           B,
                                           Lq,
                                           Lk,
                                           Hq,
                                           Hkv,
                                           E,
                                           Ev,
                                           Bm,
                                           Hm,
                                           block_size_q,
                                           block_size_kv,
                                           scale,
                                           causal);
        return true;
    }

    const auto& k_cache_shape = inputs[1].get_shape();  // [B, Lk_cache, Hkv, E]
    const auto& v_cache_shape = inputs[2].get_shape();  // [B, Lk_cache, Hkv, Ev]
    const auto& k_cur_shape = inputs[3].get_shape();    // [B, Lk_cur, Hkv, E]
    const size_t Lk_cache = k_cache_shape[1];
    const size_t Lk_cur = k_cur_shape[1];
    const size_t Hkv = k_cache_shape[2];
    const size_t Ev = v_cache_shape[3];
    outputs[0].set_shape({B, Lq, Hq, Ev});
    evaluate_block_sparse_attention_multisource<T>(inputs[0].data<const T>(),
                                                   inputs[1].data<const T>(),
                                                   inputs[2].data<const T>(),
                                                   inputs[3].data<const T>(),
                                                   inputs[4].data<const T>(),
                                                   inputs[mask_idx].data<const char>(),
                                                   outputs[0].data<T>(),
                                                   B,
                                                   Lq,
                                                   Lk_cache,
                                                   Lk_cur,
                                                   Hq,
                                                   Hkv,
                                                   E,
                                                   Ev,
                                                   Bm,
                                                   Hm,
                                                   block_size_q,
                                                   block_size_kv,
                                                   scale,
                                                   causal);
    return true;
}
}  // namespace

bool BlockSparseAttention::evaluate(ov::TensorVector& outputs, const ov::TensorVector& inputs) const {
    OV_OP_SCOPE(BlockSparseAttention_evaluate);
    const auto input_size = inputs.size();
    OPENVINO_ASSERT((input_size == 4 || input_size == 5 || input_size == 6 || input_size == 7 || input_size == 8) &&
                    outputs.size() == 1);

    // Mirrors validate_and_infer_types()'s own derivation. evaluate() never reads write_indices --
    // it only needs has_scale/mask_idx/scale_idx to correctly land on `scale` (not the trailing
    // write-back input) when both are present (see this op's has_evaluate()/evaluate() class-level
    // doc comment: this never performs the cache write-back itself).
    const bool multisource = input_size >= 6;
    const bool write = m_write_to_cache;
    const size_t effective_size = write ? input_size - 1 : input_size;
    const size_t mask_idx = multisource ? 5 : 3;
    const bool has_scale = effective_size == 5 || effective_size == 7;
    const size_t scale_idx = multisource ? 6 : 4;
    const size_t block_size_q = static_cast<size_t>(m_block_size_q);
    const size_t block_size_kv = static_cast<size_t>(m_block_size_kv);

    switch (inputs[0].get_element_type()) {
    case element::f32:
        return dispatch_evaluate<element_type_traits<element::f32>::value_type>(inputs,
                                                                                outputs,
                                                                                multisource,
                                                                                mask_idx,
                                                                                has_scale,
                                                                                scale_idx,
                                                                                block_size_q,
                                                                                block_size_kv,
                                                                                m_causal);
    case element::f16:
        return dispatch_evaluate<element_type_traits<element::f16>::value_type>(inputs,
                                                                                outputs,
                                                                                multisource,
                                                                                mask_idx,
                                                                                has_scale,
                                                                                scale_idx,
                                                                                block_size_q,
                                                                                block_size_kv,
                                                                                m_causal);
    case element::bf16:
        return dispatch_evaluate<element_type_traits<element::bf16>::value_type>(inputs,
                                                                                 outputs,
                                                                                 multisource,
                                                                                 mask_idx,
                                                                                 has_scale,
                                                                                 scale_idx,
                                                                                 block_size_q,
                                                                                 block_size_kv,
                                                                                 m_causal);
    default:
        return false;
    }
}

int64_t BlockSparseAttention::get_packed_cache_last_dim(int64_t head_dim, bool compressed, bool by_channel) {
    if (!compressed) {
        return head_dim;
    }
    return by_channel ? head_dim + head_dim * kByTokenMetaWidth / kByChannelGroupSize : head_dim + kByTokenMetaWidth;
}

}  // namespace ov::op::extension::ve1
