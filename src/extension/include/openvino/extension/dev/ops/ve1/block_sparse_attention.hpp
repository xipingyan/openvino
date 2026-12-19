// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
#pragma once

#include "openvino/extension/dev/visibility.hpp"
#include "openvino/op/op.hpp"

namespace ov::op::extension::ve1 {

/// \note BlockSparseAttention op class is under development and subject to change
///
/// \brief Scaled dot-product attention restricted to a sparsity pattern given at block
///        granularity, as used by FlashVSR's `block_sparse_attn_func`.
///
/// The `Lq x Lk` score matrix is tiled into `block_size_q x block_size_kv` blocks; only
/// blocks marked `true` in `block_mask` are attended to (masked blocks are dropped from
/// the row-wise softmax entirely, mathematically equivalent to a token-level mask of
/// `-inf` but without materializing it).
///
/// Query/key/value use a heads-inner, token-major layout `[B, L, H, D]` (unlike the public
/// `ScaledDotProductAttention`'s `[B, H, L, D]`) to match the layout produced by the
/// windowing/mask-generation ops this op is designed to sit next to (see `DraftBlockMask`).
/// `block_mask` keeps the head dimension before the block dims
/// (`[Bm, Hm, num_q_blocks, num_kv_blocks]`) regardless of that choice.
///
/// This class is the READ-ONLY half of the attention operation: it never writes its inputs, so
/// `key`/`value` (or `key_cache`/`value_cache` in the dual-source form, which are read as the
/// persistent KV-cache history) carry no in-place side effect. The cache write-back lives in the
/// separate `BlockSparseAttentionWithCacheWrite` op, which gives both classes a fixed input arity
/// (R31-6).
///
/// Inputs (fixed arity, in order; `scale` is optional -- see `has_scale()`):
///   single source:
///     0 query       [B, Lq, Hq, E]
///     1 key         [B, Lk, Hkv, E], `Hq % Hkv == 0` (GQA, like SDPA)
///     2 value       [B, Lk, Hkv, Ev]
///     3 block_mask  [Bm, Hm, ceil(Lq/block_size_q), ceil(Lk/block_size_kv)], boolean
///     4 scale       scalar, overrides the `1/sqrt(E)` default               (only when has_scale())
///   dual source (attention as if query attended to `concat(key_cache, key_cur)` along the
///                sequence axis, never physically concatenated -- see
///                `src/gpu/ve1/kernels/cm/block_sparse_attention_prefill_multisource.cm`):
///     0 query        [B, Lq, Hq, E]
///     1 key_cache    [B, Lk_cache, Hkv, E]              -- cache/history read source
///     2 value_cache  [B, Lk_cache, Hkv, Ev]
///     3 key_cur      [B, Lk_cur, Hkv, E]                -- cur/this-step source
///     4 value_cur    [B, Lk_cur, Hkv, Ev]
///     5 block_mask   [Bm, Hm, num_q_blocks, num_kv_blocks_cache + num_kv_blocks_cur]; cache's
///                    key-blocks occupy columns `[0, num_kv_blocks_cache)`, cur's the columns after
///                    them -- matching the GPU kernel's `sparse_block_mask` column convention
///     6 scale        scalar, overrides the `1/sqrt(E)` default               (only when has_scale())
///
/// `Bm` in {1, B}, `Hm` in {1, Hkv, Hq}.
///
/// \ingroup ov_ops_cpp_api
class OV_RUNTIME_EXTENSION_API BlockSparseAttention : public ov::op::Op {
public:
    OPENVINO_OP("BlockSparseAttention", "ve1");

    /// \brief Input indices of the fixed layouts above.
    enum InputIdx : size_t { QUERY = 0, KEY = 1, VALUE_CACHE = 2, BLOCK_MASK = 3, SCALE = 4 };

    /// \brief Number of inputs per source form, without `scale` / with `scale`.
    static constexpr size_t kSingleSourceInputs = 4;
    static constexpr size_t kSingleSourceInputsWithScale = 5;
    static constexpr size_t kDualSourceInputs = 6;
    static constexpr size_t kDualSourceInputsWithScale = 7;

    BlockSparseAttention() = default;

    /// \brief Constructs a single-source BlockSparseAttention op without an explicit scale input
    ///        (defaults to `1/sqrt(E)`).
    ///
    /// \param block_size_q   Query block size, > 0.
    /// \param block_size_kv  Key/value block size, > 0.
    /// \param causal         Token-level causal masking, ANDed with `block_mask`.
    BlockSparseAttention(const Output<Node>& query,
                         const Output<Node>& key,
                         const Output<Node>& value,
                         const Output<Node>& block_mask,
                         int64_t block_size_q,
                         int64_t block_size_kv,
                         bool causal = false);

    /// \brief Constructs a single-source BlockSparseAttention op with an explicit scale input.
    ///
    /// \param scale  Scalar softmax scale, overrides the `1/sqrt(E)` default.
    BlockSparseAttention(const Output<Node>& query,
                         const Output<Node>& key,
                         const Output<Node>& value,
                         const Output<Node>& block_mask,
                         const Output<Node>& scale,
                         int64_t block_size_q,
                         int64_t block_size_kv,
                         bool causal = false);

    /// \brief Constructs a dual-source ("cache" + "cur") BlockSparseAttention op without an explicit
    ///        scale input. Computes as if query attended to `concat(key_cache, key_cur)`/
    ///        `concat(value_cache, value_cur)` along the sequence axis -- see the class doc comment.
    ///
    /// \param key_cache/value_cache  [B, Lk_cache, Hkv, E]/[B, Lk_cache, Hkv, Ev] -- cache/history
    ///                                source. Read only: no write-back happens in this op.
    /// \param key_cur/value_cur      [B, Lk_cur, Hkv, E]/[B, Lk_cur, Hkv, Ev] -- cur/this-step source.
    BlockSparseAttention(const Output<Node>& query,
                         const Output<Node>& key_cache,
                         const Output<Node>& value_cache,
                         const Output<Node>& key_cur,
                         const Output<Node>& value_cur,
                         const Output<Node>& block_mask,
                         int64_t block_size_q,
                         int64_t block_size_kv,
                         bool causal = false,
                         bool key_cache_by_channel = false);

    /// \brief Constructs a dual-source BlockSparseAttention op with an explicit scale input.
    ///
    /// \param scale  Scalar softmax scale, overrides the `1/sqrt(E)` default.
    BlockSparseAttention(const Output<Node>& query,
                         const Output<Node>& key_cache,
                         const Output<Node>& value_cache,
                         const Output<Node>& key_cur,
                         const Output<Node>& value_cur,
                         const Output<Node>& block_mask,
                         const Output<Node>& scale,
                         int64_t block_size_q,
                         int64_t block_size_kv,
                         bool causal = false,
                         bool key_cache_by_channel = false);

    void validate_and_infer_types() override;
    bool visit_attributes(AttributeVisitor& visitor) override;
    std::shared_ptr<ov::Node> clone_with_new_inputs(const ov::OutputVector& new_args) const override;

    /// \brief Creates the canonical ve1 node from a legacy ("extension" version) IR node.
    /// @details See src/ops/legacy_upgrade.hpp. The legacy variant was selected by the input count (and
    ///          the removed `write_to_cache` attribute); this builds the matching fixed-arity node, sets
    ///          every attribute explicitly and returns exactly one output, like the legacy op.
    static ov::OutputVector create_from_legacy(const ov::OutputVector& inputs, ov::AttributeVisitor& visitor);

    // NOTE: has_evaluate() returns false for the int8 cache (key_cache/value_cache are u8, packed
    // with an embedded scale/zp -- not a layout evaluate()'s plain per-type dispatch can interpret);
    // correctness for the compressed case is verified at the functional GPU level instead.
    bool has_evaluate() const override;
    bool evaluate(ov::TensorVector& outputs, const ov::TensorVector& inputs) const override;

    bool get_causal() const {
        return m_causal;
    }
    int64_t get_block_size_q() const {
        return m_block_size_q;
    }
    int64_t get_block_size_kv() const {
        return m_block_size_kv;
    }
    /// \brief True for the dual-source (6/7-input) form, false for the single-source (4/5-input) form.
    bool is_multisource() const {
        return get_input_size() >= kDualSourceInputs;
    }
    /// \brief True when an explicit `scale` input is present (5 or 7 inputs).
    bool has_scale() const {
        return get_input_size() == kSingleSourceInputsWithScale || get_input_size() == kDualSourceInputsWithScale;
    }
    /// \brief True selects BY_CHANNEL int8 quantization for `key_cache` (one affine scale/zero-point
    ///        pair per 16-token group per channel, PagedAttention's `is_key_by_channel` convention);
    ///        false (default) selects BY_TOKEN (one pair per token, shared across all channels).
    ///        Only meaningful when `key_cache`/`value_cache` are `u8` -- ignored otherwise.
    ///        `value_cache` has no by-channel mode: it is always BY_TOKEN when compressed.
    bool get_key_cache_by_channel() const {
        return m_key_cache_by_channel;
    }

    /// \brief Computes the PHYSICAL (packed) `u8` last-dimension width of a `key_cache`/
    ///        `value_cache` buffer for a given LOGICAL head size (E/Ev) under int8 KV-cache
    ///        compression -- the inverse of validate_and_infer_types()'s physical -> logical
    ///        computation, kept here as the single source of truth for the packing-width formula so
    ///        callers building `key_cache`/`value_cache` Parameters never need to know the
    ///        underlying packing constants themselves.
    static int64_t get_packed_cache_last_dim(int64_t head_dim, bool compressed, bool by_channel);

private:
    bool m_causal = false;
    int64_t m_block_size_q = 0;
    int64_t m_block_size_kv = 0;
    bool m_key_cache_by_channel = false;
};

}  // namespace ov::op::extension::ve1
