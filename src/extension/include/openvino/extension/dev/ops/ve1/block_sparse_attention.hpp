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
/// The dual-source ("cache"+"cur") form can also fuse a cache write-back (`get_write_to_cache()`):
/// after the attention stage, `key_cur`/`value_cur` are scattered at `write_indices` into the
/// physical buffers of `key_cache`/`value_cache`, which serve both as the attention read source and
/// the write-back target (like `PagedAttention`'s `key_cache`/`value_cache`). On GPU the write is an
/// extra kernel stage of the same primitive; `key_cache`/`value_cache` must be `Parameter`s bound to
/// device (remote) tensors for the update to be observable. The whole cache is always passed
/// (never sliced); the amount of valid history is given to `DraftBlockMask` through `valid_slots`.
///
/// \ingroup ov_ops_cpp_api
class OV_RUNTIME_EXTENSION_API BlockSparseAttention : public ov::op::Op {
public:
    OPENVINO_OP("BlockSparseAttention", "ve1");

    BlockSparseAttention() = default;

    /// \brief Constructs a BlockSparseAttention op without an explicit scale input
    ///        (defaults to `1/sqrt(E)`).
    ///
    /// \param query          [B, Lq, Hq, E]
    /// \param key            [B, Lk, Hkv, E], `Hq % Hkv == 0` (GQA, like SDPA).
    /// \param value          [B, Lk, Hkv, Ev]
    /// \param block_mask     [Bm, Hm, ceil(Lq/block_size_q), ceil(Lk/block_size_kv)], boolean;
    ///                       `Bm` in {1, B}, `Hm` in {1, Hkv, Hq}.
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

    /// \brief Constructs a BlockSparseAttention op with an explicit scale input.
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
    ///        `concat(value_cache, value_cur)` along the sequence axis -- cache (persistent KV-cache
    ///        history) and cur (this step's own newly-computed K/V) are never physically
    ///        concatenated; the online-softmax accumulation simply visits cache's key/value blocks
    ///        then cur's, sharing one running max/sum/output accumulator (see
    ///        `src/gpu/ve1/kernels/cm/block_sparse_attention_prefill_multisource.cm`).
    ///
    /// \param key_cache/value_cache  [B, Lk_cache, Hkv, E]/[B, Lk_cache, Hkv, Ev] -- cache/history
    ///                                source.
    /// \param key_cur/value_cur    [B, Lk_cur, Hkv, E]/[B, Lk_cur, Hkv, Ev] -- cur/this-step source.
    /// \param block_mask           [Bm, Hm, num_q_blocks, num_kv_blocks_cache + num_kv_blocks_cur];
    ///                              cache's key-blocks occupy columns
    ///                              `[0, num_kv_blocks_cache)`, cur's occupy
    ///                              `[num_kv_blocks_cache, num_kv_blocks_cache + num_kv_blocks_cur)`
    ///                              -- cache columns first, cur columns second, matching the GPU
    ///                              kernel's `sparse_block_mask` column convention exactly.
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

    /// \brief Constructs a dual-source BlockSparseAttention op that ALSO fuses the cache
    ///        write-back as a GPU-side in-place side effect, without an explicit scale input.
    ///
    /// After computing attention, writes `key_cur`/`value_cur` into `key_cache`/`value_cache`'s own
    /// physical buffer at `write_indices` (see the class doc comment). `key_cur`/`value_cur` double as
    /// the write-back's "updates" data (no separate "updates" inputs needed).
    ///
    /// \param write_indices  1-D int32/int64 slot ids into `key_cache`/`value_cache`'s leading
    ///                       (cache-slot) axis, shape `[n_new]` -- `n_new` must equal `key_cur`/
    ///                       `value_cur`'s own leading-axis group count (callers compute wrapped slot
    ///                       indices upstream).
    BlockSparseAttention(const Output<Node>& query,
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
                         // No default (unlike the non-write-back dual-source constructors above):
                         // this constructor's `block_mask`/`write_indices` Output-ref count (7)
                         // collides with the with-scale non-write-back constructor's own 7-Output-ref
                         // count, so both constructors accepting the SAME 4-trailing-scalar-arg call
                         // would be genuinely ambiguous if this were defaulted too -- `write_to_cache`
                         // already has no default for the identical reason.
                         bool key_cache_by_channel);

    /// \brief Constructs a dual-source BlockSparseAttention op with fused cache write-back
    ///        AND an explicit scale input.
    ///
    /// \param scale          Scalar softmax scale, overrides the `1/sqrt(E)` default.
    /// \param write_indices  See the no-scale write-back constructor's doc comment above.
    BlockSparseAttention(const Output<Node>& query,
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
                         bool key_cache_by_channel);

    void validate_and_infer_types() override;
    bool visit_attributes(AttributeVisitor& visitor) override;
    std::shared_ptr<ov::Node> clone_with_new_inputs(const ov::OutputVector& new_args) const override;

    // NOTE: evaluate() computes the attention OUTPUT ONLY -- it never performs the cache
    // write-back described above. has_evaluate() therefore returns false when get_write_to_cache()
    // is true (and for the int8 cache), so a reference execution fails explicitly instead of
    // silently leaving the cache stale. The write-back is a GPU-side-only physical-memory side
    // effect; verify cache persistence at the functional/E2E level (actual GPU execution with a
    // device-bound `RemoteTensor`, as FlashVSR's own streaming runtime exercises).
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
    /// \brief True when constructed via one of the 6/7-input (no write-back) or 7/8-input
    ///        (write-back) dual-source ("cache"+"cur") constructors above, false for the original
    ///        4/5-input single-source form. 7 inputs is ambiguous by count alone between the two
    ///        dual-source forms -- disambiguated by `get_write_to_cache()`.
    bool is_multisource() const {
        return get_input_size() >= 6;
    }
    /// \brief True when constructed via one of the write-back constructors above -- `key_cache`/
    ///        `value_cache` are the GPU-side write target for `key_cur`/`value_cur` at `write_indices`,
    ///        executed as a side effect after this op's own attention compute.
    ///        Always false when `is_multisource()` is false (write-back requires dual-source).
    bool get_write_to_cache() const {
        return m_write_to_cache;
    }
    /// \brief True selects BY_CHANNEL int8 quantization for `key_cache` (one affine scale/zero-point
    ///        pair per 16-token group per channel, PagedAttention's `is_key_by_channel` convention);
    ///        false (default) selects BY_TOKEN (one pair per token, shared across all channels).
    ///        Only meaningful when `key_cache`/`value_cache` are `u8` (see the compression doc comment
    ///        on `validate_and_infer_types()`) -- ignored otherwise. `value_cache` has no by-channel
    ///        mode: it is always BY_TOKEN when compressed, matching PagedAttention's own K-only
    ///        by-channel convention.
    bool get_key_cache_by_channel() const {
        return m_key_cache_by_channel;
    }

    /// \brief Computes the PHYSICAL (packed) `u8` last-dimension width of a `key_cache`/
    ///        `value_cache` buffer for a given LOGICAL head size (E/Ev) under int8 KV-cache
    ///        compression -- the inverse of validate_and_infer_types()'s physical -> logical
    ///        computation (see its compression doc comment), kept here as the single source of
    ///        truth for the packing-width formula so callers building `key_cache`/`value_cache`
    ///        Parameters (e.g. FlashVSR's own graph-construction code) never need to know the
    ///        underlying packing constants themselves.
    ///
    /// \param head_dim    Logical head size (E for key_cache, Ev for value_cache), uncompressed.
    /// \param compressed  Whether int8 KV-cache compression applies at all; when false, returns
    ///                    `head_dim` unchanged.
    /// \param by_channel  True for BY_CHANNEL packing (key_cache only, see
    ///                    `get_key_cache_by_channel()`); false for BY_TOKEN. Ignored when
    ///                    `compressed` is false.
    static int64_t get_packed_cache_last_dim(int64_t head_dim, bool compressed, bool by_channel);

private:
    bool m_causal = false;
    int64_t m_block_size_q = 0;
    int64_t m_block_size_kv = 0;
    bool m_write_to_cache = false;
    bool m_key_cache_by_channel = false;
};

}  // namespace ov::op::extension::ve1
