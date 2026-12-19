// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
#pragma once

#include "openvino/extension/dev/visibility.hpp"
#include "openvino/op/op.hpp"

namespace ov::op::extension::ve1 {

/// \note BlockSparseAttentionWithCacheWrite op class is under development and subject to change
///
/// \brief Block-sparse (dual-source) attention fused with the KV-cache write-back, as used by
///        FlashVSR's streaming decode path.
///
/// This is the write-back half of the attention op, split out of `BlockSparseAttention` so that both
/// classes have a fixed, non-overloaded input arity (see `docs/ops/block_sparse_attention.md`,
/// R31-6). It computes attention over `concat(key_cache, key_cur)` / `concat(value_cache,
/// value_cur)` exactly like the dual-source `BlockSparseAttention`, and additionally scatters
/// `key_cur`/`value_cur` into the physical buffers of `key_cache`/`value_cache` at `write_indices`.
///
/// `key_cache`/`value_cache` are therefore *both* an attention read source and an in-place write
/// target (like `PagedAttention`'s `key_cache`/`value_cache`): on GPU each of them is declared
/// `ArgKind::INOUT`, so the plugin enforces the conditions that make the update observable, and the
/// model must bind them to `Parameter`s backed by device tensors. The whole cache is always passed
/// (never sliced); the amount of valid history is given to `DraftBlockMask` through `valid_slots`.
///
/// Inputs (fixed arity, in order; `scale` is optional -- see `has_scale()`):
///   0 query          [B, Lq, Hq, E]
///   1 key_cache      [B, Lk_cache, Hkv, E]          (INOUT)
///   2 value_cache    [B, Lk_cache, Hkv, Ev]         (INOUT)
///   3 key_cur        [B, Lk_cur, Hkv, E]
///   4 value_cur      [B, Lk_cur, Hkv, Ev]
///   5 block_mask     [Bm, Hm, num_q_blocks, num_kv_blocks_cache + num_kv_blocks_cur]
///   6 scale          scalar, overrides the `1/sqrt(E)` default          (only when has_scale())
///   7 write_indices  [n_new] i32/i64 slot ids into key_cache/value_cache's leading axis
///
/// \ingroup ov_ops_cpp_api
class OV_RUNTIME_EXTENSION_API BlockSparseAttentionWithCacheWrite : public ov::op::Op {
public:
    OPENVINO_OP("BlockSparseAttentionWithCacheWrite", "ve1");

    /// \brief Input indices of the fixed layout above.
    enum InputIdx : size_t {
        QUERY = 0,
        KEY_CACHE = 1,
        VALUE_CACHE = 2,
        KEY_CUR = 3,
        VALUE_CUR = 4,
        BLOCK_MASK = 5,
        SCALE = 6,
        WRITE_INDICES = 6,  // 7 inputs: without `scale`; 8 inputs: WRITE_INDICES == 7
    };

    /// \brief Number of inputs without `scale` / with `scale`.
    static constexpr size_t kInputsNoScale = 7;
    static constexpr size_t kInputsWithScale = 8;

    BlockSparseAttentionWithCacheWrite() = default;

    /// \brief Constructs the op without an explicit scale input (defaults to `1/sqrt(E)`).
    ///
    /// \param write_indices  1-D int32/int64 slot ids into `key_cache`/`value_cache`'s leading
    ///                       (cache-slot) axis, shape `[n_new]` -- `n_new` must equal `key_cur`/
    ///                       `value_cur`'s own leading-axis group count (callers compute wrapped slot
    ///                       indices upstream).
    BlockSparseAttentionWithCacheWrite(const Output<Node>& query,
                                       const Output<Node>& key_cache,
                                       const Output<Node>& value_cache,
                                       const Output<Node>& key_cur,
                                       const Output<Node>& value_cur,
                                       const Output<Node>& block_mask,
                                       const Output<Node>& write_indices,
                                       int64_t block_size_q,
                                       int64_t block_size_kv,
                                       bool causal = false,
                                       bool key_cache_by_channel = false);

    /// \brief Constructs the op with an explicit scale input.
    ///
    /// \param scale  Scalar softmax scale, overrides the `1/sqrt(E)` default.
    BlockSparseAttentionWithCacheWrite(const Output<Node>& query,
                                       const Output<Node>& key_cache,
                                       const Output<Node>& value_cache,
                                       const Output<Node>& key_cur,
                                       const Output<Node>& value_cur,
                                       const Output<Node>& block_mask,
                                       const Output<Node>& scale,
                                       const Output<Node>& write_indices,
                                       int64_t block_size_q,
                                       int64_t block_size_kv,
                                       bool causal = false,
                                       bool key_cache_by_channel = false);

    void validate_and_infer_types() override;
    bool visit_attributes(AttributeVisitor& visitor) override;
    std::shared_ptr<ov::Node> clone_with_new_inputs(const ov::OutputVector& new_args) const override;

    // NOTE: same contract as BlockSparseAttention -- there is no host reference for the cache
    // write-back (a GPU-side in-place side effect), so has_evaluate() is always false.
    bool has_evaluate() const override;

    bool get_causal() const {
        return m_causal;
    }
    int64_t get_block_size_q() const {
        return m_block_size_q;
    }
    int64_t get_block_size_kv() const {
        return m_block_size_kv;
    }
    /// \brief True for the 8-input form (explicit `scale` input at index 6).
    bool has_scale() const {
        return get_input_size() == kInputsWithScale;
    }
    /// \brief Index of the `write_indices` input (`6` without `scale`, `7` with it).
    size_t write_indices_idx() const {
        return get_input_size() - 1;
    }
    /// \brief True selects BY_CHANNEL int8 quantization for `key_cache` (PagedAttention's
    ///        `is_key_by_channel` convention); false (default) selects BY_TOKEN. Only meaningful
    ///        when `key_cache`/`value_cache` are `u8`.
    bool get_key_cache_by_channel() const {
        return m_key_cache_by_channel;
    }

    /// \brief Computes the PHYSICAL (packed) `u8` last-dimension width of a `key_cache`/
    ///        `value_cache` buffer for a given LOGICAL head size under int8 KV-cache compression;
    ///        see `BlockSparseAttention::get_packed_cache_last_dim()` (the single source of truth).
    static int64_t get_packed_cache_last_dim(int64_t head_dim, bool compressed, bool by_channel);

private:
    bool m_causal = false;
    int64_t m_block_size_q = 0;
    int64_t m_block_size_kv = 0;
    bool m_key_cache_by_channel = false;
};

}  // namespace ov::op::extension::ve1
