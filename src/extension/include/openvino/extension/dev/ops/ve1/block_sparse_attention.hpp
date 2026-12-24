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
///        granularity, as used by FlashVSR's `block_sparse_attn_func` (single source, read only).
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
/// This op never writes its inputs. The dual-source read-only form is `DualSourceBlockSparseAttention`, the dual-source
/// form with the in-place KV-cache write-back (and the only one with an int8 compressed cache) is
/// `BlockSparseAttentionWithCacheWrite`. Every op has a fixed input arity with no optional input.
///
/// Inputs (fixed arity of 5, in order):
///     0 query       [B, Lq, Hq, E]
///     1 key         [B, Lk, Hkv, E], `Hq % Hkv == 0` (GQA, like SDPA)
///     2 value       [B, Lk, Hkv, Ev]
///     3 block_mask  [Bm, Hm, ceil(Lq/block_size_q), ceil(Lk/block_size_kv)], boolean
///     4 scale       scalar softmax scale (mandatory; `1/sqrt(E)` for the conventional scaling)
///
/// `Bm` in {1, B} (1 broadcasts one mask across the batch), `Hm` in {1, Hkv, Hq}.
///
/// \ingroup ov_ops_cpp_api
class OV_RUNTIME_EXTENSION_API BlockSparseAttention : public ov::op::Op {
public:
    OPENVINO_OP("BlockSparseAttention", "ve1");

    /// \brief Input indices of the fixed layout above.
    enum InputIdx : size_t { QUERY = 0, KEY = 1, VALUE = 2, BLOCK_MASK = 3, SCALE = 4 };

    /// \brief Number of inputs.
    static constexpr size_t kInputs = 5;

    BlockSparseAttention() = default;

    /// \brief Constructs a BlockSparseAttention op.
    ///
    /// \param scale          Scalar softmax scale.
    /// \param block_size_q   Query block size, > 0.
    /// \param block_size_kv  Key/value block size, > 0.
    /// \param causal         Token-level causal masking, ANDed with `block_mask`.
    BlockSparseAttention(const Output<Node>& query,
                         const Output<Node>& key,
                         const Output<Node>& value,
                         const Output<Node>& block_mask,
                         const Output<Node>& scale,
                         int64_t block_size_q,
                         int64_t block_size_kv,
                         bool causal = false);

    void validate_and_infer_types() override;
    bool visit_attributes(AttributeVisitor& visitor) override;
    std::shared_ptr<ov::Node> clone_with_new_inputs(const ov::OutputVector& new_args) const override;

    /// \brief Creates the canonical ve1 node from a legacy ("extension" version) IR node.
    /// @details See src/ops/legacy_upgrade.hpp. The legacy variant was selected by the input count (and
    ///          the removed `write_to_cache` attribute); this builds the matching fixed-arity node (a missing
    ///          `scale` is synthesized as `1/sqrt(E)`), sets every attribute explicitly and returns exactly one
    ///          output, like the legacy op. Dual-source legacy nodes become `DualSourceBlockSparseAttention` /
    ///          `BlockSparseAttentionWithCacheWrite`.
    static ov::OutputVector create_from_legacy(const ov::OutputVector& inputs, ov::AttributeVisitor& visitor);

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

private:
    bool m_causal = false;
    int64_t m_block_size_q = 0;
    int64_t m_block_size_kv = 0;
};

}  // namespace ov::op::extension::ve1
