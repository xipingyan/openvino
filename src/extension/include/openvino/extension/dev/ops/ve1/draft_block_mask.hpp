// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
#pragma once

#include <string>

#include "openvino/extension/dev/visibility.hpp"
#include "openvino/op/op.hpp"

namespace ov::op::extension::ve1 {

/// \note DraftBlockMask op class is under development and subject to change
///
/// \brief Builds a block-level top-k sparse-attention mask from mean-pooled query/key
///        blocks plus a precomputed static local-window bias, as used by FlashVSR's
///        draft attention path (dual source: persistent "ring" K history + "cur" K of this step).
///
/// Reference semantics (per attention head h, per query block row), with `k_windows = concat(k_ring_windows,
/// k_cur_windows)` along the window axis (never physically concatenated -- pooling runs independently over each source
/// and only the small pooled outputs are combined):
///   q_h = mean(q_windows, axis=1) reshaped/split into heads         -> (H, Nq, head_dim)
///   k_h = mean(k_windows, axis=1) reshaped/split into heads         -> (H, Nk, head_dim)
///   scores = matmul(q_h, k_h^T) / sqrt(head_dim) + local_mask_bias  -> (H, Nq, Nk)
///   attn   = softmax(scores, axis=-1)
///   mask   = attn > kth_largest(attn per (head, temporal-block) row, topk)
///   out    = mask                                                   -> (1, H, Nq, Nk)
///
/// The mask is computed once (the windows carry no batch axis), so the output has a batch dimension of 1; its
/// consumer (`BlockSparseAttention` and the other attention ops) broadcasts a mask of batch 1 across its own batch.
///
/// Inputs (fixed arity of 6, in order; an upgraded legacy node also carries an ignored 7th input, see kLegacyInputs):
///   0 q_windows     [Nq, block_s, D], floating-point
///   1 k_ring_windows  the persistent K history; its layout is given by the `k_ring_layout` attribute:
///                   "uncompressed": [Nk_ring, block_s, D], same floating-point type as q_windows;
///                   "u8_by_token" / "u8_by_channel": the RAW (unwindowed) int8 cache `[1, Lk_cache, Hkv, E(+meta)]`
///                   of type `u8` with the affine scale/zero-point packed into its last dimension (BY_TOKEN:
///                   one pair per token, BY_CHANNEL: one pair per 16-token group per channel, PagedAttention's
///                   `is_key_by_channel` convention). Nk_ring = Lk_cache / block_s.
///   2 k_cur_windows [Nk_cur, block_s, D], same floating-point type as q_windows
///   3 local_mask    [HW, HW], boolean (or u8): precomputed static sliding-window bias mask, always square; HW is
///                   local_mask's own shape. Nk_ring and Nk_cur must each be a multiple of HW. Not recomputed.
///   4 topk          scalar (rank 0 or 1) i32/i64 -- number of key blocks kept per (head, temporal-block) group of HW
///                   query rows, not an independent budget per row
///   5 valid_slots   scalar (rank 0 or 1) i32/i64 -- number of k_ring's leading ring slots that hold real history
///                   (0 at warmup, `num_slots` once the ring is fully populated); must be in [0, num_slots].
///                   `k_ring_windows` is always the FULL statically-shaped ring buffer; every ring window beyond
///                   `valid_slots * (Nk_ring / num_slots)` is forced to a masked (never selected) score.
///
/// The number of temporal blocks of the query (`seqlen`) is always `Nq / HW`.
///
/// \ingroup ov_ops_cpp_api
class OV_RUNTIME_EXTENSION_API DraftBlockMask : public ov::op::Op {
public:
    OPENVINO_OP("DraftBlockMask", "ve1");

    /// \brief Input indices of the fixed layout above.
    enum InputIdx : size_t { Q_WINDOWS = 0, K_RING = 1, K_CUR = 2, LOCAL_MASK = 3, TOPK = 4, VALID_SLOTS = 5 };

    /// \brief Number of inputs.
    static constexpr size_t kInputs = 6;

    // LEGACY WORKAROUND: number of inputs of a node upgraded from a 7-port legacy IR: kInputs plus an ignored `seqlen`
    // at index 6 that only create_from_legacy() attaches and no kernel reads. Remove it (with the 6-or-7 acceptance) once
    // the legacy IRs are re-exported.
    static constexpr size_t kLegacyInputs = 7;

    /// \brief Values of the `k_ring_layout` attribute.
    static constexpr const char* kLayoutUncompressed = "uncompressed";
    static constexpr const char* kLayoutU8ByToken = "u8_by_token";
    static constexpr const char* kLayoutU8ByChannel = "u8_by_channel";

    DraftBlockMask() = default;

    /// \brief Constructs a DraftBlockMask operation.
    ///
    /// \param num_heads      Number of attention heads; must evenly divide D.
    /// \param num_slots      Ring slot count (e.g. `kv_len`) `k_ring_windows` is divided into -- its window count
    ///                       (`Nk_ring`) must be evenly divisible by this, each slot contributing
    ///                       `Nk_ring / num_slots` windows.
    /// \param k_ring_layout  `"uncompressed"` (rank-3 float `k_ring_windows`), or `"u8_by_token"` /
    ///                       `"u8_by_channel"` (rank-4 `u8` raw int8 cache), see the class comment.
    DraftBlockMask(const Output<Node>& q_windows,
                   const Output<Node>& k_ring_windows,
                   const Output<Node>& k_cur_windows,
                   const Output<Node>& local_mask,
                   const Output<Node>& topk,
                   const Output<Node>& valid_slots,
                   int64_t num_heads,
                   int64_t num_slots,
                   const std::string& k_ring_layout = kLayoutUncompressed);

    // LEGACY WORKAROUND: the same node with the ignored legacy `seqlen` input at index 6 (kLegacyInputs).
    DraftBlockMask(const Output<Node>& q_windows,
                   const Output<Node>& k_ring_windows,
                   const Output<Node>& k_cur_windows,
                   const Output<Node>& local_mask,
                   const Output<Node>& topk,
                   const Output<Node>& valid_slots,
                   const Output<Node>& seqlen,
                   int64_t num_heads,
                   int64_t num_slots,
                   const std::string& k_ring_layout = kLayoutUncompressed);

    void validate_and_infer_types() override;
    bool visit_attributes(AttributeVisitor& visitor) override;
    std::shared_ptr<ov::Node> clone_with_new_inputs(const ov::OutputVector& new_args) const override;

    /// \brief Creates the canonical ve1 node from a legacy ("extension" version) IR node.
    /// @details See src/ops/legacy_upgrade.hpp. The legacy variant was selected by the input count; this builds the
    ///          node, sets every attribute explicitly and returns exactly one output, like the legacy op. The 4-, 6-
    ///          and 7-input forms are dual source; the 5-input single-source form is only a temporary bridge for
    ///          pre-ve1 FlashVSR IRs: its windowed k becomes `k_cur` and the ring is an empty Constant [0, block_s, D]
    ///          of the query type. The legacy `seqlen` input is kept as an ignored 7th input so that a 7-port legacy
    ///          layer reads back (LEGACY WORKAROUND: kLegacyInputs).
    static ov::OutputVector create_from_legacy(const ov::OutputVector& inputs, ov::AttributeVisitor& visitor);

    bool has_evaluate() const override;
    bool evaluate(ov::TensorVector& outputs, const ov::TensorVector& inputs) const override;

    int64_t get_num_heads() const {
        return m_num_heads;
    }
    /// \brief Ring slot count `k_ring_windows` is divided into.
    int64_t get_num_slots() const {
        return m_num_slots;
    }
    const std::string& get_k_ring_layout() const {
        return m_k_ring_layout;
    }
    /// \brief True when `k_ring_windows` is the raw rank-4 `u8` int8 cache (`"u8_by_token"` / `"u8_by_channel"`).
    bool is_k_ring_compressed() const {
        return m_k_ring_layout != kLayoutUncompressed;
    }

private:
    int64_t m_num_heads = 0;
    int64_t m_num_slots = 0;
    std::string m_k_ring_layout = kLayoutUncompressed;
};

}  // namespace ov::op::extension::ve1
