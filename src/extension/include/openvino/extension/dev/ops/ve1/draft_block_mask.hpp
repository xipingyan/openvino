// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
#pragma once

#include "openvino/extension/dev/visibility.hpp"
#include "openvino/op/op.hpp"

namespace ov::op::extension::ve1 {

/// \note DraftBlockMask op class is under development and subject to change
///
/// \brief Builds a block-level top-k sparse-attention mask from mean-pooled query/key
///        blocks plus a precomputed static local-window bias, as used by FlashVSR's
///        draft attention path.
///
/// Reference semantics (per attention head h, per query block row):
///   q_h = mean(q_windows, axis=1) reshaped/split into heads         -> (H, Nq, head_dim)
///   k_h = mean(k_windows, axis=1) reshaped/split into heads         -> (H, Nk, head_dim)
///   scores = matmul(q_h, k_h^T) / sqrt(head_dim) + local_mask_bias  -> (H, Nq, Nk)
///   attn   = softmax(scores, axis=-1)
///   mask   = attn > kth_largest(attn per (head, temporal-block) row, topk)
///   out    = tile(mask, batch_size)                                 -> (B, H, Nq, Nk)
///
/// \ingroup ov_ops_cpp_api
class OV_RUNTIME_EXTENSION_API DraftBlockMask : public ov::op::Op {
public:
    OPENVINO_OP("DraftBlockMask", "ve1");

    DraftBlockMask() = default;

    /// \brief Constructs a DraftBlockMask operation.
    ///
    /// \param q_windows   Windowed query blocks, shape [Nq, block_s, D].
    /// \param k_windows   Windowed key blocks, shape [Nk, block_s, D].
    /// \param local_mask  Precomputed static sliding-window bias mask, boolean, shape [HW, HW]
    ///                    (always square; HW is local_mask's own shape, not derived from Nq/Nk).
    ///                    Constrains Nq == seqlen * HW exactly. Nk need only be a multiple of HW --
    ///                    the K-side temporal group count (Nk / HW) is independent of seqlen (e.g. a
    ///                    streaming decoder's accumulated key/value cache growing past the current
    ///                    query window). Not recomputed by this op.
    /// \param num_heads   Number of attention heads; must evenly divide D.
    /// \param seqlen      Number of temporal blocks in query windows (Nq = seqlen * HW).
    /// \param topk        Number of key blocks kept per (head, temporal-block) group of HW query
    ///                    rows, not an independent budget per row.
    /// \param batch_size  Output batch dimension. `q_windows`/`k_windows` carry no batch axis, so
    ///                    there is structurally only one mask to compute; this only controls how many
    ///                    times that single mask is tiled into the output (see `out = tile(...)`
    ///                    above), not an independent per-batch computation.
    DraftBlockMask(const Output<Node>& q_windows,
                   const Output<Node>& k_windows,
                   const Output<Node>& local_mask,
                   int64_t num_heads,
                   int64_t seqlen,
                   int64_t topk,
                   int64_t batch_size = 1);

    /// \brief Constructs a DraftBlockMask operation with runtime `seqlen` + `topk` inputs, for use in
    ///        a graph where the budget is only known at inference time (one compiled graph serving
    ///        multiple chunk shapes/resolutions) -- see the attribute-based constructor above for the
    ///        fixed-shape case. `q_windows`/`k_windows`/`local_mask` may all be dynamically shaped.
    ///
    /// `seqlen` is a compatibility placeholder kept at its historical position so that an IR
    /// exported with the legacy `"extension"` opset version upgrades to this op losslessly: the
    /// deserializer walks the XML `<input>` `<port>` list by index and addresses `ovNode->input(index)`
    /// (src/core/xml_util/src/xml_deserialize_util.cpp), so a 5/6/7-input `"extension"` node needs a
    /// 5/6/7-input replacement. The value is validated (rank 0 or 1, i32/i64) but the execution
    /// semantics still derive `seqlen` from `Nq / HW` at run time -- `Nq == seqlen * HW` is this
    /// op's hard invariant, so a caller-supplied value could only ever be checked.
    ///
    /// \param seqlen  Scalar (rank 0 or 1) i32/i64 -- number of temporal blocks in query windows.
    /// \param topk    Scalar (rank 0 or 1) i32/i64 -- number of key blocks kept per (head,
    ///                temporal-block) group of HW query rows.
    DraftBlockMask(const Output<Node>& q_windows,
                   const Output<Node>& k_windows,
                   const Output<Node>& local_mask,
                   const Output<Node>& seqlen,
                   const Output<Node>& topk,
                   int64_t num_heads,
                   int64_t batch_size = 1);

    /// \brief Constructs a dual-source ("ring" + "cur") DraftBlockMask op without runtime
    ///        seqlen/topk inputs. Computes as if `k_windows` were `concat(k_ring_windows,
    ///        k_cur_windows)` along the window axis -- ring (persistent KV-cache history) and cur
    ///        (this step's own newly-computed K) are never physically concatenated; pooling runs
    ///        independently over each source and only their (small, per-window-mean) pooled outputs
    ///        are combined before scoring/top-k (see `flashvsr_mask_adapter.
    ///        build_draft_mask_gpu_multisource` in aboutSHW's research implementation this op's
    ///        semantics mirror). Output `block_mask`'s key-block columns are ring's windows first,
    ///        cur's second -- same convention as `BlockSparseAttention`'s
    ///        dual-source `block_mask` input.
    ///
    /// \param k_ring_windows  Windowed ring/history key blocks, shape [Nk_ring, block_s, D].
    /// \param k_cur_windows   Windowed cur/this-step key blocks, shape [Nk_cur, block_s, D].
    DraftBlockMask(const Output<Node>& q_windows,
                   const Output<Node>& k_ring_windows,
                   const Output<Node>& k_cur_windows,
                   const Output<Node>& local_mask,
                   int64_t num_heads,
                   int64_t seqlen,
                   int64_t topk,
                   int64_t batch_size = 1,
                   bool key_cache_by_channel = false);

    /// \brief Constructs a dual-source DraftBlockMask op with runtime `seqlen` + `topk` inputs
    ///        (see the single-source runtime constructor on why `seqlen` stays, as a compatibility
    ///        placeholder, at its historical position in front of `topk`).
    DraftBlockMask(const Output<Node>& q_windows,
                   const Output<Node>& k_ring_windows,
                   const Output<Node>& k_cur_windows,
                   const Output<Node>& local_mask,
                   const Output<Node>& seqlen,
                   const Output<Node>& topk,
                   int64_t num_heads,
                   int64_t batch_size = 1,
                   bool key_cache_by_channel = false);

    /// \brief Constructs a dual-source DraftBlockMask op with a runtime `topk` input AND a
    ///        `valid_slots` input that tells the op how much of `k_ring_windows` is real history
    ///        (PagedAttention-style `past_lens`, mirrored here): `k_ring_windows` is always the FULL,
    ///        statically-shaped ring buffer (never narrowed by a host-side `Slice` to "this chunk's
    ///        valid length" -- narrowing it to a possibly-zero-length tensor is what crashes the GPU
    ///        plugin's kernel-argument binding at chunk 0/warmup, see the op's class doc comment).
    ///        Instead, `valid_slots` says how many of `k_ring_windows`' `num_slots` ring slots
    ///        (NOT individual windows -- see `num_slots`) actually hold real history; this op's own
    ///        scoring kernel forces every ring window beyond `valid_slots * (Nk_ring / num_slots)` to
    ///        a masked (never top-k-selected) score, so those still-physically-present but not-yet-
    ///        written ring windows never influence the output `block_mask`.
    ///
    /// \param valid_slots  Scalar (rank 0 or 1) i32/i64 -- number of `k_ring_windows`' leading ring
    ///                     slots that hold real history (0 at warmup/chunk0, `num_slots` once the ring
    ///                     is fully populated). Unlike `topk`, this is unconditionally a runtime input
    ///                     (there is no fixed-attribute sibling constructor) because its whole purpose
    ///                     is to vary per inference call on an otherwise-static-shaped graph.
    /// \param num_slots    Ring slot count (e.g. `kv_len`) `k_ring_windows` is divided into --
    ///                     `k_ring_windows`'s own window count (`Nk_ring`) must be evenly divisible by
    ///                     this, each slot contributing `Nk_ring / num_slots` windows.
    DraftBlockMask(const Output<Node>& q_windows,
                   const Output<Node>& k_ring_windows,
                   const Output<Node>& k_cur_windows,
                   const Output<Node>& local_mask,
                   const Output<Node>& seqlen,
                   const Output<Node>& topk,
                   const Output<Node>& valid_slots,
                   int64_t num_heads,
                   int64_t num_slots,
                   int64_t batch_size = 1,
                   bool key_cache_by_channel = false);

    void validate_and_infer_types() override;
    bool visit_attributes(AttributeVisitor& visitor) override;
    std::shared_ptr<ov::Node> clone_with_new_inputs(const ov::OutputVector& new_args) const override;

    /// \brief Creates the canonical ve1 node from a legacy ("extension" version) IR node.
    /// @details See src/ops/legacy_upgrade.hpp. The legacy variant was selected by the input count (and
    ///          the removed `write_to_cache` attribute); this builds the matching fixed-arity node, sets
    ///          every attribute explicitly and returns exactly one output, like the legacy op.
    static ov::OutputVector create_from_legacy(const ov::OutputVector& inputs, ov::AttributeVisitor& visitor);

    bool has_evaluate() const override;
    bool evaluate(ov::TensorVector& outputs, const ov::TensorVector& inputs) const override;

    int64_t get_num_heads() const {
        return m_num_heads;
    }
    /// \brief Number of temporal blocks in query windows (attribute form).
    /// \note Returns the `-1` sentinel for the runtime forms (5/6/7 inputs), where `seqlen` is carried as a
    ///       validated placeholder input (Scheme B) and derived from `Nq / HW` at execution time.
    int64_t get_seqlen() const {
        return m_seqlen;
    }
    /// \note Returns the `-1` sentinel when constructed via a runtime-input constructor.
    int64_t get_topk() const {
        return m_topk;
    }
    int64_t get_batch_size() const {
        return m_batch_size;
    }
    /// \brief True when constructed via one of the dual-source ("ring"+"cur") constructors above,
    ///        false for the original single-source (`k_windows`) form.
    ///        Explicit attribute: it selects the input layout, so it must not be inferred from the
    ///        input count.
    bool is_multisource() const {
        return m_multisource;
    }
    /// \brief True when constructed via the `valid_slots`-accepting dual-source constructor above.
    ///        Always false when `is_multisource()` is false.
    bool has_valid_slots() const {
        return m_has_valid_slots;
    }
    /// \brief Number of inputs of each form (fixed per form).
    /// @details The runtime forms keep a `seqlen` input at its historical position (in front of `topk`), so that
    ///          an IR exported with the legacy `"extension"` opset version upgrades losslessly: the deserializer
    ///          walks the XML `<input><port>` list by index and addresses `ovNode->input(index)`, which must stay
    ///          in range. `seqlen` is validated (rank 0 or 1, i32/i64) but the execution semantics derive the value
    ///          from `Nq / HW`.
    ///          single source: 3 attributes, 5 with runtime `seqlen`+`topk`; dual source: 4 attributes, 6 with
    ///          runtime `seqlen`+`topk`, 7 with runtime `seqlen`+`topk` + `valid_slots`.
    enum Form : size_t {
        SINGLE_ATTRIBUTES = 3,
        SINGLE_RUNTIME_SEQLEN_TOPK = 5,
        DUAL_ATTRIBUTES = 4,
        DUAL_RUNTIME_SEQLEN_TOPK = 6,
        DUAL_VALID_SLOTS = 7,
    };
    /// \note Meaningful only when `has_valid_slots()` is true.
    int64_t get_num_slots() const {
        return m_num_slots;
    }
    /// \brief True selects BY_CHANNEL int8 quantization for the K-cache source (one affine
    ///        scale/zero-point pair per 16-token group per channel, PagedAttention's
    ///        `is_key_by_channel` convention); false (default) selects BY_TOKEN. Only meaningful
    ///        when the K-cache source (`k_windows`/`k_ring_windows`) is `u8` -- ignored otherwise
    ///        (there is no equivalent V-cache source on this op; pooling never applies to V).
    bool get_key_cache_by_channel() const {
        return m_key_cache_by_channel;
    }

private:
    int64_t m_num_heads = 0;
    int64_t m_seqlen = 0;
    int64_t m_topk = 0;
    int64_t m_batch_size = 1;
    int64_t m_num_slots = 0;
    bool m_key_cache_by_channel = false;
    bool m_multisource = false;
    bool m_has_valid_slots = false;
};

}  // namespace ov::op::extension::ve1
