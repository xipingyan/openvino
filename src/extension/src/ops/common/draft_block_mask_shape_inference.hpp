// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
#pragma once

#include "openvino/extension/dev/ops/ve1/draft_block_mask.hpp"
#include "ops/common/shape_infer_utils.hpp"

namespace ov::op::extension::ve1 {

template <class T, class TRShape = result_shape_t<T>>
std::vector<TRShape> shape_infer(const DraftBlockMask* op, const std::vector<T>& input_shapes) {
    using DimType = typename T::value_type;
    const auto input_size = input_shapes.size();
    NODE_SHAPE_INFER_CHECK(op,
                           input_shapes,
                           input_size == DraftBlockMask::SINGLE_ATTRIBUTES ||
                               input_size == DraftBlockMask::SINGLE_RUNTIME_SEQLEN_TOPK ||
                               input_size == DraftBlockMask::DUAL_ATTRIBUTES ||
                               input_size == DraftBlockMask::DUAL_RUNTIME_SEQLEN_TOPK ||
                               input_size == DraftBlockMask::DUAL_VALID_SLOTS,
                           "DraftBlockMask expects 3, 4, 5, 6 or 7 inputs.");

    // The source shape and the valid_slots form are attributes, not an input-count guess.
    const bool multisource = op->is_multisource();
    const bool has_valid_slots = op->has_valid_slots();
    const bool has_runtime_seqlen_topk =
        input_size == (multisource ? (has_valid_slots ? DraftBlockMask::DUAL_VALID_SLOTS
                                                      : DraftBlockMask::DUAL_RUNTIME_SEQLEN_TOPK)
                                   : DraftBlockMask::SINGLE_RUNTIME_SEQLEN_TOPK);
    const size_t mask_idx = multisource ? 3 : 2;

    const auto& q_shape = input_shapes[0];
    const auto& mask_shape = input_shapes[mask_idx];

    NODE_SHAPE_INFER_CHECK(op,
                           input_shapes,
                           q_shape.rank().compatible(3),
                           "q_windows must be rank 3: [Nq, block_s, D].");
    NODE_SHAPE_INFER_CHECK(op, input_shapes, mask_shape.rank().compatible(2), "local_mask must be rank 2: [HW, HW].");
    if (has_runtime_seqlen_topk) {
        // `seqlen` is a compatibility placeholder (its value is derived from Nq / HW at run time) but its rank is still
        // checked, so an IR whose scalar port carries a tensor is rejected.
        const size_t seqlen_idx = multisource ? 4 : 3;
        const size_t topk_idx = multisource ? 5 : 4;
        const auto& sr = input_shapes[seqlen_idx].rank();
        NODE_SHAPE_INFER_CHECK(op,
                               input_shapes,
                               sr.is_dynamic() || sr.get_length() == 0 || sr.get_length() == 1,
                               "seqlen input must be rank 0 or 1.");
        const auto& r = input_shapes[topk_idx].rank();
        NODE_SHAPE_INFER_CHECK(op,
                               input_shapes,
                               r.is_dynamic() || r.get_length() == 0 || r.get_length() == 1,
                               "topk input must be rank 0 or 1.");
    }
    if (has_valid_slots) {
        constexpr size_t valid_slots_idx = 6;
        const auto& r = input_shapes[valid_slots_idx].rank();
        NODE_SHAPE_INFER_CHECK(op,
                               input_shapes,
                               r.is_dynamic() || r.get_length() == 0 || r.get_length() == 1,
                               "valid_slots input must be rank 0 or 1.");
    }

    const auto num_heads = op->get_num_heads();
    const auto batch_size = op->get_batch_size();

    DimType Nq = q_shape.rank().is_static() ? q_shape[0] : DimType();
    const DimType D = q_shape.rank().is_static() ? q_shape[2] : DimType();

    // Total output key-window columns: single-source's own Nk, or multisource's Nk_ring + Nk_cur
    // (a plain sum -- unlike BlockSparseAttention's block-count columns, DraftBlockMask's output
    // columns map 1:1 to input windows, no block_size division involved).
    DimType Nk{};
    if (!multisource) {
        const auto& k_shape = input_shapes[1];
        NODE_SHAPE_INFER_CHECK(op,
                               input_shapes,
                               k_shape.rank().compatible(3),
                               "k_windows must be rank 3: [Nk, block_s, D].");
        if (k_shape.rank().is_static()) {
            Nk = k_shape[0];
        }
    } else {
        const auto& k_ring_shape = input_shapes[1];
        const auto& k_cur_shape = input_shapes[2];
        // k_ring_windows is rank 3 (pre-windowed [Nk_ring, block_s, D], the fp16 path) or rank 4
        // (raw, unwindowed cache [1, Lk_cache, Hkv, E(+4)] -- the int8-cache path, only reachable
        // together with has_valid_slots(); see ov::op::internal::DraftBlockMask's class doc comment
        // on why compression requires consuming the cache Parameter directly, with no external
        // reshape to windows). Nk_ring is read directly off dim 0 in the rank-3 case, or derived as
        // Lk_cache/block_s (block_s = q_windows' own dim 1) in the rank-4 case -- both give the same
        // logical window count, see draft_block_mask_pool.cm's addressing-equivalence note.
        NODE_SHAPE_INFER_CHECK(op,
                               input_shapes,
                               k_ring_shape.rank().compatible(3) || k_ring_shape.rank().compatible(4),
                               "k_ring_windows must be rank 3 or 4.");
        NODE_SHAPE_INFER_CHECK(op, input_shapes, k_cur_shape.rank().compatible(3), "k_cur_windows must be rank 3.");
        DimType Nk_ring;
        if (k_ring_shape.rank().is_static() && k_ring_shape.rank().get_length() == 4) {
            if (k_ring_shape[1].is_static() && q_shape.rank().is_static() && q_shape[1].is_static() &&
                q_shape[1].get_length() > 0) {
                Nk_ring = DimType(k_ring_shape[1].get_length() / q_shape[1].get_length());
            }
        } else {
            Nk_ring = k_ring_shape.rank().is_static() ? k_ring_shape[0] : DimType();
        }
        const DimType Nk_cur = k_cur_shape.rank().is_static() ? k_cur_shape[0] : DimType();
        if (Nk_ring.is_static() && Nk_cur.is_static()) {
            Nk = DimType(Nk_ring.get_length() + Nk_cur.get_length());
        }
    }

    if (D.is_static()) {
        NODE_SHAPE_INFER_CHECK(op,
                               input_shapes,
                               D.get_length() % num_heads == 0,
                               "q_windows/k_windows feature dim (",
                               D,
                               ") must be divisible by num_heads (",
                               num_heads,
                               ").");
    }

    // local_mask is always square: [HW, HW]. HW is local_mask's own extent -- the single source of
    // truth, never derived from Nq/Nk/seqlen. This check needs no seqlen VALUE, so it runs
    // unconditionally (every input-count case).
    DimType HW;
    if (mask_shape.rank().is_static()) {
        HW = mask_shape[0];
        if (mask_shape[0].is_static() && mask_shape[1].is_static()) {
            NODE_SHAPE_INFER_CHECK(op,
                                   input_shapes,
                                   mask_shape[0].get_length() == mask_shape[1].get_length(),
                                   "local_mask must be square: [HW, HW], got ",
                                   mask_shape,
                                   ".");
        }
    }

    // Each K source's own window count (Nk_source / HW) must independently be a whole number of
    // temporal groups -- NOT just their sum: `build_draft_mask_gpu_multisource`'s pooling tiles the
    // local-window bias via `kj % HW` against each source's OWN window index, so a source whose own
    // window count isn't a multiple of HW would corrupt that tiling even if ring+cur's sum happens
    // to be divisible by HW. (Nk's own temporal group count being independent of seqlen in general
    // -- e.g. a streaming decoder's accumulated cache growing past the current query window -- is
    // why this needs no seqlen VALUE either, same as the pre-existing single-source check.)
    if (HW.is_static() && HW.get_length() > 0) {
        if (!multisource) {
            if (Nk.is_static()) {
                NODE_SHAPE_INFER_CHECK(op,
                                       input_shapes,
                                       Nk.get_length() % HW.get_length() == 0,
                                       "k_windows block count (",
                                       Nk,
                                       ") must be divisible by local_mask's HW (",
                                       HW,
                                       ").");
            }
        } else {
            const auto& k_ring_shape = input_shapes[1];
            const auto& k_cur_shape = input_shapes[2];
            // Mirrors the Nk_ring derivation above: rank 3 reads dim 0 directly, rank 4 (int8-cache,
            // raw) derives Lk_cache/block_s.
            DimType nk_ring_for_hw_check;
            if (k_ring_shape.rank().is_static() && k_ring_shape.rank().get_length() == 4) {
                if (k_ring_shape[1].is_static() && q_shape.rank().is_static() && q_shape[1].is_static() &&
                    q_shape[1].get_length() > 0) {
                    nk_ring_for_hw_check = DimType(k_ring_shape[1].get_length() / q_shape[1].get_length());
                }
            } else {
                nk_ring_for_hw_check = k_ring_shape.rank().is_static() ? k_ring_shape[0] : DimType();
            }
            if (nk_ring_for_hw_check.is_static()) {
                NODE_SHAPE_INFER_CHECK(op,
                                       input_shapes,
                                       nk_ring_for_hw_check.get_length() % HW.get_length() == 0,
                                       "k_ring_windows block count (",
                                       nk_ring_for_hw_check,
                                       ") must be divisible by local_mask's HW (",
                                       HW,
                                       ").");
            }
            if (k_cur_shape.rank().is_static() && k_cur_shape[0].is_static()) {
                NODE_SHAPE_INFER_CHECK(op,
                                       input_shapes,
                                       k_cur_shape[0].get_length() % HW.get_length() == 0,
                                       "k_cur_windows block count (",
                                       k_cur_shape[0],
                                       ") must be divisible by local_mask's HW (",
                                       HW,
                                       ").");
            }
        }
    }

    // `seqlen` is a compile-time attribute only in the 3/4-input case -- the Nq == seqlen * HW
    // cross-check below needs its VALUE, which does not exist in the runtime-`seqlen`+`topk` forms
    // (5/6/7 inputs), where seqlen is instead derived from Nq / HW at execution time. This mirrors
    // BlockSparseAttention's shape_infer having no analogous cross-check on its optional runtime
    // `scale` input: the runtime-input path simply narrows the output shape from whatever
    // Nq/Nk/num_heads/batch_size already give it, deferring seqlen/topk-dependent validation to the
    // CM implementation and to DraftBlockMask::evaluate() for the CPU path.
    if (!has_runtime_seqlen_topk) {
        const auto seqlen = op->get_seqlen();
        if (Nq.is_static()) {
            NODE_SHAPE_INFER_CHECK(op,
                                   input_shapes,
                                   Nq.get_length() % seqlen == 0,
                                   "q_windows block count (",
                                   Nq,
                                   ") must be divisible by seqlen (",
                                   seqlen,
                                   ").");
        }
        if (HW.is_static() && Nq.is_static()) {
            NODE_SHAPE_INFER_CHECK(op,
                                   input_shapes,
                                   Nq.get_length() == seqlen * HW.get_length(),
                                   "q_windows block count (",
                                   Nq,
                                   ") must equal seqlen (",
                                   seqlen,
                                   ") * local_mask's HW (",
                                   HW,
                                   ").");
        }
    }

    auto output_shape = TRShape{DimType(batch_size), DimType(num_heads), Nq, Nk};
    return {output_shape};
}

}  // namespace ov::op::extension::ve1
