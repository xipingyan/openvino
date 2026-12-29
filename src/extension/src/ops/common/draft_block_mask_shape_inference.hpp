// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
#pragma once

#include <string>

#include "openvino/extension/dev/ops/ve1/draft_block_mask.hpp"
#include "ops/common/draft_block_mask_resolve.hpp"
#include "ops/common/shape_infer_utils.hpp"

namespace ov::op::extension::ve1 {

// Shapes of DraftBlockMask. The geometry (window counts, the layout rules) is resolved once by
// resolve_draft_block_mask() (ops/common/draft_block_mask_resolve.hpp), which the GPU provider uses as well; this function
// keeps the per-input rank checks and renders the failures resolve_* reports for a malformed node.
template <class T, class TRShape = result_shape_t<T>>
std::vector<TRShape> shape_infer(const DraftBlockMask* op, const std::vector<T>& input_shapes) {
    using DimType = typename T::value_type;
    // LEGACY WORKAROUND: 7 inputs is a node upgraded from a 7-port legacy IR; input 6 (`seqlen`) is ignored.
    NODE_SHAPE_INFER_CHECK(op,
                           input_shapes,
                           input_shapes.size() == DraftBlockMask::kInputs ||
                               input_shapes.size() == DraftBlockMask::kLegacyInputs,
                           "DraftBlockMask expects 6 inputs (7 with the ignored legacy seqlen input).");

    const auto& q_shape = input_shapes[DraftBlockMask::Q_WINDOWS];
    const auto& k_cur_shape = input_shapes[DraftBlockMask::K_CUR];
    const auto& mask_shape = input_shapes[DraftBlockMask::LOCAL_MASK];

    NODE_SHAPE_INFER_CHECK(op,
                           input_shapes,
                           q_shape.rank().compatible(3),
                           "q_windows must be rank 3: [Nq, block_s, D].");
    NODE_SHAPE_INFER_CHECK(op, input_shapes, mask_shape.rank().compatible(2), "local_mask must be rank 2: [HW, HW].");
    for (const auto idx : {DraftBlockMask::TOPK, DraftBlockMask::VALID_SLOTS}) {
        const auto& r = input_shapes[idx].rank();
        NODE_SHAPE_INFER_CHECK(op,
                               input_shapes,
                               r.is_dynamic() || r.get_length() == 0 || r.get_length() == 1,
                               idx == DraftBlockMask::TOPK ? "topk" : "valid_slots",
                               " input must be rank 0 or 1.");
    }
    NODE_SHAPE_INFER_CHECK(op,
                           input_shapes,
                           k_cur_shape.rank().compatible(3),
                           "k_cur_windows must be rank 3.");

    DraftBlockMaskGeometry g;
    DraftBlockMaskInputs in;
    in.rank = [&](size_t i) {
        return input_shapes[i].rank().is_static() ? input_shapes[i].rank().get_length() : int64_t{-1};
    };
    in.dim = [&](size_t i, size_t d) {
        const auto& shape = input_shapes[i];
        return shape.rank().is_static() && shape.rank().get_length() > static_cast<int>(d) && shape[d].is_static()
                   ? shape[d].get_length()
                   : int64_t{-1};
    };
    const auto fail = [&](const std::string& why) {
        NODE_SHAPE_INFER_CHECK(op, input_shapes, false, why);
    };
    if (!resolve_draft_block_mask(op->get_k_ring_layout(), in, g, fail)) {
        return {TRShape{}};  // resolve_* always reports through `fail`, which throws
    }

    const auto num_heads = op->get_num_heads();
    // Nq is carried over verbatim (symbol and interval): a consumer of the mask indexes it with the same axis as
    // q_windows. A query of dynamic rank has no extent to carry over.
    const auto Nq = q_shape.rank().is_static() ? DimType(q_shape[0]) : DimType();
    const DimType D = g.feature_dim;
    const DimType Nk_ring = g.nk_ring;
    const DimType Nk_cur = g.num_k_cur_windows;
    const DimType Nk = g.nk;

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
    if (Nk_ring.is_static()) {
        NODE_SHAPE_INFER_CHECK(op,
                               input_shapes,
                               Nk_ring.get_length() % op->get_num_slots() == 0,
                               "k_ring_windows block count (",
                               Nk_ring,
                               ") must be divisible by num_slots (",
                               op->get_num_slots(),
                               ").");
    }

    // local_mask is always square: [HW, HW]. HW is local_mask's own extent -- the single source of truth, never
    // derived from Nq/Nk.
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

    // Each K source's own window count must independently be a whole number of temporal groups -- NOT just their sum:
    // the pooling tiles the local-window bias via `kj % HW` against each source's OWN window index, so a source whose
    // own window count isn't a multiple of HW would corrupt that tiling even if ring+cur's sum happens to be
    // divisible by HW.
    if (HW.is_static() && HW.get_length() > 0) {
        if (Nk_ring.is_static()) {
            NODE_SHAPE_INFER_CHECK(op,
                                   input_shapes,
                                   Nk_ring.get_length() % HW.get_length() == 0,
                                   "k_ring_windows block count (",
                                   Nk_ring,
                                   ") must be divisible by local_mask's HW (",
                                   HW,
                                   ").");
        }
        if (Nk_cur.is_static()) {
            NODE_SHAPE_INFER_CHECK(op,
                                   input_shapes,
                                   Nk_cur.get_length() % HW.get_length() == 0,
                                   "k_cur_windows block count (",
                                   Nk_cur,
                                   ") must be divisible by local_mask's HW (",
                                   HW,
                                   ").");
        }
    }

    // The mask is batch-independent: a single batch slice, broadcast by the consumer.
    return {TRShape{DimType(1), DimType(num_heads), Nq, Nk}};
}

}  // namespace ov::op::extension::ve1
