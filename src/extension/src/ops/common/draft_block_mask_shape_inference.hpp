// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
#pragma once

#include "openvino/extension/dev/ops/ve1/draft_block_mask.hpp"
#include "ops/common/shape_infer_utils.hpp"

namespace ov::op::extension::ve1 {

// Window count of the K ring, the single derivation shared by shape inference and validation:
//   rank 3 (uncompressed layout): the pre-windowed [Nk_ring, block_s, D] view, Nk_ring is dim 0;
//   rank 4 (u8 layouts): the raw, unwindowed int8 cache [1, Lk_cache, Hkv, E(+meta)] -- Nk_ring = Lk_cache / block_s
//     (block_s = q_windows' own dim 1), which requires Lk_cache % block_s == 0: a cache with a partial trailing
//     window cannot be addressed by whole windows, so it is rejected instead of silently truncated.
//     The make_stages() defines (WINDOW_TOKENS) read dim 1 as the cache's own Lk_cache: the leading cache axis is
//     always a single batch slice, so dim 0 must be 1.
// Dynamic while a needed extent is dynamic.
template <class T>
typename T::value_type derive_nk_ring(const ov::Node* op, const std::vector<T>& input_shapes) {
    using DimType = typename T::value_type;
    const auto& q_shape = input_shapes[DraftBlockMask::Q_WINDOWS];
    const auto& k_ring_shape = input_shapes[DraftBlockMask::K_RING];
    if (!k_ring_shape.rank().is_static()) {
        return DimType();
    }
    if (k_ring_shape.rank().get_length() == 3) {
        return k_ring_shape[0];
    }
    if (!k_ring_shape[1].is_static() || !q_shape.rank().is_static() || !q_shape[1].is_static()) {
        return DimType();
    }
    NODE_SHAPE_INFER_CHECK(op,
                           input_shapes,
                           k_ring_shape[0].compatible(1),
                           "k_ring_windows must be a single batch slice: dim 0 must be 1, got ",
                           k_ring_shape[0],
                           ".");
    const auto block_s = q_shape[1].get_length();
    const auto lk_cache = k_ring_shape[1].get_length();
    NODE_SHAPE_INFER_CHECK(op, input_shapes, block_s > 0, "q_windows block_s must be positive.");
    NODE_SHAPE_INFER_CHECK(op,
                           input_shapes,
                           lk_cache % block_s == 0,
                           "k_ring_windows Lk_cache (",
                           lk_cache,
                           ") must be divisible by block_s (",
                           block_s,
                           ").");
    return DimType(lk_cache / block_s);
}

template <class T, class TRShape = result_shape_t<T>>
std::vector<TRShape> shape_infer(const DraftBlockMask* op, const std::vector<T>& input_shapes) {
    using DimType = typename T::value_type;
    NODE_SHAPE_INFER_CHECK(op,
                           input_shapes,
                           input_shapes.size() == DraftBlockMask::kInputs,
                           "DraftBlockMask expects 6 inputs.");

    const auto& q_shape = input_shapes[DraftBlockMask::Q_WINDOWS];
    const auto& k_ring_shape = input_shapes[DraftBlockMask::K_RING];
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

    // The rank of k_ring_windows follows its layout: rank 3 pre-windowed floating-point, rank 4 the raw u8 cache.
    NODE_SHAPE_INFER_CHECK(op,
                           input_shapes,
                           k_ring_shape.rank().compatible(op->is_k_ring_compressed() ? 4 : 3),
                           "k_ring_windows must be rank ",
                           op->is_k_ring_compressed() ? 4 : 3,
                           " for k_ring_layout '",
                           op->get_k_ring_layout(),
                           "'.");
    NODE_SHAPE_INFER_CHECK(op, input_shapes, k_cur_shape.rank().compatible(3), "k_cur_windows must be rank 3.");

    const auto num_heads = op->get_num_heads();
    const DimType Nq = q_shape.rank().is_static() ? q_shape[0] : DimType();
    const DimType D = q_shape.rank().is_static() ? q_shape[2] : DimType();

    // Total output key-window columns: Nk_ring + Nk_cur (a plain sum -- unlike BlockSparseAttention's block-count
    // columns, DraftBlockMask's output columns map 1:1 to input windows, no block_size division involved).
    const DimType Nk_ring = derive_nk_ring(op, input_shapes);
    const DimType Nk_cur = k_cur_shape.rank().is_static() ? k_cur_shape[0] : DimType();
    DimType Nk;
    if (Nk_ring.is_static() && Nk_cur.is_static()) {
        Nk = DimType(Nk_ring.get_length() + Nk_cur.get_length());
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
