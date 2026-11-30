// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
#pragma once

#include <string_view>

#include "openvino/extension/dev/ops/ve1/block_sparse_attention.hpp"
#include "ops/common/shape_infer_utils.hpp"

namespace ov::op::extension::ve1 {

// Shared by both the single-source (4/5-input) and dual-source (6/7-input) forms: validates one
// key/value source's shape against the running (b_dim, hkv_dim, e_dim, ev_dim) accumulators and
// folds its own Lk into `lk_dim_out` (summed across sources for the dual-source case -- see the
// `lk_dim_out` doc at each call site below).
template <class T>
void merge_kv_source_shape(const ov::Node* op,
                           const std::vector<T>& input_shapes,
                           const T& k_shape,
                           const T& v_shape,
                           typename T::value_type& b_dim,
                           typename T::value_type& hkv_dim,
                           typename T::value_type& e_dim,
                           typename T::value_type& ev_dim,
                           typename T::value_type& lk_dim_out,
                           std::string_view source_name) {
    using DimType = typename T::value_type;
    // Single-source callers pass an empty `source_name`; prepend it (with its separating space)
    // only when non-empty, so the single-source message doesn't end up with "...of  key..." (two
    // consecutive spaces).
    const std::string source_prefix = source_name.empty() ? std::string() : std::string(source_name) + " ";
    DimType lk_dim{};
    if (k_shape.rank().is_static()) {
        // Key/value batch is not broadcastable against query (unlike block_mask's Bm below):
        // evaluate() and the reference/GPU kernels index key/value with the query's own batch
        // index directly, with no broadcast fallback, so a mismatched-but-broadcast-compatible
        // (e.g. 1 vs B) key/value batch would read out of bounds. Use a strict merge.
        NODE_SHAPE_INFER_CHECK(op,
                               input_shapes,
                               DimType::merge(b_dim, b_dim, k_shape[0]),
                               "Batch dim of ",
                               source_prefix,
                               "key is not compatible with query/other sources.");
        NODE_SHAPE_INFER_CHECK(op,
                               input_shapes,
                               DimType::merge(hkv_dim, hkv_dim, k_shape[2]),
                               "Hkv dim of ",
                               source_prefix,
                               "key is not compatible with other sources.");
        NODE_SHAPE_INFER_CHECK(op,
                               input_shapes,
                               DimType::merge(e_dim, e_dim, k_shape[3]),
                               "Feature dim (E) of ",
                               source_prefix,
                               "key is not compatible with query.");
        lk_dim = k_shape[1];
    }
    if (v_shape.rank().is_static()) {
        NODE_SHAPE_INFER_CHECK(op,
                               input_shapes,
                               DimType::merge(b_dim, b_dim, v_shape[0]),
                               "Batch dim of ",
                               source_prefix,
                               "value is not compatible with query/other sources.");
        NODE_SHAPE_INFER_CHECK(op,
                               input_shapes,
                               DimType::merge(lk_dim, lk_dim, v_shape[1]),
                               "Lk dim of ",
                               source_prefix,
                               "value is not compatible with its own key.");
        NODE_SHAPE_INFER_CHECK(op,
                               input_shapes,
                               DimType::merge(hkv_dim, hkv_dim, v_shape[2]),
                               "Hkv dim of ",
                               source_prefix,
                               "value is not compatible with its own key.");
        ev_dim = v_shape[3];
    }
    lk_dim_out = lk_dim;
}

template <class T, class TRShape = result_shape_t<T>>
std::vector<TRShape> shape_infer(const BlockSparseAttention* op, const std::vector<T>& input_shapes) {
    using DimType = typename T::value_type;
    const auto& input_size = input_shapes.size();
    NODE_SHAPE_INFER_CHECK(op,
                           input_shapes,
                           input_size == 4 || input_size == 5 || input_size == 6 || input_size == 7 || input_size == 8,
                           "BlockSparseAttention expects 4, 5, 6, 7, or 8 inputs.");
    // A trailing `write_indices` input (present when `op->get_write_to_cache()`, making input_size 7
    // or 8 instead of 6 or 7) never affects output shape -- it just names where in `key_cache`/
    // `value_cache` (themselves already validated above as the dual-source read/write-back buffer,
    // see the class doc comment) `key_cur`/`value_cur` get scattered -- so `mask_idx` below (derived
    // purely from `multisource`) and everything else past this point is unaffected: no code here
    // reads any input beyond index 5 (block_mask).

    const bool multisource = input_size >= 6;
    const auto& q_shape = input_shapes[0];
    const auto& mask_shape = multisource ? input_shapes[5] : input_shapes[3];

    NODE_SHAPE_INFER_CHECK(op, input_shapes, q_shape.rank().compatible(4), "query must be rank 4: [B, Lq, Hq, E].");
    NODE_SHAPE_INFER_CHECK(op,
                           input_shapes,
                           mask_shape.rank().compatible(4),
                           "block_mask must be rank 4: [Bm, Hm, num_q_blocks, num_kv_blocks(_cache+_cur)].");

    const auto block_size_q = op->get_block_size_q();
    const auto block_size_kv = op->get_block_size_kv();

    DimType b_dim{}, hq_dim{}, e_dim{}, hkv_dim{}, ev_dim{};
    if (q_shape.rank().is_static()) {
        b_dim = q_shape[0];
        hq_dim = q_shape[2];
        e_dim = q_shape[3];
    }
    const auto& lq_dim = q_shape.rank().is_static() ? q_shape[1] : DimType{};

    // Expected block_mask key-block column count: single-source's ceil(Lk/block_size_kv), or
    // multisource's ceil(Lk_cache/block_size_kv) + ceil(Lk_cur/block_size_kv) (the SUM of each
    // source's own ceil, not ceil of the summed token count -- those only coincide when both
    // sources are exact multiples of block_size_kv, which FlashVSR's own usage guarantees but this
    // op does not assume; matches the GPU kernel's `num_k_blocks_cache + num_k_blocks_cur` argument,
    // computed from each source's own length independently). `-1` means "not yet known" (some
    // source's Lk is still dynamic).
    int64_t expected_mask_kv_blocks = -1;
    if (!multisource) {
        const auto& k_shape = input_shapes[1];
        const auto& v_shape = input_shapes[2];
        NODE_SHAPE_INFER_CHECK(op, input_shapes, k_shape.rank().compatible(4), "key must be rank 4: [B, Lk, Hkv, E].");
        NODE_SHAPE_INFER_CHECK(op,
                               input_shapes,
                               v_shape.rank().compatible(4),
                               "value must be rank 4: [B, Lk, Hkv, Ev].");
        DimType lk_dim{};
        merge_kv_source_shape(op, input_shapes, k_shape, v_shape, b_dim, hkv_dim, e_dim, ev_dim, lk_dim, "");
        if (lk_dim.is_static()) {
            expected_mask_kv_blocks = (lk_dim.get_length() + block_size_kv - 1) / block_size_kv;
        }
    } else {
        const auto& k_cache = input_shapes[1];
        const auto& v_cache = input_shapes[2];
        const auto& k_cur = input_shapes[3];
        const auto& v_cur = input_shapes[4];
        NODE_SHAPE_INFER_CHECK(op, input_shapes, k_cache.rank().compatible(4), "key_cache must be rank 4.");
        NODE_SHAPE_INFER_CHECK(op, input_shapes, v_cache.rank().compatible(4), "value_cache must be rank 4.");
        NODE_SHAPE_INFER_CHECK(op, input_shapes, k_cur.rank().compatible(4), "key_cur must be rank 4.");
        NODE_SHAPE_INFER_CHECK(op, input_shapes, v_cur.rank().compatible(4), "value_cur must be rank 4.");
        DimType lk_cache_dim{}, lk_cur_dim{};
        merge_kv_source_shape(op, input_shapes, k_cache, v_cache, b_dim, hkv_dim, e_dim, ev_dim, lk_cache_dim, "cache");
        merge_kv_source_shape(op, input_shapes, k_cur, v_cur, b_dim, hkv_dim, e_dim, ev_dim, lk_cur_dim, "cur");
        if (lk_cache_dim.is_static() && lk_cur_dim.is_static()) {
            const int64_t cache_blocks = (lk_cache_dim.get_length() + block_size_kv - 1) / block_size_kv;
            const int64_t cur_blocks = (lk_cur_dim.get_length() + block_size_kv - 1) / block_size_kv;
            expected_mask_kv_blocks = cache_blocks + cur_blocks;
        }
    }

    if (hq_dim.is_static() && hkv_dim.is_static()) {
        NODE_SHAPE_INFER_CHECK(op,
                               input_shapes,
                               hkv_dim.get_length() > 0 && hq_dim.get_length() % hkv_dim.get_length() == 0,
                               "Hq (",
                               hq_dim,
                               ") must be evenly divisible by Hkv (",
                               hkv_dim,
                               ").");
    }

    if (mask_shape.rank().is_static()) {
        // block_mask's Bm genuinely broadcasts (unlike key/value's batch above): evaluate() and
        // the reference explicitly index it as `min(b, Bm - 1)`. Validate compatibility without
        // merging it into b_dim -- the output batch is derived from query/key/value alone (see
        // the `b_dim` used to build output_shape below), matching evaluate()'s `B = q_shape[0]`.
        const auto& bm_dim = mask_shape[0];
        if (bm_dim.is_static() && b_dim.is_static()) {
            NODE_SHAPE_INFER_CHECK(op,
                                   input_shapes,
                                   bm_dim.get_length() == 1 || bm_dim.get_length() == b_dim.get_length(),
                                   "block_mask batch dim (",
                                   bm_dim,
                                   ") must be 1 or equal to B (",
                                   b_dim,
                                   ").");
        }

        const auto& hm_dim = mask_shape[1];
        if (hm_dim.is_static() && (hq_dim.is_static() || hkv_dim.is_static())) {
            const auto hm = hm_dim.get_length();
            const bool matches_hkv = hkv_dim.is_static() && hm == hkv_dim.get_length();
            const bool matches_hq = hq_dim.is_static() && hm == hq_dim.get_length();
            NODE_SHAPE_INFER_CHECK(op,
                                   input_shapes,
                                   hm == 1 || matches_hkv || matches_hq,
                                   "block_mask head dim (",
                                   hm_dim,
                                   ") must be 1, Hkv, or Hq.");
        }

        if (mask_shape[2].is_static() && lq_dim.is_static()) {
            NODE_SHAPE_INFER_CHECK(
                op,
                input_shapes,
                mask_shape[2].get_length() == (lq_dim.get_length() + block_size_q - 1) / block_size_q,
                "block_mask query-block dim must equal ceil(Lq / block_size_q).");
        }
        if (mask_shape[3].is_static() && expected_mask_kv_blocks >= 0) {
            NODE_SHAPE_INFER_CHECK(op,
                                   input_shapes,
                                   mask_shape[3].get_length() == expected_mask_kv_blocks,
                                   multisource ? "block_mask key-block dim must equal "
                                                 "ceil(Lk_cache/block_size_kv) + ceil(Lk_cur/block_size_kv)."
                                               : "block_mask key-block dim must equal ceil(Lk / block_size_kv).");
        }
    }

    auto output_shape = TRShape{b_dim, lq_dim, hq_dim, ev_dim};
    return {output_shape};
}

}  // namespace ov::op::extension::ve1
