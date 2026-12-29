// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
#pragma once

#include <functional>
#include <string>

#include "openvino/core/partial_shape.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/extension/dev/ops/ve1/draft_block_mask.hpp"

// The window-count and ring-layout resolution of DraftBlockMask (src/extension/AGENTS.md R5: header-only, core headers
// only), shared by the operation's shape inference and the GPU provider's validate() / infer_outputs(). The num_slots,
// square local_mask and HW divisibility rules live in the shape inference; device limits live in the provider.
namespace ov::op::extension::ve1 {

/// @brief How a resolution reads the inputs. An operation builds it from its partial shapes, a provider from its node
/// view.
struct DraftBlockMaskInputs {
    /// Element type of input `i`; `element::dynamic` when unknown.
    std::function<ov::element::Type(size_t)> type;
    /// Rank of input `i`; -1 when dynamic (an operation) or unknown. A rank-0 scalar has rank 0.
    std::function<int64_t(size_t)> rank;
    /// Extent `d` of input `i`; -1 when dynamic.
    std::function<int64_t(size_t, size_t)> dim;
};

/// @brief Resolved geometry of one DraftBlockMask node. A value derived from a dynamic extent stays dynamic.
struct DraftBlockMaskGeometry {
    /// Element type of every window source (q_windows, the uncompressed k_ring, k_cur_windows).
    ov::element::Type data_type = ov::element::dynamic;
    ov::Dimension feature_dim, num_k_cur_windows;
    /// Nk_ring: the ring's window count (dim 0 of the rank-3 ring, Lk_cache / block_s of the raw cache).
    ov::Dimension nk_ring;
    /// Nk = Nk_ring + Nk_cur.
    ov::Dimension nk;
};

/// @brief Resolve the geometry of a DraftBlockMask node with `k_ring_layout`.
/// @param[in] fail Reports the concrete failure and is called at most once.
/// @return false when the inputs describe no DraftBlockMask node.
template <class Fail>
bool resolve_draft_block_mask(const std::string& k_ring_layout,
                              const DraftBlockMaskInputs& in,
                              DraftBlockMaskGeometry& g,
                              const Fail& fail) {
    using Dim = ov::Dimension;
    using Idx = DraftBlockMask;
    const auto dim_of = [&](size_t i, size_t d) {
        return Dim(in.dim(i, d));
    };
    g = DraftBlockMaskGeometry{};
    const bool compressed = k_ring_layout != Idx::kLayoutUncompressed;
    g.feature_dim = dim_of(Idx::Q_WINDOWS, 2);
    g.num_k_cur_windows = dim_of(Idx::K_CUR, 0);

    // The rank of k_ring_windows follows its layout: rank 3 is the pre-windowed floating point view, rank 4 the raw u8
    // cache. An unknown rank (-1) is compatible with both; rank 0 is a known, wrong rank.
    const int64_t ring_rank = in.rank(Idx::K_RING);
    const int64_t expected_ring_rank = compressed ? 4 : 3;
    if (ring_rank != -1 && ring_rank != expected_ring_rank) {
        fail("k_ring_windows must be rank " + std::to_string(expected_ring_rank) + " for k_ring_layout '" +
             k_ring_layout + "'.");
        return false;
    }
    // Operation shape inference supplies no element types.
    const auto type_of = [&](size_t i) {
        return in.type ? in.type(i) : ov::element::Type(ov::element::dynamic);
    };
    const ov::element::Type ring_type = type_of(Idx::K_RING);
    if (compressed && !ring_type.is_dynamic() && ring_type != ov::element::u8) {
        fail("k_ring_layout '" + k_ring_layout + "' requires a u8 k_ring_windows.");
        return false;
    }
    // The window sources share one floating point type (the raw cache carries no compute type of its own).
    ov::element::Type data_type = type_of(Idx::Q_WINDOWS);
    if (!ov::element::Type::merge(data_type, data_type, type_of(Idx::K_CUR))) {
        fail("q_windows and k_cur_windows must have the same element type.");
        return false;
    }
    if (!compressed && !ov::element::Type::merge(data_type, data_type, ring_type)) {
        fail("q_windows and k_ring_windows must have the same element type.");
        return false;
    }
    g.data_type = data_type;

    if (!compressed) {
        g.nk_ring = dim_of(Idx::K_RING, 0);
    } else {
        // The raw cache is one batch slice: the pooling stage reads dim 0 as the slice it pools and the mask is computed
        // once for batch 1. A dynamic dim 0 is never read as a value (R5), so only a static batch can be refused.
        const Dim cache_batch = dim_of(Idx::K_RING, 0);
        if (cache_batch.is_static() && cache_batch.get_length() != 1) {
            fail("k_ring_windows must be a single batch slice: dim 0 must be 1, got " +
                 std::to_string(cache_batch.get_length()) + ".");
            return false;
        }
        const Dim lk_cache = dim_of(Idx::K_RING, 1);
        const Dim block_s = dim_of(Idx::Q_WINDOWS, 1);
        if (lk_cache.is_static() && block_s.is_static()) {
            if (block_s.get_length() <= 0) {
                fail("q_windows block_s must be positive.");
                return false;
            }
            if (lk_cache.get_length() % block_s.get_length() != 0) {
                fail("k_ring_windows Lk_cache (" + std::to_string(lk_cache.get_length()) +
                     ") must be divisible by block_s (" + std::to_string(block_s.get_length()) + ").");
                return false;
            }
            g.nk_ring = Dim(lk_cache.get_length() / block_s.get_length());
        }
    }
    if (g.nk_ring.is_static() && g.num_k_cur_windows.is_static()) {
        g.nk = Dim(g.nk_ring.get_length() + g.num_k_cur_windows.get_length());
    }
    return true;
}

}  // namespace ov::op::extension::ve1
