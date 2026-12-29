// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// int8 KV-cache packing of the block-sparse attention family (BlockSparseAttention / DualSourceBlockSparseAttention /
// BlockSparseAttentionWithCacheWrite): the layout of the packed cache and the two directions of the mapping between
// the logical head size and the physical last dimension of key_cache / value_cache.
//
// BY_TOKEN appends a fixed packed (f16 scale, f16 zero-point) pair per token, kByTokenMetaWidth `u8` bytes wide.
// BY_CHANNEL appends one such pair per channel per kByChannelGroupSize-token group instead, so its total width scales
// with the logical head size rather than staying fixed.
//
// The op class (packed_cache_last_dim(), its public dev API inverse) and the GPU provider (logical_head_size(), which
// reads the physical cache back) must agree byte for byte, so both directions live here.
#pragma once

#include <cstdint>

#include "openvino/core/except.hpp"

namespace ov::op::extension {

// Width in `u8` bytes of the packed (f16 scale, f16 zero-point) pair appended per token, or per channel per group.
constexpr int64_t kByTokenMetaWidth = 4;
// Number of tokens one packed (scale, zero-point) pair of the BY_CHANNEL layout covers.
constexpr int64_t kByChannelGroupSize = 16;

// Logical (unpacked) head size of a `physical`-wide `u8`-packed key_cache / value_cache last dimension, or
// `physical` itself when the cache is not compressed.
inline int64_t logical_head_size(int64_t physical, bool compressed, bool by_channel) {
    if (by_channel) {
        OPENVINO_ASSERT((physical * kByChannelGroupSize) % (kByChannelGroupSize + kByTokenMetaWidth) == 0,
                        "BlockSparseAttention: key_cache's last dim (",
                        physical,
                        ") is not consistent with a BY_CHANNEL-packed logical head size");
        return physical * kByChannelGroupSize / (kByChannelGroupSize + kByTokenMetaWidth);
    }
    return compressed ? physical - kByTokenMetaWidth : physical;
}

// Physical last dimension of a compressed cache for a `head_dim`-wide logical head: the inverse of logical_head_size().
inline int64_t packed_cache_last_dim(int64_t head_dim, bool compressed, bool by_channel) {
    if (!compressed) {
        return head_dim;
    }
    return by_channel ? head_dim + head_dim * kByTokenMetaWidth / kByChannelGroupSize : head_dim + kByTokenMetaWidth;
}

}  // namespace ov::op::extension
