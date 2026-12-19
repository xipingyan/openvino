// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// Reader of IRs exported with the legacy ("extension") opset version, see legacy_upgrade.hpp.

#include <memory>

#include "openvino/core/except.hpp"
#include "openvino/extension/dev/ops/ve1/block_sparse_attention.hpp"
#include "openvino/extension/dev/ops/ve1/block_sparse_attention_cache_write.hpp"
#include "openvino/extension/dev/ops/ve1/draft_block_mask.hpp"

namespace ov::op::extension::ve1 {

namespace {

// Attributes shared by every legacy BlockSparseAttention form.
struct LegacyBsaAttributes {
    bool causal = false;
    bool write_to_cache = false;
    bool key_cache_by_channel = false;
    int64_t block_size_q = 0;
    int64_t block_size_kv = 0;
};

LegacyBsaAttributes read_bsa_attributes(ov::AttributeVisitor& visitor) {
    LegacyBsaAttributes a;
    visitor.on_attribute("causal", a.causal);
    visitor.on_attribute("write_to_cache", a.write_to_cache);
    visitor.on_attribute("key_cache_by_channel", a.key_cache_by_channel);
    visitor.on_attribute("block_size_q", a.block_size_q);
    visitor.on_attribute("block_size_kv", a.block_size_kv);
    return a;
}

}  // namespace

ov::OutputVector BlockSparseAttention::create_from_legacy(const ov::OutputVector& inputs,
                                                          ov::AttributeVisitor& visitor) {
    // The legacy forms and their canonical ve1 counterparts. The input count selects the form; the
    // `write_to_cache` attribute -- which the fixed-arity ve1 contract no longer has -- selects between
    // the two 7-input readings exactly as the legacy op did (see the legacy validate_and_infer_types()).
    //
    //   single source, no scale : 4 [query, key, value, block_mask]
    //   single source, scale    : 5 [query, key, value, block_mask, scale]
    //   dual source, no scale   : 6 [query, key_cache, value_cache, key_cur, value_cur, block_mask]
    //   dual source, scale      : 7 [..., block_mask, scale]
    //   write-back, no scale    : 7 [..., block_mask, write_indices]
    //   write-back, scale       : 8 [..., block_mask, scale, write_indices]
    const auto a = read_bsa_attributes(visitor);
    const size_t n = inputs.size();
    const bool multisource = n >= 6;
    const bool write = a.write_to_cache;

    OPENVINO_ASSERT(!write || (multisource && (n == 7 || n == 8)),
                    "legacy BlockSparseAttention: unsupported combination of ",
                    n,
                    " inputs and write_to_cache=",
                    write ? "true" : "false",
                    ".");

    if (write) {
        std::shared_ptr<ov::Node> node;
        if (n == 8) {
            node = std::make_shared<BlockSparseAttentionWithCacheWrite>(inputs[0],
                                                                       inputs[1],
                                                                       inputs[2],
                                                                       inputs[3],
                                                                       inputs[4],
                                                                       inputs[5],
                                                                       inputs[6],
                                                                       inputs[7],
                                                                       a.block_size_q,
                                                                       a.block_size_kv,
                                                                       a.causal,
                                                                       a.key_cache_by_channel);
        } else {
            node = std::make_shared<BlockSparseAttentionWithCacheWrite>(inputs[0],
                                                                       inputs[1],
                                                                       inputs[2],
                                                                       inputs[3],
                                                                       inputs[4],
                                                                       inputs[5],
                                                                       inputs[6],
                                                                       a.block_size_q,
                                                                       a.block_size_kv,
                                                                       a.causal,
                                                                       a.key_cache_by_channel);
        }
        return node->outputs();
    }

    OPENVINO_ASSERT(n >= 4 && n <= 7, "legacy BlockSparseAttention: unexpected ", n, " inputs.");
    std::shared_ptr<ov::Node> node;
    switch (n) {
    case 7:
        node = std::make_shared<BlockSparseAttention>(inputs[0],
                                                     inputs[1],
                                                     inputs[2],
                                                     inputs[3],
                                                     inputs[4],
                                                     inputs[5],
                                                     inputs[6],
                                                     a.block_size_q,
                                                     a.block_size_kv,
                                                     a.causal,
                                                     a.key_cache_by_channel);
        break;
    case 6:
        node = std::make_shared<BlockSparseAttention>(inputs[0],
                                                     inputs[1],
                                                     inputs[2],
                                                     inputs[3],
                                                     inputs[4],
                                                     inputs[5],
                                                     a.block_size_q,
                                                     a.block_size_kv,
                                                     a.causal,
                                                     a.key_cache_by_channel);
        break;
    case 5:
        node = std::make_shared<BlockSparseAttention>(inputs[0],
                                                     inputs[1],
                                                     inputs[2],
                                                     inputs[3],
                                                     inputs[4],
                                                     a.block_size_q,
                                                     a.block_size_kv,
                                                     a.causal);
        break;
    default:
        node = std::make_shared<BlockSparseAttention>(inputs[0],
                                                     inputs[1],
                                                     inputs[2],
                                                     inputs[3],
                                                     a.block_size_q,
                                                     a.block_size_kv,
                                                     a.causal);
        break;
    }
    return node->outputs();
}

}  // namespace ov::op::extension::ve1
