// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// Reader of IRs exported with the legacy ("extension") opset version, see legacy_upgrade.hpp.

#include <cmath>
#include <memory>

#include "openvino/core/except.hpp"
#include "openvino/extension/dev/ops/ve1/block_sparse_attention.hpp"
#include "openvino/extension/dev/ops/ve1/block_sparse_attention_cache_write.hpp"
#include "openvino/extension/dev/ops/ve1/dual_source_block_sparse_attention.hpp"
#include "openvino/op/constant.hpp"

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

// The legacy op defaulted a missing `scale` input to 1/sqrt(E); the fixed-arity ve1 ops take it as a mandatory input,
// so it is synthesized as a scalar constant of the query's element type.
ov::Output<ov::Node> default_scale(const ov::Output<ov::Node>& query) {
    const auto& shape = query.get_partial_shape();
    OPENVINO_ASSERT(shape.rank().is_static() && shape.rank().get_length() == 4 && shape[3].is_static() &&
                        query.get_element_type().is_real(),
                    "legacy BlockSparseAttention: cannot synthesize the default scale 1/sqrt(E) without a "
                    "floating-point query of static shape [B, Lq, Hq, E], got ",
                    query.get_element_type(),
                    " ",
                    shape,
                    ".");
    const float scale = 1.0f / std::sqrt(static_cast<float>(shape[3].get_length()));
    return ov::op::v0::Constant::create(query.get_element_type(), ov::Shape{}, std::vector<float>{scale});
}

}  // namespace

ov::OutputVector BlockSparseAttention::create_from_legacy(const ov::OutputVector& inputs,
                                                          ov::AttributeVisitor& visitor) {
    // The legacy forms and their canonical ve1 counterparts. The input count selects the form -- for 7 inputs the
    // element type of input 6 decides between `scale` (float) and `write_indices` (i32/i64) -- and a missing `scale` is
    // synthesized as `1/sqrt(E)`:
    //
    //   single source, no scale : 4 [query, key, value, block_mask]                         -> BlockSparseAttention
    //   single source, scale    : 5 [query, key, value, block_mask, scale]                  -> BlockSparseAttention
    //   dual source, no scale   : 6 [query, key_cache, value_cache, key_cur, value_cur, block_mask]
    //                                                                       -> DualSourceBlockSparseAttention
    //   dual source, scale      : 7 [..., block_mask, scale]            -> DualSourceBlockSparseAttention
    //   write-back, no scale    : 7 [..., block_mask, write_indices]    -> BlockSparseAttentionWithCacheWrite
    //   write-back, scale       : 8 [..., block_mask, scale, write_indices]
    //                                                                       -> BlockSparseAttentionWithCacheWrite
    //
    // The legacy `write_to_cache` attribute must agree with the form the inputs describe.
    const auto a = read_bsa_attributes(visitor);
    const size_t n = inputs.size();
    OPENVINO_ASSERT(n >= 4 && n <= 8, "legacy BlockSparseAttention: unexpected ", n, " inputs.");

    bool write = n == 8;
    bool has_scale = n == 5 || n == 7 || n == 8;
    if (n == 7) {
        const auto& t = inputs[6].get_element_type();
        if (t == element::i32 || t == element::i64) {
            write = true;  // [..., block_mask, write_indices]
            has_scale = false;
        } else {
            OPENVINO_ASSERT(t.is_real(),
                            "legacy BlockSparseAttention: input 6 of a 7-input node must be a floating-point scale "
                            "or an i32/i64 write_indices, got element type ",
                            t,
                            ".");
        }
    }
    OPENVINO_ASSERT(write == a.write_to_cache,
                    "legacy BlockSparseAttention: ",
                    n,
                    " inputs describe a ",
                    write ? "write-back" : "read-only",
                    " node but write_to_cache=",
                    a.write_to_cache ? "true" : "false",
                    ".");

    std::shared_ptr<ov::Node> node;
    if (n <= 5) {
        node = std::make_shared<BlockSparseAttention>(inputs[0],
                                                      inputs[1],
                                                      inputs[2],
                                                      inputs[3],
                                                      has_scale ? inputs[4] : default_scale(inputs[0]),
                                                      a.block_size_q,
                                                      a.block_size_kv,
                                                      a.causal);
    } else if (!write) {
        node = std::make_shared<DualSourceBlockSparseAttention>(inputs[0],
                                                                inputs[1],
                                                                inputs[2],
                                                                inputs[3],
                                                                inputs[4],
                                                                inputs[5],
                                                                has_scale ? inputs[6] : default_scale(inputs[0]),
                                                                a.block_size_q,
                                                                a.block_size_kv,
                                                                a.causal);
    } else {
        node = std::make_shared<BlockSparseAttentionWithCacheWrite>(inputs[0],
                                                                    inputs[1],
                                                                    inputs[2],
                                                                    inputs[3],
                                                                    inputs[4],
                                                                    inputs[5],
                                                                    has_scale ? inputs[6] : default_scale(inputs[0]),
                                                                    inputs[n - 1],
                                                                    a.block_size_q,
                                                                    a.block_size_kv,
                                                                    a.causal,
                                                                    a.key_cache_by_channel);
    }
    return node->outputs();
}

}  // namespace ov::op::extension::ve1
