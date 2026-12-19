// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// L1: ve1::BlockSparseAttention / ve1::DraftBlockMask shape inference, attribute IR round trip and the read-only
// "extension" alias used by IRs exported with the FlashVSR fork. No device required.

#include <gtest/gtest.h>

#include <cstring>
#include <regex>

#include "openvino/core/except.hpp"
#include "openvino/core/op_extension.hpp"
#include "openvino/extension/dev/ops/ve1/block_sparse_attention.hpp"
#include "openvino/extension/dev/ops/ve1/block_sparse_attention_cache_write.hpp"
#include "openvino/extension/dev/ops/ve1/draft_block_mask.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/runtime/core.hpp"
#include "ov_ops/rms.hpp"
#include "ov_ops/rotary_positional_embeddings.hpp"
#include "test_utils.hpp"

using namespace ov_ext_test;
using ov::Dimension;
using ov::PartialShape;
using ov::op::extension::ve1::BlockSparseAttention;
using ov::op::extension::ve1::BlockSparseAttentionWithCacheWrite;
using ov::op::extension::ve1::DraftBlockMask;
namespace element = ov::element;

namespace {

std::shared_ptr<ov::op::v0::Parameter> P(element::Type et, PartialShape shape) {
    return std::make_shared<ov::op::v0::Parameter>(et, std::move(shape));
}

template <class F>
void expect_validation_error(F&& f, const std::string& substr) {
    try {
        f();
        FAIL() << "expected NodeValidationFailure containing: " << substr;
    } catch (const ov::NodeValidationFailure& e) {
        EXPECT_NE(std::string(e.what()).find(substr), std::string::npos) << e.what();
    }
}

}  // namespace

// ---------------------------------------------------------------------------------------------------------------
// BlockSparseAttention
// ---------------------------------------------------------------------------------------------------------------

TEST(BlockSparseAttentionOp, StaticShapes4Input) {
    auto op = std::make_shared<BlockSparseAttention>(P(element::f16, {1, 256, 8, 64}),
                                                     P(element::f16, {1, 256, 2, 64}),
                                                     P(element::f16, {1, 256, 2, 64}),
                                                     P(element::boolean, {1, 1, 2, 2}),
                                                     128,
                                                     128);
    EXPECT_EQ(op->get_type_info().version_id, std::string("ve1"));
    EXPECT_EQ(op->get_output_element_type(0), element::f16);
    EXPECT_EQ(op->get_output_partial_shape(0), (PartialShape{1, 256, 8, 64}));
    EXPECT_FALSE(op->get_causal());
}

TEST(BlockSparseAttentionOp, U8MaskEvAndBroadcastMaskBatch) {
    auto op = std::make_shared<BlockSparseAttention>(P(element::f16, {4, 128, 2, 64}),
                                                     P(element::f16, {4, 128, 2, 64}),
                                                     P(element::f16, {4, 128, 2, 96}),
                                                     P(element::u8, {1, 1, 1, 1}),
                                                     128,
                                                     128);
    EXPECT_EQ(op->get_output_partial_shape(0), (PartialShape{4, 128, 2, 96}));
}

TEST(BlockSparseAttentionOp, TailBlockAccepted) {
    auto op = std::make_shared<BlockSparseAttention>(P(element::f16, {1, 200, 2, 64}),
                                                     P(element::f16, {1, 200, 2, 64}),
                                                     P(element::f16, {1, 200, 2, 64}),
                                                     P(element::boolean, {1, 1, 2, 2}),
                                                     128,
                                                     128);
    EXPECT_EQ(op->get_output_partial_shape(0), (PartialShape{1, 200, 2, 64}));
}

TEST(BlockSparseAttentionOp, ValidationErrors) {
    const auto mask = P(element::boolean, {1, 1, 1, 1});
    expect_validation_error(
        [&] {
            BlockSparseAttention(P(element::f16, {1, 128, 5, 64}),
                                 P(element::f16, {1, 128, 2, 64}),
                                 P(element::f16, {1, 128, 2, 64}),
                                 mask,
                                 128,
                                 128);
        },
        "must be evenly divisible by Hkv");
    expect_validation_error(
        [&] {
            BlockSparseAttention(P(element::f16, {4, 128, 2, 64}),
                                 P(element::f16, {1, 128, 2, 64}),
                                 P(element::f16, {4, 128, 2, 64}),
                                 P(element::boolean, {4, 1, 1, 1}),
                                 128,
                                 128);
        },
        "Batch dim of key");
    expect_validation_error(
        [&] {
            BlockSparseAttention(P(element::f16, {4, 128, 2, 64}),
                                 P(element::f16, {4, 128, 2, 64}),
                                 P(element::f16, {4, 128, 2, 64}),
                                 P(element::boolean, {2, 1, 1, 1}),
                                 128,
                                 128);
        },
        "block_mask batch dim");
    expect_validation_error(
        [&] {
            BlockSparseAttention(P(element::f16, {1, 200, 2, 64}),
                                 P(element::f16, {1, 200, 2, 64}),
                                 P(element::f16, {1, 200, 2, 64}),
                                 P(element::boolean, {1, 1, 1, 2}),
                                 128,
                                 128);
        },
        "query-block dim");
    expect_validation_error(
        [&] {
            BlockSparseAttention(P(element::i32, {1, 128, 2, 64}),
                                 P(element::i32, {1, 128, 2, 64}),
                                 P(element::i32, {1, 128, 2, 64}),
                                 mask,
                                 128,
                                 128);
        },
        "floating-point");
    expect_validation_error(
        [&] {
            BlockSparseAttention(P(element::f16, {1, 128, 2, 64}),
                                 P(element::f16, {1, 128, 2, 64}),
                                 P(element::f16, {1, 128, 2, 64}),
                                 mask,
                                 0,
                                 128);
        },
        "block_size_q must be positive");
}

TEST(BlockSparseAttentionOp, DynamicWithScaleAndClone) {
    auto op = std::make_shared<BlockSparseAttention>(P(element::f16, PartialShape::dynamic(4)),
                                                     P(element::f16, PartialShape::dynamic(4)),
                                                     P(element::f16, PartialShape::dynamic(4)),
                                                     P(element::boolean, PartialShape::dynamic(4)),
                                                     P(element::f16, {}),
                                                     128,
                                                     128);
    EXPECT_EQ(op->get_output_partial_shape(0), PartialShape::dynamic(4));
    auto cloned = op->clone_with_new_inputs(op->input_values());
    EXPECT_EQ(cloned->get_input_size(), 5u);
}

// FlashVSR form: int8 by-channel K cache, by-token V cache, fused write-back (7 inputs, no scale).
// R31-6: the write-back is its own op class with a fixed arity, so 7 inputs is not ambiguous any more.
TEST(BlockSparseAttentionWithCacheWriteOp, MultiSourceInt8WriteBack) {
    const int64_t E = 128;
    const auto k_last = BlockSparseAttention::get_packed_cache_last_dim(E, true, true);
    const auto v_last = BlockSparseAttention::get_packed_cache_last_dim(E, true, false);
    EXPECT_EQ(k_last, 160);
    EXPECT_EQ(v_last, 132);
    auto op = std::make_shared<BlockSparseAttentionWithCacheWrite>(P(element::f16, {1, -1, 12, E}),
                                                                   P(element::u8, {1, -1, 12, k_last}),
                                                                   P(element::u8, {1, -1, 12, v_last}),
                                                                   P(element::f16, {1, -1, 12, E}),
                                                                   P(element::f16, {1, -1, 12, E}),
                                                                   P(element::boolean, {1, 12, -1, -1}),
                                                                   P(element::i64, {-1}),
                                                                   128,
                                                                   128,
                                                                   false,
                                                                   true);
    EXPECT_EQ(op->get_input_size(), 7u);
    EXPECT_FALSE(op->has_scale());
    EXPECT_EQ(op->get_output_partial_shape(0), (PartialShape{1, -1, 12, E}));
    auto cloned = ov::as_type_ptr<BlockSparseAttentionWithCacheWrite>(op->clone_with_new_inputs(op->input_values()));
    ASSERT_NE(cloned, nullptr);
    EXPECT_TRUE(cloned->get_key_cache_by_channel());
}

// evaluate() never writes the cache: the write-back form must not claim a reference implementation, even with
// a floating point cache, otherwise a reference execution would silently leave the cache stale.
TEST(BlockSparseAttentionWithCacheWriteOp, WriteBackHasNoEvaluate) {
    const int64_t E = 64;
    auto make = [&](bool write) -> std::shared_ptr<ov::Node> {
        auto q = P(element::f16, {1, 128, 2, E});
        auto kc = P(element::f16, {1, 128, 2, E});
        auto vc = P(element::f16, {1, 128, 2, E});
        auto kn = P(element::f16, {1, 128, 2, E});
        auto vn = P(element::f16, {1, 128, 2, E});
        auto mask = P(element::boolean, {1, 2, 1, 2});
        if (write) {
            return std::make_shared<BlockSparseAttentionWithCacheWrite>(q,
                                                                       kc,
                                                                       vc,
                                                                       kn,
                                                                       vn,
                                                                       mask,
                                                                       P(element::i32, {1}),
                                                                       128,
                                                                       128);
        }
        return std::make_shared<BlockSparseAttention>(q, kc, vc, kn, vn, mask, 128, 128);
    };
    EXPECT_TRUE(make(false)->has_evaluate());
    EXPECT_FALSE(make(true)->has_evaluate());
}

// Form table (R31-6): each op class has a fixed arity, so the input count alone identifies the form and there is no
// `write_to_cache` attribute to keep in step with it (docs/ops/block_sparse_attention.md).
TEST(BlockSparseAttentionOp, FormTableLegalForms) {
    const int64_t E = 64;
    auto q = P(element::f16, {1, 128, 2, E});
    auto kc = P(element::f16, {1, 128, 2, E});
    auto vc = P(element::f16, {1, 128, 2, E});
    auto scale = P(element::f16, {});
    // One 128-token key block: Lk = 128 (single source) and Lk_cache + Lk_cur = 256 (dual source) both give the
    // key-block column count the mask has to carry.
    auto single_mask = P(element::boolean, {1, 2, 1, 1});
    auto dual_mask = P(element::boolean, {1, 2, 1, 2});
    // Read only: 4/5 (single source) and 6/7 (dual source) inputs.
    EXPECT_NO_THROW(BlockSparseAttention(q, kc, vc, single_mask, 128, 128));
    EXPECT_NO_THROW(BlockSparseAttention(q, kc, vc, single_mask, scale, 128, 128));
    EXPECT_NO_THROW(BlockSparseAttention(q, kc, vc, kc, vc, dual_mask, 128, 128));
    EXPECT_NO_THROW(BlockSparseAttention(q, kc, vc, kc, vc, dual_mask, scale, 128, 128));
}

TEST(BlockSparseAttentionWithCacheWriteOp, FormTableLegalForms) {
    const int64_t E = 64;
    auto q = P(element::f16, {1, 128, 2, E});
    auto kc = P(element::f16, {1, 128, 2, E});
    auto vc = P(element::f16, {1, 128, 2, E});
    auto mask = P(element::boolean, {1, 2, 1, 2});  // ceil(128/128) + ceil(128/128) key blocks
    auto scale = P(element::f16, {});
    auto write_indices = P(element::i64, {1});
    // Write back: 7 inputs (no scale) and 8 inputs (scale before write_indices).
    EXPECT_NO_THROW(BlockSparseAttentionWithCacheWrite(q, kc, vc, kc, vc, mask, write_indices, 128, 128));
    EXPECT_NO_THROW(BlockSparseAttentionWithCacheWrite(q, kc, vc, kc, vc, mask, scale, write_indices, 128, 128));
}

// int8 key_cache/value_cache stays in the shared shape-inference layout for the read-only op too (the reference
// evaluation has no CPU kernel for it, but the node is well formed).
TEST(BlockSparseAttentionOp, Int8CacheReadOnlyFormIsWellFormed) {
    const int64_t E = 64;
    const auto k_last = BlockSparseAttention::get_packed_cache_last_dim(E, true, false);
    auto op = std::make_shared<BlockSparseAttention>(P(element::f16, {1, 128, 2, E}),
                                                     P(element::u8, {1, 128, 2, k_last}),
                                                     P(element::u8, {1, 128, 2, k_last}),
                                                     P(element::f16, {1, 128, 2, E}),
                                                     P(element::f16, {1, 128, 2, E}),
                                                     P(element::boolean, {1, 2, 1, 2}),
                                                     128,
                                                     128);
    EXPECT_EQ(op->get_output_partial_shape(0), (PartialShape{1, 128, 2, E}));
    // No host reference for the compressed cache layout: a reference execution would silently be wrong.
    EXPECT_FALSE(op->has_evaluate());
}

// A key_cache that is u8 while value_cache is not is rejected (the two are compressed together).
TEST(BlockSparseAttentionWithCacheWriteOp, MixedCacheDtypeIsRejected) {
    const int64_t E = 64;
    const auto k_last = BlockSparseAttention::get_packed_cache_last_dim(E, true, false);
    expect_validation_error(
        [&] {
            BlockSparseAttentionWithCacheWrite(P(element::f16, {1, 128, 2, E}),
                                               P(element::u8, {1, 128, 2, k_last}),
                                               P(element::f16, {1, 128, 2, E}),
                                               P(element::f16, {1, 128, 2, E}),
                                               P(element::f16, {1, 128, 2, E}),
                                               P(element::boolean, {1, 2, 1, 2}),
                                               P(element::i64, {1}),
                                               128,
                                               128);
        },
        "value_cache to be u8 whenever key_cache");
}

// write_indices must be an integer tensor: it names the cache slots.
TEST(BlockSparseAttentionWithCacheWriteOp, WriteIndicesMustBeInteger) {
    const int64_t E = 64;
    expect_validation_error(
        [&] {
            BlockSparseAttentionWithCacheWrite(P(element::f16, {1, 128, 2, E}),
                                               P(element::f16, {1, 128, 2, E}),
                                               P(element::f16, {1, 128, 2, E}),
                                               P(element::f16, {1, 128, 2, E}),
                                               P(element::f16, {1, 128, 2, E}),
                                               P(element::boolean, {1, 2, 1, 2}),
                                               P(element::f16, {1}),
                                               128,
                                               128);
        },
        "i32 or i64 write_indices");
}

// ---------------------------------------------------------------------------------------------------------------
// DraftBlockMask
// ---------------------------------------------------------------------------------------------------------------

TEST(DraftBlockMaskOp, StaticShapes3Input) {
    auto op = std::make_shared<DraftBlockMask>(P(element::f16, {4, 128, 4}),
                                               P(element::f16, {4, 128, 4}),
                                               P(element::u8, {2, 2}),
                                               2,
                                               2,
                                               3);
    EXPECT_EQ(op->get_type_info().version_id, std::string("ve1"));
    EXPECT_EQ(op->get_output_element_type(0), element::boolean);
    EXPECT_EQ(op->get_output_partial_shape(0), (PartialShape{1, 2, 4, 4}));
}

TEST(DraftBlockMaskOp, StreamingCacheShapes) {
    auto op = std::make_shared<DraftBlockMask>(P(element::f16, {8, 128, 4}),
                                               P(element::f16, {16, 128, 4}),
                                               P(element::boolean, {4, 4}),
                                               2,
                                               2,
                                               3);
    EXPECT_EQ(op->get_output_partial_shape(0), (PartialShape{1, 2, 8, 16}));
}

// Scheme B: the runtime forms keep a `seqlen` placeholder input in front of `topk`, so the port count and order are
// identical to the legacy "extension" IR (docs/ops/draft_block_mask.md). The value is validated, the semantics derive
// it from Nq / HW.
TEST(DraftBlockMaskOp, RuntimeSeqlenAndTopk) {
    auto op = std::make_shared<DraftBlockMask>(P(element::f16, PartialShape::dynamic(3)),
                                               P(element::f16, PartialShape::dynamic(3)),
                                               P(element::boolean, PartialShape::dynamic(2)),
                                               P(element::i64, PartialShape::dynamic()),
                                               P(element::i64, PartialShape::dynamic()),
                                               2);
    EXPECT_EQ(op->get_input_size(), 5u);
    EXPECT_EQ(op->get_output_partial_shape(0), (PartialShape{1, 2, Dimension::dynamic(), Dimension::dynamic()}));
    EXPECT_EQ(op->get_seqlen(), -1);
    EXPECT_EQ(op->get_topk(), -1);
    EXPECT_EQ(op->clone_with_new_inputs(op->input_values())->get_input_size(), 5u);
}

TEST(DraftBlockMaskOp, ValidationErrors) {
    // Dual-source runtime form: [q, k_ring, k_cur, local_mask, seqlen, topk].
    expect_validation_error(
        [] {
            DraftBlockMask(P(element::f16, {Dimension::dynamic(), 128, 5}),
                           P(element::f16, {Dimension::dynamic(), 128, 5}),
                           P(element::f16, {Dimension::dynamic(), 128, 5}),
                           P(element::boolean, PartialShape::dynamic(2)),
                           P(element::i64, {1}),
                           P(element::i64, {1}),
                           2);
        },
        "must be divisible by num_heads");
    // The runtime `topk` and `seqlen` placeholders must be integer scalars (checked below with the rank cases).
    // The runtime `seqlen` placeholder is validated like `topk`.
    expect_validation_error(
        [] {
            DraftBlockMask(P(element::f16, PartialShape::dynamic(3)),
                           P(element::f16, PartialShape::dynamic(3)),
                           P(element::boolean, PartialShape::dynamic(2)),
                           P(element::f32, {1}),
                           P(element::i64, {1}),
                           2);
        },
        "expects an i32 or i64 seqlen element type");
    expect_validation_error(
        [] {
            DraftBlockMask(P(element::f16, PartialShape::dynamic(3)),
                           P(element::f16, PartialShape::dynamic(3)),
                           P(element::boolean, PartialShape::dynamic(2)),
                           P(element::i64, {1}),
                           P(element::f32, {1}),
                           2);
        },
        "expects an i32 or i64 topk element type");
    expect_validation_error(
        [] {
            DraftBlockMask(P(element::f16, PartialShape::dynamic(3)),
                           P(element::f16, PartialShape::dynamic(3)),
                           P(element::boolean, PartialShape::dynamic(2)),
                           P(element::i64, {1, 1}),
                           P(element::i64, {1}),
                           2);
        },
        "Rank of `seqlen` input");
    expect_validation_error(
        [] {
            DraftBlockMask(P(element::f16, PartialShape::dynamic(3)),
                           P(element::f16, PartialShape::dynamic(3)),
                           P(element::boolean, PartialShape::dynamic(2)),
                           P(element::i64, {1}),
                           P(element::i64, {1, 1}),
                           2);
        },
        "Rank of `topk` input");
    expect_validation_error(
        [] {
            DraftBlockMask(P(element::f16, {4, 128, 4}),
                           P(element::f16, {5, 128, 4}),
                           P(element::boolean, {2, 2}),
                           2,
                           2,
                           3);
        },
        "k_windows block count");
    expect_validation_error(
        [] {
            DraftBlockMask(P(element::f16, {4, 128, 4}),
                           P(element::f16, {4, 128, 4}),
                           P(element::boolean, {2, 3}),
                           2,
                           2,
                           3);
        },
        "local_mask must be square");
}

// FlashVSR form: raw int8 by-channel ring cache + valid_slots (7 inputs).
TEST(DraftBlockMaskOp, MultiSourceInt8ValidSlots) {
    auto op = std::make_shared<DraftBlockMask>(P(element::f16, {-1, 128, 1536}),
                                               P(element::u8, {1, 3 * 128 * 4, 12, 160}),
                                               P(element::f16, {-1, 128, 1536}),
                                               P(element::u8, {-1, -1}),
                                               P(element::i64, {1}),
                                               P(element::i64, {1}),
                                               P(element::i64, {1}),
                                               12,
                                               3,
                                               1,
                                               true);
    EXPECT_EQ(op->get_input_size(), 7u);
    EXPECT_TRUE(op->has_valid_slots());
    EXPECT_EQ(op->get_output_partial_shape(0), (PartialShape{1, 12, -1, -1}));
    auto cloned = ov::as_type_ptr<DraftBlockMask>(op->clone_with_new_inputs(op->input_values()));
    ASSERT_NE(cloned, nullptr);
    EXPECT_EQ(cloned->get_input_size(), 7u);
    EXPECT_EQ(cloned->get_num_slots(), 3);
    EXPECT_TRUE(cloned->get_key_cache_by_channel());
    EXPECT_TRUE(cloned->has_valid_slots());
    EXPECT_TRUE(cloned->is_multisource());
}

// Form table: every input count is one form and the attributes must agree with it (docs/ops/draft_block_mask.md).
TEST(DraftBlockMaskOp, FormTableConstructorsAreConsistent) {
    auto q = P(element::f16, PartialShape::dynamic(3));
    auto k = P(element::f16, PartialShape::dynamic(3));
    auto k_cur = P(element::f16, PartialShape::dynamic(3));
    auto mask = P(element::boolean, PartialShape::dynamic(2));
    auto seqlen = P(element::i64, {1});
    auto topk = P(element::i64, {1});
    auto valid = P(element::i64, {1});
    // 3/4 inputs: static seqlen/topk.
    EXPECT_NO_THROW(DraftBlockMask(q, k, mask, 2, 2, 3));
    EXPECT_NO_THROW(DraftBlockMask(q, k, k_cur, mask, 2, 2, 3, 1, false));
    // 5/6 inputs: runtime seqlen + topk (attributes are -1 by construction).
    EXPECT_NO_THROW(DraftBlockMask(q, k, mask, seqlen, topk, 2));
    EXPECT_NO_THROW(DraftBlockMask(q, k, k_cur, mask, seqlen, topk, 2, 1, false));
    // 7 inputs: runtime seqlen + topk plus valid_slots, num_slots must be positive.
    EXPECT_NO_THROW(DraftBlockMask(q, k, k_cur, mask, seqlen, topk, valid, 2, 3, 1, false));
    expect_validation_error(
        [&] {
            DraftBlockMask(q, k, k_cur, mask, seqlen, topk, valid, 2, 0, 1, false);
        },
        "num_slots must be positive");
}

// ---------------------------------------------------------------------------------------------------------------
// IR round trip through ov::Core with the runtime extension
// ---------------------------------------------------------------------------------------------------------------

namespace {

std::shared_ptr<ov::Model> make_flashvsr_like_model() {
    auto q_win = P(element::f16, {-1, 128, 256});
    auto k_cache = P(element::u8, {1, -1, 2, 160});
    auto v_cache = P(element::u8, {1, -1, 2, 132});
    auto k_cur_win = P(element::f16, {-1, 128, 256});
    auto local_mask = P(element::u8, {-1, -1});
    auto seqlen = P(element::i64, {1});
    auto topk = P(element::i64, {1});
    auto valid = P(element::i64, {1});
    auto dbm =
        std::make_shared<DraftBlockMask>(q_win, k_cache, k_cur_win, local_mask, seqlen, topk, valid, 2, 3, 1, true);
    auto q = P(element::f16, {1, -1, 2, 128});
    auto k_cur = P(element::f16, {1, -1, 2, 128});
    auto v_cur = P(element::f16, {1, -1, 2, 128});
    auto wi = P(element::i64, {-1});
    auto bsa = std::make_shared<BlockSparseAttentionWithCacheWrite>(q,
                                                                   k_cache,
                                                                   v_cache,
                                                                   k_cur,
                                                                   v_cur,
                                                                   dbm,
                                                                   wi,
                                                                   128,
                                                                   128,
                                                                   false,
                                                                   true);
    return std::make_shared<ov::Model>(ov::OutputVector{bsa},
                                       ov::ParameterVector{q_win,
                                                           k_cache,
                                                           v_cache,
                                                           k_cur_win,
                                                           local_mask,
                                                           seqlen,
                                                           topk,
                                                           valid,
                                                           q,
                                                           k_cur,
                                                           v_cur,
                                                           wi});
}

template <class T>
std::shared_ptr<T> find_op(const std::shared_ptr<ov::Model>& model) {
    for (const auto& op : model->get_ordered_ops()) {
        if (auto t = ov::as_type_ptr<T>(op)) {
            return t;
        }
    }
    return nullptr;
}

}  // namespace

TEST(FlashVsrOpsIr, RoundTripKeepsAttributes) {
    ov::Core core;
    core.add_extension(extension_library());
    const auto ir = serialize(make_flashvsr_like_model());
    EXPECT_NE(ir.xml.find("type=\"BlockSparseAttentionWithCacheWrite\" version=\"ve1\""), std::string::npos);
    EXPECT_NE(ir.xml.find("type=\"DraftBlockMask\" version=\"ve1\""), std::string::npos);

    auto model = core.read_model(ir.xml, ir.weights());
    auto bsa = find_op<BlockSparseAttentionWithCacheWrite>(model);
    auto dbm = find_op<DraftBlockMask>(model);
    ASSERT_NE(bsa, nullptr);
    ASSERT_NE(dbm, nullptr);
    EXPECT_TRUE(bsa->get_key_cache_by_channel());
    EXPECT_EQ(bsa->get_block_size_q(), 128);
    EXPECT_EQ(bsa->get_input_size(), 7u);
    EXPECT_EQ(bsa->write_indices_idx(), 6u);
    EXPECT_EQ(dbm->get_num_slots(), 3);
    EXPECT_EQ(dbm->get_num_heads(), 2);
    EXPECT_TRUE(dbm->get_key_cache_by_channel());
    EXPECT_TRUE(dbm->has_valid_slots());
    EXPECT_EQ(dbm->get_input_size(), 7u);
}

// ---------------------------------------------------------------------------------------------------------------
// Legacy IRs (version "extension") read through LegacyUpgradeOpExtension: one ve1 node per legacy node, same output
// count and order, and saved back as ve1. Covered for BOTH arities of each op (R31-4, R31-6).
// ---------------------------------------------------------------------------------------------------------------

namespace {

void expect_legacy_upgrade(ov::Core& core,
                           const std::string& xml,
                           const ov::Tensor& weights,
                           const std::string& ve1_type,
                           size_t expected_inputs) {
    // The reader sees ("<op>", "extension"); the node it builds is the canonical ve1 op.
    auto model = core.read_model(xml, weights);
    const auto nodes = model->get_ordered_ops();
    std::shared_ptr<ov::Node> found;
    for (const auto& node : nodes) {
        if (node->get_type_info().name == ve1_type) {
            found = node;
        }
        // No node keeps the legacy version.
        EXPECT_NE(std::string(node->get_type_info().version_id == nullptr ? "" : node->get_type_info().version_id),
                  "extension")
            << node->get_friendly_name();
    }
    ASSERT_NE(found, nullptr) << "no " << ve1_type << " node";
    EXPECT_STREQ(found->get_type_info().version_id, "ve1");
    EXPECT_EQ(found->get_input_size(), expected_inputs);
    EXPECT_EQ(found->get_output_size(), 1u);

    // Re-serializing writes ve1, never the legacy version.
    const auto resaved = serialize(model);
    EXPECT_NE(resaved.xml.find("type=\"" + ve1_type + "\" version=\"ve1\""), std::string::npos);
    EXPECT_EQ(resaved.xml.find("version=\"extension\""), std::string::npos);
}

// Minimal AttributeVisitor over an in-memory attribute map: what the IR frontend's visitor does for the typed
// attributes, without the XML plumbing. Used to drive LegacyUpgradeOpExtension::create() directly.
class MapAttributeVisitor : public ov::AttributeVisitor {
public:
    explicit MapAttributeVisitor(ov::AnyMap values) : m_values(std::move(values)) {}

    void on_adapter(const std::string& name, ov::ValueAccessor<void>& adapter) override {
        const auto it = m_values.find(name);
        if (it == m_values.end()) {
            return;  // an attribute absent from the legacy IR keeps the canonical default
        }
        set(adapter, it->second);
    }

private:
    template <class T>
    static void assign(ov::ValueAccessor<T>& a, const ov::Any& v) {
        if (v.is<T>()) {
            a.set(v.as<T>());
        }
    }
    static void set(ov::ValueAccessor<void>& a, const ov::Any& v) {
        if (auto* b = dynamic_cast<ov::ValueAccessor<bool>*>(&a)) {
            assign(*b, v);
        } else if (auto* i = dynamic_cast<ov::ValueAccessor<int64_t>*>(&a)) {
            assign(*i, v);
        } else if (auto* i32 = dynamic_cast<ov::ValueAccessor<int32_t>*>(&a)) {
            assign(*i32, v);
        }
    }

    ov::AnyMap m_values;
};

// Rewrites the version of the operations the FlashVSR fork exported under its legacy `"extension"` opset version.
// Only those two types have a legacy reader (`LegacyUpgradeOpExtension`); every other node keeps `ve1`.
SerializedModel to_legacy_version(SerializedModel ir) {
    for (const char* type : {"BlockSparseAttention", "DraftBlockMask"}) {
        ir.xml = std::regex_replace(ir.xml,
                                    std::regex(std::string("type=\"") + type + "\" version=\"ve1\""),
                                    std::string("type=\"") + type + "\" version=\"extension\"");
    }
    EXPECT_NE(ir.xml.find("version=\"extension\""), std::string::npos);
    return ir;
}

// Read-only BlockSparseAttention in both arities: 6 inputs (dual source) and 7 (dual source + scale).
std::shared_ptr<ov::Model> make_bsa_read_model(bool with_scale) {
    auto q = P(element::f16, PartialShape::dynamic(4));
    auto kc = P(element::f16, PartialShape::dynamic(4));
    auto vc = P(element::f16, PartialShape::dynamic(4));
    auto kn = P(element::f16, PartialShape::dynamic(4));
    auto vn = P(element::f16, PartialShape::dynamic(4));
    auto mask = P(element::boolean, PartialShape::dynamic(4));
    ov::ParameterVector params{q, kc, vc, kn, vn, mask};
    std::shared_ptr<BlockSparseAttention> bsa;
    if (with_scale) {
        auto scale = P(element::f16, {});
        params.push_back(scale);
        bsa = std::make_shared<BlockSparseAttention>(q, kc, vc, kn, vn, mask, scale, 128, 128);
    } else {
        bsa = std::make_shared<BlockSparseAttention>(q, kc, vc, kn, vn, mask, 128, 128);
    }
    return std::make_shared<ov::Model>(ov::OutputVector{bsa}, params);
}

// Cache-write BlockSparseAttention in both arities: 7 inputs (no scale) and 8 (scale + write_indices).
std::shared_ptr<ov::Model> make_bsa_cache_write_model(bool with_scale) {
    auto q = P(element::f16, PartialShape::dynamic(4));
    auto kc = P(element::f16, PartialShape::dynamic(4));
    auto vc = P(element::f16, PartialShape::dynamic(4));
    auto kn = P(element::f16, PartialShape::dynamic(4));
    auto vn = P(element::f16, PartialShape::dynamic(4));
    auto mask = P(element::boolean, PartialShape::dynamic(4));
    auto wi = P(element::i64, {-1});
    ov::ParameterVector params{q, kc, vc, kn, vn, mask};
    std::shared_ptr<BlockSparseAttentionWithCacheWrite> bsa;
    if (with_scale) {
        auto scale = P(element::f16, {});
        params.push_back(scale);
        params.push_back(wi);
        bsa = std::make_shared<BlockSparseAttentionWithCacheWrite>(q, kc, vc, kn, vn, mask, scale, wi, 128, 128);
    } else {
        params.push_back(wi);
        bsa = std::make_shared<BlockSparseAttentionWithCacheWrite>(q, kc, vc, kn, vn, mask, wi, 128, 128);
    }
    return std::make_shared<ov::Model>(ov::OutputVector{bsa}, params);
}

// DraftBlockMask in the 6-input (runtime seqlen + topk) or 7-input (+ valid_slots) dual-source form.
std::shared_ptr<ov::Model> make_dbm_model(bool with_valid_slots) {
    auto q = P(element::f16, PartialShape::dynamic(3));
    auto kr = P(element::f16, PartialShape::dynamic(3));
    auto kcur = P(element::f16, PartialShape::dynamic(3));
    auto mask = P(element::boolean, PartialShape::dynamic(2));
    auto seqlen = P(element::i64, {1});
    auto topk = P(element::i64, {1});
    auto valid = P(element::i64, {1});
    std::shared_ptr<DraftBlockMask> dbm;
    ov::ParameterVector params{q, kr, kcur, mask, seqlen, topk};
    if (with_valid_slots) {
        dbm = std::make_shared<DraftBlockMask>(q, kr, kcur, mask, seqlen, topk, valid, 2, 3, 1, false);
        params.push_back(valid);
    } else {
        dbm = std::make_shared<DraftBlockMask>(q, kr, kcur, mask, seqlen, topk, 2, 1, false);
    }
    return std::make_shared<ov::Model>(ov::OutputVector{dbm}, params);
}

}  // namespace

// Legacy read-only BlockSparseAttention: 4 inputs (single source) and 5 (single source + scale).
TEST(FlashVsrOpsIr, LegacyBlockSparseAttentionReadOnly) {
    ov::Core core;
    core.add_extension(extension_library());
    for (const bool with_scale : {false, true}) {
        const auto legacy = to_legacy_version(serialize(make_bsa_read_model(with_scale)));
        ASSERT_NO_FATAL_FAILURE(
            expect_legacy_upgrade(core, legacy.xml, legacy.weights(), "BlockSparseAttention", with_scale ? 7u : 6u));
    }
}

// Legacy cache-write BlockSparseAttention: the fork selected this form with `write_to_cache="true"` on the SAME
// ("BlockSparseAttention", "extension") layer (7/8 inputs). It must come back as the fixed-arity
// BlockSparseAttentionWithCacheWrite, with the mode attribute set explicitly by the upgrade and no attribute to carry
// in the new IR.
TEST(FlashVsrOpsIr, LegacyBlockSparseAttentionWithCacheWrite) {
    ov::Core core;
    core.add_extension(extension_library());
    for (const bool with_scale : {false, true}) {
        auto ir = serialize(make_bsa_cache_write_model(with_scale));
        // The legacy layer: same op name and legacy version, plus the write_to_cache marker of the fork.
        ir.xml = std::regex_replace(ir.xml,
                                    std::regex("type=\"BlockSparseAttentionWithCacheWrite\" version=\"ve1\""),
                                    "type=\"BlockSparseAttention\" version=\"extension\"");
        ASSERT_NE(ir.xml.find("type=\"BlockSparseAttention\" version=\"extension\""), std::string::npos);
        // Inject the legacy mode attribute right after the opening <data of that layer.
        const std::string layer_tag = "<data num_heads=";
        (void)layer_tag;
        const auto node_pos = ir.xml.find("type=\"BlockSparseAttention\" version=\"extension\"");
        const auto data_pos = ir.xml.find("<data ", node_pos);
        ASSERT_NE(data_pos, std::string::npos);
        ir.xml.insert(data_pos + std::strlen("<data "), "write_to_cache=\"true\" ");

        ASSERT_NO_FATAL_FAILURE(
            expect_legacy_upgrade(core, ir.xml, ir.weights(), "BlockSparseAttentionWithCacheWrite", with_scale ? 8u : 7u));
        auto model = core.read_model(ir.xml, ir.weights());
        auto op = find_op<BlockSparseAttentionWithCacheWrite>(model);
        ASSERT_NE(op, nullptr);
        EXPECT_EQ(op->has_scale(), with_scale);
        // `write_to_cache` is the class itself in ve1: the re-serialized IR carries no such attribute.
        const auto resaved = serialize(model);
        EXPECT_EQ(resaved.xml.find("write_to_cache="), std::string::npos);
    }
}

// Legacy DraftBlockMask, all five forms. Scheme B: `ve1::DraftBlockMask` keeps the runtime `seqlen` placeholder input
// at its historical position, so every legacy layer upgrades to a node with the SAME number of input ports -- the
// deserializer walks the XML `<input><port>` list by index and addresses `ovNode->input(index)`, so a shorter node
// would throw "Input index out of range". Each form is read back through ov::Core::read_model from a real
// version="extension" XML and must serialize again as version="ve1".
namespace {

std::shared_ptr<ov::Model> make_dbm_legacy_model(size_t n_inputs) {
    auto q = P(element::f16, PartialShape::dynamic(3));
    auto k = P(element::f16, PartialShape::dynamic(3));
    auto kr = P(element::f16, PartialShape::dynamic(3));
    auto kcur = P(element::f16, PartialShape::dynamic(3));
    auto mask = P(element::boolean, PartialShape::dynamic(2));
    auto seqlen = P(element::i64, {1});
    auto topk = P(element::i64, {1});
    auto valid = P(element::i64, {1});
    std::shared_ptr<DraftBlockMask> dbm;
    ov::ParameterVector params;
    switch (n_inputs) {
    case 3:  // single source, attribute seqlen/topk
        dbm = std::make_shared<DraftBlockMask>(q, k, mask, 2, 2, 3);
        params = {q, k, mask};
        break;
    case 4:  // dual source, attribute seqlen/topk
        dbm = std::make_shared<DraftBlockMask>(q, kr, kcur, mask, 2, 2, 3, 1, false);
        params = {q, kr, kcur, mask};
        break;
    case 5:  // single source, runtime seqlen + topk
        dbm = std::make_shared<DraftBlockMask>(q, k, mask, seqlen, topk, 2);
        params = {q, k, mask, seqlen, topk};
        break;
    case 6:  // dual source, runtime seqlen + topk
        dbm = std::make_shared<DraftBlockMask>(q, kr, kcur, mask, seqlen, topk, 2, 1, false);
        params = {q, kr, kcur, mask, seqlen, topk};
        break;
    default:  // 7: dual source, runtime seqlen + topk + valid_slots
        dbm = std::make_shared<DraftBlockMask>(q, kr, kcur, mask, seqlen, topk, valid, 2, 3, 1, false);
        params = {q, kr, kcur, mask, seqlen, topk, valid};
        break;
    }
    return std::make_shared<ov::Model>(ov::OutputVector{dbm}, params);
}

}  // namespace

// Real read_model(version="extension") upgrade for every legacy DraftBlockMask arity, then ov::serialize writes ve1.
// The XML of each form is obtained by rewriting an already-canonical IR's version attribute and stripping the new
// ve1-only mode attributes (`multisource`, `has_valid_slots`) that the FlashVSR fork never serialized.
TEST(FlashVsrOpsIr, LegacyDraftBlockMaskAllFormsUpgradeLosslessly) {
    ov::Core core;
    core.add_extension(extension_library());
    const auto strip_attr = [](std::string& xml, const std::string& attr) {
        const std::string needle = " " + attr + "=\"";
        const auto pos = xml.find(needle);
        if (pos != std::string::npos) {
            const auto end = xml.find('"', pos + needle.size());
            ASSERT_NE(end, std::string::npos);
            xml.erase(pos, end - pos + 1);
        }
    };
    for (const size_t n : {3u, 4u, 5u, 6u, 7u}) {
        SCOPED_TRACE("legacy DraftBlockMask with " + std::to_string(n) + " inputs");
        auto legacy = to_legacy_version(serialize(make_dbm_legacy_model(n)));
        strip_attr(legacy.xml, "multisource");
        strip_attr(legacy.xml, "has_valid_slots");
        ASSERT_NE(legacy.xml.find("type=\"DraftBlockMask\" version=\"extension\""), std::string::npos);
        ASSERT_EQ(legacy.xml.find("multisource="), std::string::npos);
        ASSERT_EQ(legacy.xml.find("has_valid_slots="), std::string::npos);
        // Port-for-port: the legacy XML declares exactly n input ports, which is what the reader indexes.
        ASSERT_NO_FATAL_FAILURE(expect_legacy_upgrade(core, legacy.xml, legacy.weights(), "DraftBlockMask", n));

        auto model = core.read_model(legacy.xml, legacy.weights());
        auto dbm = find_op<DraftBlockMask>(model);
        ASSERT_NE(dbm, nullptr);
        EXPECT_EQ(dbm->get_input_size(), n);
        // The attributes of the form: the runtime forms carry the -1 sentinels and the placeholder input.
        const bool runtime = n >= 5;
        EXPECT_EQ(dbm->is_multisource(), n != 3 && n != 5);
        EXPECT_EQ(dbm->has_valid_slots(), n == 7);
        EXPECT_EQ(dbm->get_seqlen(), runtime ? -1 : 2);
        EXPECT_EQ(dbm->get_topk(), runtime ? -1 : 3);
        EXPECT_EQ(dbm->get_num_heads(), 2);
        // The runtime `seqlen` placeholder survived the read at its historical position (right before `topk`).
        if (runtime) {
            const size_t seqlen_idx = (n == 5) ? 3u : 4u;
            EXPECT_EQ(dbm->get_input_element_type(seqlen_idx), element::i64) << "seqlen placeholder";
            EXPECT_EQ(dbm->get_input_element_type(seqlen_idx + 1), element::i64) << "topk";
        }
        // Cloning keeps the arity (clone_with_new_inputs' form dispatch also covers the placeholder).
        EXPECT_EQ(dbm->clone_with_new_inputs(dbm->input_values())->get_input_size(), n);
    }
}

// Directly drive create_from_legacy() for the dual-source runtime form without the new ve1 mode attributes:
// the legacy ports map 1:1 onto the canonical node, `seqlen` included, and mode attributes are derived from arity.
TEST(FlashVsrOpsIr, LegacyDraftBlockMaskCreateFromLegacyKeepsEveryPort) {
    auto q = P(element::f16, PartialShape::dynamic(3));
    auto kr = P(element::f16, PartialShape::dynamic(3));
    auto kcur = P(element::f16, PartialShape::dynamic(3));
    auto mask = P(element::boolean, PartialShape::dynamic(2));
    auto seqlen_param = P(element::i64, {1});
    auto topk_param = P(element::i64, {1});

    MapAttributeVisitor visitor{{{"num_heads", int64_t{2}},
                                 {"seqlen", int64_t{-1}},
                                 {"topk", int64_t{-1}},
                                 {"batch_size", int64_t{1}},
                                 {"num_slots", int64_t{0}},
                                 {"key_cache_by_channel", false}}};
    const auto outputs = ov::op::extension::ve1::DraftBlockMask::create_from_legacy(
        ov::OutputVector{q, kr, kcur, mask, seqlen_param, topk_param},
        visitor);
    ASSERT_EQ(outputs.size(), 1u) << "one node per legacy node, same output count";
    auto dbm = ov::as_type_ptr<DraftBlockMask>(outputs.at(0).get_node_shared_ptr());
    ASSERT_NE(dbm, nullptr);
    EXPECT_STREQ(dbm->get_type_info().version_id, "ve1");
    EXPECT_EQ(dbm->get_input_size(), 6u) << "the legacy 6-input form keeps all of its ports";
    // q, k_ring, k_cur, local_mask, seqlen, topk -- same order as the legacy IR.
    EXPECT_EQ(dbm->input_value(0).get_node_shared_ptr(), q);
    EXPECT_EQ(dbm->input_value(1).get_node_shared_ptr(), kr);
    EXPECT_EQ(dbm->input_value(2).get_node_shared_ptr(), kcur);
    EXPECT_EQ(dbm->input_value(3).get_node_shared_ptr(), mask);
    EXPECT_EQ(dbm->input_value(4).get_node_shared_ptr(), seqlen_param) << "seqlen placeholder, not dropped";
    EXPECT_EQ(dbm->input_value(5).get_node_shared_ptr(), topk_param) << "topk stays last";
    EXPECT_TRUE(dbm->is_multisource());
    EXPECT_FALSE(dbm->has_valid_slots());
    EXPECT_EQ(dbm->get_seqlen(), -1);
    EXPECT_EQ(dbm->get_topk(), -1);
    EXPECT_EQ(dbm->get_num_heads(), 2);
    EXPECT_EQ(dbm->get_output_size(), 1u);
    EXPECT_EQ(dbm->get_input_element_type(4), element::i64);
    EXPECT_EQ(dbm->get_input_element_type(5), element::i64);
}

// ---------------------------------------------------------------------------------------------------------------
// Form table: an IR whose attributes disagree with the input count is rejected on read (no silent reinterpretation)
// ---------------------------------------------------------------------------------------------------------------

namespace {

void set_attribute(std::string& xml, const std::string& name, const std::string& from, const std::string& to) {
    const std::string needle = " " + name + "=\"" + from + "\"";
    const auto pos = xml.find(needle);
    ASSERT_NE(pos, std::string::npos) << "attribute not found in the IR: " << needle;
    xml.replace(pos, needle.size(), " " + name + "=\"" + to + "\"");
}

void expect_read_rejected(const std::string& xml, const ov::Tensor& weights) {
    ov::Core core;
    core.add_extension(extension_library());
    EXPECT_THROW(core.read_model(xml, weights), ov::Exception);
}

}  // namespace

TEST(FlashVsrOpsIr, FormTableLegalIrsStillRead) {
    ov::Core core;
    core.add_extension(extension_library());
    for (const auto& model : {make_bsa_read_model(false),
                              make_bsa_read_model(true),
                              make_bsa_cache_write_model(false),
                              make_bsa_cache_write_model(true),
                              make_dbm_model(false),
                              make_dbm_model(true),
                              make_dbm_legacy_model(3),
                              make_dbm_legacy_model(4),
                              make_dbm_legacy_model(5)}) {
        const auto ir = serialize(model);
        EXPECT_NO_THROW(core.read_model(ir.xml, ir.weights()));
    }
}


// The runtime-course forms must serialize the -1 sentinels: a positive seqlen/topk attribute alongside a runtime input
// is an inconsistent IR. (The 6/7-input forms are the runtime ones; the 5-input single-source form is covered by the
// per-form upgrade test above.)
TEST(FlashVsrOpsIr, DraftBlockMaskRuntimeFormsRequireMinusOneSeqlenTopk) {
    for (const bool with_valid_slots : {false, true}) {
        for (const char* attr : {"seqlen", "topk"}) {
            auto ir = serialize(make_dbm_model(with_valid_slots));
            ASSERT_NO_FATAL_FAILURE(set_attribute(ir.xml, attr, "-1", "4"));
            expect_read_rejected(ir.xml, ir.weights());
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// OpenVINO internal ops of FlashVSR IRs (RMS / RoPE, type version "ie_internal_opset") are read through the
// extension: they are not core opset ops, and without a loaded CPU plugin nothing else registers them.
// ---------------------------------------------------------------------------------------------------------------

namespace {

std::shared_ptr<ov::Model> make_internal_ops_model() {
    using ov::op::internal::RMS;
    using ov::op::internal::RoPE;
    auto x = P(element::f32, {1, 4, 2, 8});
    auto gamma = P(element::f32, {8});
    auto cos = P(element::f32, {1, 1, 4, 4});
    auto sin = P(element::f32, {1, 1, 4, 4});
    auto rms = std::make_shared<RMS>(x, gamma, 1e-6, element::f32);
    RoPE::Config config;
    config.rotary_ndims = 8;
    config.cos_sin_ndims = 4;  // not serialized until B3 (a separate upstream PR): see expect_internal_ops_read()
    auto rope = std::make_shared<RoPE>(ov::OutputVector{rms, cos, sin}, config);
    return std::make_shared<ov::Model>(ov::OutputVector{rope}, ov::ParameterVector{x, gamma, cos, sin});
}

void expect_internal_ops_read(ov::Core& core, const SerializedModel& ir) {
    std::shared_ptr<ov::Model> model;
    ASSERT_NO_THROW(model = core.read_model(ir.xml, ir.weights()));
    ASSERT_NE(find_op<ov::op::internal::RMS>(model), nullptr);
    auto rope = find_op<ov::op::internal::RoPE>(model);
    ASSERT_NE(rope, nullptr);
    // `cos_sin_ndims` is only serialized once B3 (`RoPE::visit_attributes`) lands as its own upstream PR
    // (docs/upstream_ledger.md, plan §3 stage 2). Without it the attribute reads back as its default 0, so this asserts
    // what this branch can guarantee: the rest of the configuration round-trips and the op is readable.
    EXPECT_EQ(rope->get_config().rotary_ndims, 8u);
}

}  // namespace

TEST(FlashVsrOpsIr, InternalOpsNeedTheExtensionToBeRead) {
    const auto ir = serialize(make_internal_ops_model());
    EXPECT_NE(ir.xml.find("version=\"ie_internal_opset\""), std::string::npos);

    {
        // A fresh Core without any plugin or extension cannot read ie_internal_opset.
        ov::Core core;
        EXPECT_THROW(core.read_model(ir.xml, ir.weights()), ov::Exception);
    }
    {
        ov::Core core;
        core.add_extension(extension_library());
        expect_internal_ops_read(core, ir);
    }
}

// The CPU plugin registers the same types: a duplicate entry in the same Core must not break reading.
TEST(FlashVsrOpsIr, DuplicateInternalOpExtensionsAreHarmless) {
    const auto ir = serialize(make_internal_ops_model());
    for (const bool duplicates_first : {false, true}) {
        ov::Core core;
        const auto add_duplicates = [&] {
            core.add_extension(std::make_shared<ov::OpExtension<ov::op::internal::RMS>>());
            core.add_extension(std::make_shared<ov::OpExtension<ov::op::internal::RoPE>>());
        };
        if (duplicates_first) {
            add_duplicates();
        }
        core.add_extension(extension_library());
        if (!duplicates_first) {
            add_duplicates();
        }
        expect_internal_ops_read(core, ir);
    }
}
