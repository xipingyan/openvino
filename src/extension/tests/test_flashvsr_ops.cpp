// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// L1: ve1::BlockSparseAttention / ve1::DualSourceBlockSparseAttention / ve1::BlockSparseAttentionWithCacheWrite /
// ve1::DraftBlockMask shape inference, reference evaluation, attribute IR round trip and the legacy "extension"
// version readers used by IRs exported with the FlashVSR fork. No device required.

#include <gtest/gtest.h>

#include <cmath>
#include <cstring>
#include <regex>

#include "openvino/core/except.hpp"
#include "openvino/core/op_extension.hpp"
#include "openvino/extension/dev/ops/ve1/block_sparse_attention.hpp"
#include "openvino/extension/dev/ops/ve1/block_sparse_attention_cache_write.hpp"
#include "openvino/extension/dev/ops/ve1/draft_block_mask.hpp"
#include "openvino/extension/dev/ops/ve1/dual_source_block_sparse_attention.hpp"
#include "openvino/op/constant.hpp"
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
using ov::op::extension::ve1::DualSourceBlockSparseAttention;
namespace element = ov::element;

namespace {

std::shared_ptr<ov::op::v0::Parameter> P(element::Type et, PartialShape shape) {
    return std::make_shared<ov::op::v0::Parameter>(et, std::move(shape));
}

// Scalar softmax scale of the attention ops (mandatory fifth/seventh/seventh input).
std::shared_ptr<ov::op::v0::Parameter> S(element::Type et = element::f16) {
    return P(et, PartialShape{});
}

// Deterministic pseudo-random f32 data in [-1, 1).
std::vector<float> random_f32(size_t n, uint32_t seed) {
    std::vector<float> v(n);
    uint32_t state = seed * 2654435761u + 12345u;
    for (auto& x : v) {
        state = state * 1664525u + 1013904223u;
        x = static_cast<float>((state >> 8) & 0xFFFF) / 32768.0f - 1.0f;
    }
    return v;
}

ov::Tensor make_tensor(element::Type et, const ov::Shape& shape, const std::vector<float>& data) {
    ov::Tensor t(et, shape);
    OPENVINO_ASSERT(et == element::f32 && t.get_size() == data.size());
    std::memcpy(t.data(), data.data(), data.size() * sizeof(float));
    return t;
}

ov::Tensor make_bool_tensor(const ov::Shape& shape, const std::vector<char>& data) {
    ov::Tensor t(element::boolean, shape);
    OPENVINO_ASSERT(t.get_size() == data.size());
    std::memcpy(t.data(), data.data(), data.size());
    return t;
}

ov::Tensor make_i64_scalar(int64_t value) {
    ov::Tensor t(element::i64, ov::Shape{});
    *t.data<int64_t>() = value;
    return t;
}

ov::Tensor make_f32_scalar(float value) {
    ov::Tensor t(element::f32, ov::Shape{});
    *t.data<float>() = value;
    return t;
}

// Copies `count` rows of `row_elems` floats starting at `first_row` of a row-major f32 tensor.
std::vector<float> slice_rows(const ov::Tensor& t, size_t first_row, size_t count, size_t row_elems) {
    const float* p = t.data<const float>() + first_row * row_elems;
    return std::vector<float>(p, p + count * row_elems);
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

TEST(BlockSparseAttentionOp, StaticShapes) {
    auto op = std::make_shared<BlockSparseAttention>(P(element::f16, {1, 256, 8, 64}),
                                                     P(element::f16, {1, 256, 2, 64}),
                                                     P(element::f16, {1, 256, 2, 64}),
                                                     P(element::boolean, {1, 1, 2, 2}),
                                                     S(),
                                                     128,
                                                     128);
    EXPECT_EQ(op->get_type_info().version_id, std::string("ve1"));
    EXPECT_EQ(op->get_input_size(), BlockSparseAttention::kInputs);
    EXPECT_EQ(op->get_output_element_type(0), element::f16);
    EXPECT_EQ(op->get_output_partial_shape(0), (PartialShape{1, 256, 8, 64}));
    EXPECT_FALSE(op->get_causal());
}

TEST(BlockSparseAttentionOp, U8MaskEvAndBroadcastMaskBatch) {
    auto op = std::make_shared<BlockSparseAttention>(P(element::f16, {4, 128, 2, 64}),
                                                     P(element::f16, {4, 128, 2, 64}),
                                                     P(element::f16, {4, 128, 2, 96}),
                                                     P(element::u8, {1, 1, 1, 1}),
                                                     S(),
                                                     128,
                                                     128);
    EXPECT_EQ(op->get_output_partial_shape(0), (PartialShape{4, 128, 2, 96}));
}

TEST(BlockSparseAttentionOp, TailBlockAccepted) {
    auto op = std::make_shared<BlockSparseAttention>(P(element::f16, {1, 200, 2, 64}),
                                                     P(element::f16, {1, 200, 2, 64}),
                                                     P(element::f16, {1, 200, 2, 64}),
                                                     P(element::boolean, {1, 1, 2, 2}),
                                                     S(),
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
                                 S(),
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
                                 S(),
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
                                 S(),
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
                                 S(),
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
                                 S(element::i32),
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
                                 S(),
                                 0,
                                 128);
        },
        "block_size_q must be positive");
    // The scale is a scalar of the compute type.
    expect_validation_error(
        [&] {
            BlockSparseAttention(P(element::f16, {1, 128, 2, 64}),
                                 P(element::f16, {1, 128, 2, 64}),
                                 P(element::f16, {1, 128, 2, 64}),
                                 mask,
                                 P(element::f16, {1}),
                                 128,
                                 128);
        },
        "Rank of `scale` input");
    expect_validation_error(
        [&] {
            BlockSparseAttention(P(element::f16, {1, 128, 2, 64}),
                                 P(element::f16, {1, 128, 2, 64}),
                                 P(element::f16, {1, 128, 2, 64}),
                                 mask,
                                 S(element::f32),
                                 128,
                                 128);
        },
        "Mixed input types");
}

// The arity is fixed: a node cloned onto a different input count is rejected (the dual-source forms are separate ops).
TEST(BlockSparseAttentionOp, FixedArityIsEnforced) {
    auto op = std::make_shared<BlockSparseAttention>(P(element::f16, {1, 128, 2, 64}),
                                                     P(element::f16, {1, 128, 2, 64}),
                                                     P(element::f16, {1, 128, 2, 64}),
                                                     P(element::boolean, {1, 2, 1, 1}),
                                                     S(),
                                                     128,
                                                     128);
    ov::OutputVector too_few{op->input_value(0), op->input_value(1), op->input_value(2), op->input_value(3)};
    EXPECT_THROW(op->clone_with_new_inputs(too_few), ov::Exception);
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

// FlashVSR form: int8 by-channel K cache, by-token V cache, fused write-back (8 inputs, scale mandatory).
// The write-back is its own op class with a fixed arity; the packing-width formula lives on this class only.
TEST(BlockSparseAttentionWithCacheWriteOp, MultiSourceInt8WriteBack) {
    const int64_t E = 128;
    const auto k_last = BlockSparseAttentionWithCacheWrite::get_packed_cache_last_dim(E, true, true);
    const auto v_last = BlockSparseAttentionWithCacheWrite::get_packed_cache_last_dim(E, true, false);
    EXPECT_EQ(k_last, 160);
    EXPECT_EQ(v_last, 132);
    auto op = std::make_shared<BlockSparseAttentionWithCacheWrite>(P(element::f16, {1, -1, 12, E}),
                                                                   P(element::u8, {1, -1, 12, k_last}),
                                                                   P(element::u8, {1, -1, 12, v_last}),
                                                                   P(element::f16, {1, -1, 12, E}),
                                                                   P(element::f16, {1, -1, 12, E}),
                                                                   P(element::boolean, {1, 12, -1, -1}),
                                                                   S(),
                                                                   P(element::i64, {-1}),
                                                                   128,
                                                                   128,
                                                                   false,
                                                                   true);
    EXPECT_EQ(op->get_input_size(), BlockSparseAttentionWithCacheWrite::kInputs);
    EXPECT_EQ(op->get_input_size(), 8u);
    EXPECT_EQ(op->get_output_partial_shape(0), (PartialShape{1, -1, 12, E}));
    auto cloned = ov::as_type_ptr<BlockSparseAttentionWithCacheWrite>(op->clone_with_new_inputs(op->input_values()));
    ASSERT_NE(cloned, nullptr);
    EXPECT_TRUE(cloned->get_key_cache_by_channel());
}

// evaluate() never writes the cache: the write-back form must not claim a reference implementation, even with
// a floating point cache, otherwise a reference execution would silently leave the cache stale.
TEST(BlockSparseAttentionWithCacheWriteOp, WriteBackHasNoEvaluate) {
    const int64_t E = 64;
    auto q = P(element::f16, {1, 128, 2, E});
    auto kc = P(element::f16, {1, 128, 2, E});
    auto vc = P(element::f16, {1, 128, 2, E});
    auto kn = P(element::f16, {1, 128, 2, E});
    auto vn = P(element::f16, {1, 128, 2, E});
    auto mask = P(element::boolean, {1, 2, 1, 2});
    BlockSparseAttentionWithCacheWrite write(q, kc, vc, kn, vn, mask, S(), P(element::i32, {1}), 128, 128);
    EXPECT_FALSE(write.has_evaluate());
    // The read-only dual-source sibling does have the host reference.
    DualSourceBlockSparseAttention read(q, kc, vc, kn, vn, mask, S(), 128, 128);
    EXPECT_TRUE(read.has_evaluate());
}

// Form table: each op class has a fixed arity, so the class alone identifies the form and there is no
// `write_to_cache` attribute to keep in step with it (docs/ops/block_sparse_attention.md).
TEST(BlockSparseAttentionOp, FormTableLegalForms) {
    const int64_t E = 64;
    auto q = P(element::f16, {1, 128, 2, E});
    auto kc = P(element::f16, {1, 128, 2, E});
    auto vc = P(element::f16, {1, 128, 2, E});
    // One 128-token key block: Lk = 128.
    auto single_mask = P(element::boolean, {1, 2, 1, 1});
    EXPECT_NO_THROW(BlockSparseAttention(q, kc, vc, single_mask, S(), 128, 128));
    EXPECT_NO_THROW(BlockSparseAttention(q, kc, vc, single_mask, S(), 128, 128, true));
}

TEST(DualSourceBlockSparseAttentionOp, FormTableLegalForms) {
    const int64_t E = 64;
    auto q = P(element::f16, {1, 128, 2, E});
    auto kc = P(element::f16, {1, 128, 2, E});
    auto vc = P(element::f16, {1, 128, 2, E});
    auto mask = P(element::boolean, {1, 2, 1, 2});  // ceil(128/128) + ceil(128/128) key blocks
    EXPECT_NO_THROW(DualSourceBlockSparseAttention(q, kc, vc, kc, vc, mask, S(), 128, 128));
    EXPECT_NO_THROW(DualSourceBlockSparseAttention(q, kc, vc, kc, vc, mask, S(), 128, 128, true));
}

TEST(BlockSparseAttentionWithCacheWriteOp, FormTableLegalForms) {
    const int64_t E = 64;
    auto q = P(element::f16, {1, 128, 2, E});
    auto kc = P(element::f16, {1, 128, 2, E});
    auto vc = P(element::f16, {1, 128, 2, E});
    auto mask = P(element::boolean, {1, 2, 1, 2});  // ceil(128/128) + ceil(128/128) key blocks
    // Write back: 8 inputs (scale before write_indices), both index types.
    EXPECT_NO_THROW(BlockSparseAttentionWithCacheWrite(q, kc, vc, kc, vc, mask, S(), P(element::i64, {1}), 128, 128));
    EXPECT_NO_THROW(BlockSparseAttentionWithCacheWrite(q, kc, vc, kc, vc, mask, S(), P(element::i32, {1}), 128, 128));
}

// Read-only dual-source op: shape inference, clone and attributes.
TEST(DualSourceBlockSparseAttentionOp, StaticShapesAndClone) {
    const int64_t E = 64;
    auto op = std::make_shared<DualSourceBlockSparseAttention>(P(element::f16, {1, 256, 8, E}),
                                                               P(element::f16, {1, 384, 2, E}),
                                                               P(element::f16, {1, 384, 2, 96}),
                                                               P(element::f16, {1, 128, 2, E}),
                                                               P(element::f16, {1, 128, 2, 96}),
                                                               P(element::boolean, {1, 1, 2, 4}),
                                                               S(),
                                                               128,
                                                               128,
                                                               true);
    EXPECT_EQ(op->get_type_info().version_id, std::string("ve1"));
    EXPECT_EQ(op->get_input_size(), DualSourceBlockSparseAttention::kInputs);
    EXPECT_EQ(op->get_input_size(), 7u);
    EXPECT_EQ(op->get_output_element_type(0), element::f16);
    EXPECT_EQ(op->get_output_partial_shape(0), (PartialShape{1, 256, 8, 96}));
    auto cloned = ov::as_type_ptr<DualSourceBlockSparseAttention>(op->clone_with_new_inputs(op->input_values()));
    ASSERT_NE(cloned, nullptr);
    EXPECT_TRUE(cloned->get_causal());
    EXPECT_EQ(cloned->get_block_size_q(), 128);
    EXPECT_EQ(cloned->get_block_size_kv(), 128);
    // Mask key-block columns must equal cache blocks + cur blocks.
    expect_validation_error(
        [&] {
            DualSourceBlockSparseAttention(P(element::f16, {1, 256, 8, E}),
                                           P(element::f16, {1, 384, 2, E}),
                                           P(element::f16, {1, 384, 2, E}),
                                           P(element::f16, {1, 128, 2, E}),
                                           P(element::f16, {1, 128, 2, E}),
                                           P(element::boolean, {1, 1, 2, 3}),
                                           S(),
                                           128,
                                           128);
        },
        "key-block dim");
}

// The read-only dual-source op has no int8 compressed-cache mode (that belongs to BlockSparseAttentionWithCacheWrite):
// a u8 cache next to float key_cur/value_cur is a mixed-type node and is rejected.
TEST(DualSourceBlockSparseAttentionOp, Int8CacheIsRejected) {
    const int64_t E = 64;
    const auto k_last = BlockSparseAttentionWithCacheWrite::get_packed_cache_last_dim(E, true, false);
    expect_validation_error(
        [&] {
            DualSourceBlockSparseAttention(P(element::f16, {1, 128, 2, E}),
                                           P(element::u8, {1, 128, 2, k_last}),
                                           P(element::u8, {1, 128, 2, k_last}),
                                           P(element::f16, {1, 128, 2, E}),
                                           P(element::f16, {1, 128, 2, E}),
                                           P(element::boolean, {1, 2, 1, 2}),
                                           S(),
                                           128,
                                           128);
        },
        "Mixed input types");
}

// A key_cache that is u8 while value_cache is not is rejected (the two are compressed together).
TEST(BlockSparseAttentionWithCacheWriteOp, MixedCacheDtypeIsRejected) {
    const int64_t E = 64;
    const auto k_last = BlockSparseAttentionWithCacheWrite::get_packed_cache_last_dim(E, true, false);
    expect_validation_error(
        [&] {
            BlockSparseAttentionWithCacheWrite(P(element::f16, {1, 128, 2, E}),
                                               P(element::u8, {1, 128, 2, k_last}),
                                               P(element::f16, {1, 128, 2, E}),
                                               P(element::f16, {1, 128, 2, E}),
                                               P(element::f16, {1, 128, 2, E}),
                                               P(element::boolean, {1, 2, 1, 2}),
                                               S(),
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
                                               S(),
                                               P(element::f16, {1}),
                                               128,
                                               128);
        },
        "i32 or i64 write_indices");
}

// ---------------------------------------------------------------------------------------------------------------
// Reference evaluation (CPU, f32): BlockSparseAttention / DualSourceBlockSparseAttention
// ---------------------------------------------------------------------------------------------------------------

namespace {

// Runs Node::evaluate on a statically shaped node and returns its single output.
ov::Tensor evaluate_op(const ov::Node& op, const ov::TensorVector& inputs) {
    ov::TensorVector outputs{ov::Tensor(op.get_output_element_type(0), op.get_output_shape(0))};
    EXPECT_TRUE(op.has_evaluate());
    EXPECT_TRUE(op.evaluate(outputs, inputs));
    return outputs[0];
}

void expect_tensors_near(const ov::Tensor& a, const ov::Tensor& b, float tol) {
    ASSERT_EQ(a.get_shape(), b.get_shape());
    ASSERT_EQ(a.get_element_type(), element::f32);
    for (size_t i = 0; i < a.get_size(); ++i) {
        ASSERT_NEAR(a.data<const float>()[i], b.data<const float>()[i], tol) << "at element " << i;
    }
}

}  // namespace

// DualSourceBlockSparseAttention attends over concat(cache, cur): its evaluate() equals the single-source
// BlockSparseAttention over the manually concatenated K/V with the same mask and scale.
TEST(DualSourceBlockSparseAttentionOp, EvaluateEqualsSingleSourceOverConcatenatedKV) {
    const size_t B = 1, Lq = 8, Hq = 2, Hkv = 1, E = 4, Ev = 6, Lc = 8, Ln = 4;
    const int64_t bs = 4;
    const float scale = 0.5f;
    // 2 query blocks x (2 cache blocks + 1 cur block); every row keeps at least one block.
    const std::vector<char> mask_data{1, 0, 1, 0, 1, 1};
    const auto q = make_tensor(element::f32, {B, Lq, Hq, E}, random_f32(B * Lq * Hq * E, 1));
    const auto kc = random_f32(B * Lc * Hkv * E, 2);
    const auto vc = random_f32(B * Lc * Hkv * Ev, 3);
    const auto kn = random_f32(B * Ln * Hkv * E, 4);
    const auto vn = random_f32(B * Ln * Hkv * Ev, 5);
    auto cat = [](std::vector<float> a, const std::vector<float>& b) {
        a.insert(a.end(), b.begin(), b.end());
        return a;
    };

    DualSourceBlockSparseAttention dual(P(element::f32, {B, Lq, Hq, E}),
                                        P(element::f32, {B, Lc, Hkv, E}),
                                        P(element::f32, {B, Lc, Hkv, Ev}),
                                        P(element::f32, {B, Ln, Hkv, E}),
                                        P(element::f32, {B, Ln, Hkv, Ev}),
                                        P(element::boolean, {1, 1, 2, 3}),
                                        S(element::f32),
                                        bs,
                                        bs);
    EXPECT_EQ(dual.get_output_shape(0), (ov::Shape{B, Lq, Hq, Ev}));
    const auto dual_out = evaluate_op(dual,
                                      {q,
                                       make_tensor(element::f32, {B, Lc, Hkv, E}, kc),
                                       make_tensor(element::f32, {B, Lc, Hkv, Ev}, vc),
                                       make_tensor(element::f32, {B, Ln, Hkv, E}, kn),
                                       make_tensor(element::f32, {B, Ln, Hkv, Ev}, vn),
                                       make_bool_tensor({1, 1, 2, 3}, mask_data),
                                       make_f32_scalar(scale)});

    BlockSparseAttention single(P(element::f32, {B, Lq, Hq, E}),
                                P(element::f32, {B, Lc + Ln, Hkv, E}),
                                P(element::f32, {B, Lc + Ln, Hkv, Ev}),
                                P(element::boolean, {1, 1, 2, 3}),
                                S(element::f32),
                                bs,
                                bs);
    const auto single_out = evaluate_op(single,
                                        {q,
                                         make_tensor(element::f32, {B, Lc + Ln, Hkv, E}, cat(kc, kn)),
                                         make_tensor(element::f32, {B, Lc + Ln, Hkv, Ev}, cat(vc, vn)),
                                         make_bool_tensor({1, 1, 2, 3}, mask_data),
                                         make_f32_scalar(scale)});
    expect_tensors_near(dual_out, single_out, 1e-6f);
}

// Same parity for the causal flag and a batch of 2 (the sources are concatenated per batch element).
TEST(DualSourceBlockSparseAttentionOp, EvaluateParityBatchAndCausal) {
    const size_t B = 2, Lq = 4, Hq = 2, Hkv = 2, E = 4, Lc = 4, Ln = 4;
    const int64_t bs = 4;
    const std::vector<char> mask_data{1, 1};  // Bm = 1, Hm = 1, 1 query block, 2 key blocks
    const auto q = make_tensor(element::f32, {B, Lq, Hq, E}, random_f32(B * Lq * Hq * E, 11));
    const auto kc = random_f32(B * Lc * Hkv * E, 12);
    const auto vc = random_f32(B * Lc * Hkv * E, 13);
    const auto kn = random_f32(B * Ln * Hkv * E, 14);
    const auto vn = random_f32(B * Ln * Hkv * E, 15);
    // Per-batch concatenation of the two sources along the sequence axis.
    std::vector<float> k_cat, v_cat;
    for (size_t b = 0; b < B; ++b) {
        const auto append = [&](std::vector<float>& dst, const std::vector<float>& src, size_t len) {
            dst.insert(dst.end(),
                       src.begin() + b * len * Hkv * E,
                       src.begin() + (b + 1) * len * Hkv * E);
        };
        append(k_cat, kc, Lc);
        append(k_cat, kn, Ln);
        append(v_cat, vc, Lc);
        append(v_cat, vn, Ln);
    }
    for (const bool causal : {false, true}) {
        SCOPED_TRACE(causal ? "causal" : "non-causal");
        DualSourceBlockSparseAttention dual(P(element::f32, {B, Lq, Hq, E}),
                                            P(element::f32, {B, Lc, Hkv, E}),
                                            P(element::f32, {B, Lc, Hkv, E}),
                                            P(element::f32, {B, Ln, Hkv, E}),
                                            P(element::f32, {B, Ln, Hkv, E}),
                                            P(element::boolean, {1, 1, 1, 2}),
                                            S(element::f32),
                                            bs,
                                            bs,
                                            causal);
        const auto dual_out = evaluate_op(dual,
                                          {q,
                                           make_tensor(element::f32, {B, Lc, Hkv, E}, kc),
                                           make_tensor(element::f32, {B, Lc, Hkv, E}, vc),
                                           make_tensor(element::f32, {B, Ln, Hkv, E}, kn),
                                           make_tensor(element::f32, {B, Ln, Hkv, E}, vn),
                                           make_bool_tensor({1, 1, 1, 2}, mask_data),
                                           make_f32_scalar(0.5f)});
        BlockSparseAttention single(P(element::f32, {B, Lq, Hq, E}),
                                    P(element::f32, {B, Lc + Ln, Hkv, E}),
                                    P(element::f32, {B, Lc + Ln, Hkv, E}),
                                    P(element::boolean, {1, 1, 1, 2}),
                                    S(element::f32),
                                    bs,
                                    bs,
                                    causal);
        const auto single_out = evaluate_op(single,
                                            {q,
                                             make_tensor(element::f32, {B, Lc + Ln, Hkv, E}, k_cat),
                                             make_tensor(element::f32, {B, Lc + Ln, Hkv, E}, v_cat),
                                             make_bool_tensor({1, 1, 1, 2}, mask_data),
                                             make_f32_scalar(0.5f)});
        expect_tensors_near(dual_out, single_out, 1e-6f);
    }
}

// A block_mask of batch 1 broadcasts across B: evaluating B=2 with one mask equals evaluating each batch element
// separately with that same mask and equals evaluating with the mask explicitly replicated to Bm == B.
TEST(BlockSparseAttentionOp, EvaluateBroadcastsMaskBatch) {
    const size_t B = 2, Lq = 8, Lk = 8, Hq = 2, Hkv = 2, E = 4;
    const int64_t bs = 4;
    const float scale = 0.5f;
    // Hm = 2: per-head patterns over 2x2 blocks, every row keeps at least one block.
    const std::vector<char> mask1{1, 0, 1, 1, /* head 1 */ 0, 1, 1, 1};
    std::vector<char> mask_rep = mask1;
    mask_rep.insert(mask_rep.end(), mask1.begin(), mask1.end());
    const auto q_data = random_f32(B * Lq * Hq * E, 21);
    const auto k_data = random_f32(B * Lk * Hkv * E, 22);
    const auto v_data = random_f32(B * Lk * Hkv * E, 23);

    BlockSparseAttention bcast(P(element::f32, {B, Lq, Hq, E}),
                               P(element::f32, {B, Lk, Hkv, E}),
                               P(element::f32, {B, Lk, Hkv, E}),
                               P(element::boolean, {1, 2, 2, 2}),
                               S(element::f32),
                               bs,
                               bs);
    const auto bcast_out = evaluate_op(bcast,
                                       {make_tensor(element::f32, {B, Lq, Hq, E}, q_data),
                                        make_tensor(element::f32, {B, Lk, Hkv, E}, k_data),
                                        make_tensor(element::f32, {B, Lk, Hkv, E}, v_data),
                                        make_bool_tensor({1, 2, 2, 2}, mask1),
                                        make_f32_scalar(scale)});

    // Explicitly replicated mask (Bm == B).
    BlockSparseAttention replicated(P(element::f32, {B, Lq, Hq, E}),
                                    P(element::f32, {B, Lk, Hkv, E}),
                                    P(element::f32, {B, Lk, Hkv, E}),
                                    P(element::boolean, {2, 2, 2, 2}),
                                    S(element::f32),
                                    bs,
                                    bs);
    const auto replicated_out = evaluate_op(replicated,
                                            {make_tensor(element::f32, {B, Lq, Hq, E}, q_data),
                                             make_tensor(element::f32, {B, Lk, Hkv, E}, k_data),
                                             make_tensor(element::f32, {B, Lk, Hkv, E}, v_data),
                                             make_bool_tensor({2, 2, 2, 2}, mask_rep),
                                             make_f32_scalar(scale)});
    expect_tensors_near(bcast_out, replicated_out, 1e-6f);

    // Each batch element evaluated on its own with the same single mask.
    BlockSparseAttention single_batch(P(element::f32, {1, Lq, Hq, E}),
                                      P(element::f32, {1, Lk, Hkv, E}),
                                      P(element::f32, {1, Lk, Hkv, E}),
                                      P(element::boolean, {1, 2, 2, 2}),
                                      S(element::f32),
                                      bs,
                                      bs);
    const auto q_t = make_tensor(element::f32, {B, Lq, Hq, E}, q_data);
    const auto k_t = make_tensor(element::f32, {B, Lk, Hkv, E}, k_data);
    const auto v_t = make_tensor(element::f32, {B, Lk, Hkv, E}, v_data);
    std::vector<std::vector<float>> per_batch;
    for (size_t b = 0; b < B; ++b) {
        const auto out = evaluate_op(single_batch,
                                     {make_tensor(element::f32, {1, Lq, Hq, E}, slice_rows(q_t, b, 1, Lq * Hq * E)),
                                      make_tensor(element::f32, {1, Lk, Hkv, E}, slice_rows(k_t, b, 1, Lk * Hkv * E)),
                                      make_tensor(element::f32, {1, Lk, Hkv, E}, slice_rows(v_t, b, 1, Lk * Hkv * E)),
                                      make_bool_tensor({1, 2, 2, 2}, mask1),
                                      make_f32_scalar(scale)});
        const auto expected = slice_rows(bcast_out, b, 1, Lq * Hq * E);
        ASSERT_EQ(out.get_size(), expected.size());
        for (size_t i = 0; i < expected.size(); ++i) {
            ASSERT_NEAR(out.data<const float>()[i], expected[i], 1e-6f) << "batch " << b << " element " << i;
        }
        per_batch.push_back(expected);
    }
    // The batch elements carry different data, so a mask accidentally reading only batch 0 would be caught above.
    EXPECT_NE(per_batch[0], per_batch[1]);
}

// ---------------------------------------------------------------------------------------------------------------
// DraftBlockMask
// ---------------------------------------------------------------------------------------------------------------

namespace {

std::shared_ptr<ov::op::v0::Constant> I32(int32_t value) {
    return ov::op::v0::Constant::create(element::i32, ov::Shape{}, std::vector<int32_t>{value});
}

}  // namespace

TEST(DraftBlockMaskOp, StaticShapes) {
    auto op = std::make_shared<DraftBlockMask>(P(element::f16, {4, 128, 4}),
                                               P(element::f16, {4, 128, 4}),
                                               P(element::f16, {2, 128, 4}),
                                               P(element::u8, {2, 2}),
                                               I32(3),
                                               I32(2),
                                               2,
                                               2);
    EXPECT_EQ(op->get_type_info().version_id, std::string("ve1"));
    EXPECT_EQ(op->get_input_size(), DraftBlockMask::kInputs);
    EXPECT_EQ(op->get_output_element_type(0), element::boolean);
    // Nk = Nk_ring + Nk_cur; the mask is computed once, so the batch dim is always 1.
    EXPECT_EQ(op->get_output_partial_shape(0), (PartialShape{1, 2, 4, 6}));
    EXPECT_EQ(op->get_k_ring_layout(), DraftBlockMask::kLayoutUncompressed);
    EXPECT_FALSE(op->is_k_ring_compressed());
}

TEST(DraftBlockMaskOp, StreamingCacheShapes) {
    auto op = std::make_shared<DraftBlockMask>(P(element::f16, {8, 128, 4}),
                                               P(element::f16, {16, 128, 4}),
                                               P(element::f16, {4, 128, 4}),
                                               P(element::boolean, {4, 4}),
                                               I32(3),
                                               P(element::i64, {}),
                                               2,
                                               4);
    EXPECT_EQ(op->get_output_partial_shape(0), (PartialShape{1, 2, 8, 20}));
}

// `topk` and `valid_slots` are runtime scalars (rank 0 or 1, i32 or i64); fully dynamic inputs are accepted.
TEST(DraftBlockMaskOp, RuntimeTopkAndValidSlots) {
    auto op = std::make_shared<DraftBlockMask>(P(element::f16, PartialShape::dynamic(3)),
                                               P(element::f16, PartialShape::dynamic(3)),
                                               P(element::f16, PartialShape::dynamic(3)),
                                               P(element::boolean, PartialShape::dynamic(2)),
                                               P(element::i64, PartialShape::dynamic()),
                                               P(element::i64, PartialShape::dynamic()),
                                               2,
                                               1);
    EXPECT_EQ(op->get_input_size(), DraftBlockMask::kInputs);
    EXPECT_EQ(op->get_output_partial_shape(0), (PartialShape{1, 2, Dimension::dynamic(), Dimension::dynamic()}));
    auto cloned = ov::as_type_ptr<DraftBlockMask>(op->clone_with_new_inputs(op->input_values()));
    ASSERT_NE(cloned, nullptr);
    EXPECT_EQ(cloned->get_input_size(), DraftBlockMask::kInputs);
    EXPECT_EQ(cloned->get_num_heads(), 2);
    EXPECT_EQ(cloned->get_num_slots(), 1);
    EXPECT_EQ(cloned->get_k_ring_layout(), DraftBlockMask::kLayoutUncompressed);
    // rank-1 scalars are accepted as well
    EXPECT_NO_THROW(DraftBlockMask(P(element::f16, PartialShape::dynamic(3)),
                                   P(element::f16, PartialShape::dynamic(3)),
                                   P(element::f16, PartialShape::dynamic(3)),
                                   P(element::boolean, PartialShape::dynamic(2)),
                                   P(element::i32, {1}),
                                   P(element::i32, {1}),
                                   2,
                                   1));
}

TEST(DraftBlockMaskOp, ValidationErrors) {
    // Inputs: [q, k_ring, k_cur, local_mask, topk, valid_slots].
    expect_validation_error(
        [] {
            DraftBlockMask(P(element::f16, {Dimension::dynamic(), 128, 5}),
                           P(element::f16, {Dimension::dynamic(), 128, 5}),
                           P(element::f16, {Dimension::dynamic(), 128, 5}),
                           P(element::boolean, PartialShape::dynamic(2)),
                           P(element::i64, {1}),
                           P(element::i64, {1}),
                           2,
                           1);
        },
        "must be divisible by num_heads");
    // The runtime `topk` and `valid_slots` must be integer scalars (checked below with the rank cases).
    expect_validation_error(
        [] {
            DraftBlockMask(P(element::f16, PartialShape::dynamic(3)),
                           P(element::f16, PartialShape::dynamic(3)),
                           P(element::f16, PartialShape::dynamic(3)),
                           P(element::boolean, PartialShape::dynamic(2)),
                           P(element::f32, {1}),
                           P(element::i64, {1}),
                           2,
                           1);
        },
        "expects an i32 or i64 topk element type");
    expect_validation_error(
        [] {
            DraftBlockMask(P(element::f16, PartialShape::dynamic(3)),
                           P(element::f16, PartialShape::dynamic(3)),
                           P(element::f16, PartialShape::dynamic(3)),
                           P(element::boolean, PartialShape::dynamic(2)),
                           P(element::i64, {1}),
                           P(element::f32, {1}),
                           2,
                           1);
        },
        "expects an i32 or i64 valid_slots element type");
    expect_validation_error(
        [] {
            DraftBlockMask(P(element::f16, PartialShape::dynamic(3)),
                           P(element::f16, PartialShape::dynamic(3)),
                           P(element::f16, PartialShape::dynamic(3)),
                           P(element::boolean, PartialShape::dynamic(2)),
                           P(element::i64, {1, 1}),
                           P(element::i64, {1}),
                           2,
                           1);
        },
        "Rank of `topk` input");
    expect_validation_error(
        [] {
            DraftBlockMask(P(element::f16, PartialShape::dynamic(3)),
                           P(element::f16, PartialShape::dynamic(3)),
                           P(element::f16, PartialShape::dynamic(3)),
                           P(element::boolean, PartialShape::dynamic(2)),
                           P(element::i64, {1}),
                           P(element::i64, {1, 1}),
                           2,
                           1);
        },
        "Rank of `valid_slots` input");
    // Nk_ring must be a whole number of ring slots (5 % 3 != 0) ...
    expect_validation_error(
        [] {
            DraftBlockMask(P(element::f16, {4, 128, 4}),
                           P(element::f16, {5, 128, 4}),
                           P(element::f16, {2, 128, 4}),
                           P(element::boolean, {1, 1}),
                           I32(3),
                           I32(1),
                           2,
                           3);
        },
        "k_ring_windows block count (5) must be divisible by num_slots");
    // ... and of local_mask's HW (5 % 2 != 0), independently of the slot count.
    expect_validation_error(
        [] {
            DraftBlockMask(P(element::f16, {4, 128, 4}),
                           P(element::f16, {5, 128, 4}),
                           P(element::f16, {2, 128, 4}),
                           P(element::boolean, {2, 2}),
                           I32(3),
                           I32(1),
                           2,
                           5);
        },
        "k_ring_windows block count (5) must be divisible by local_mask's HW");
    // Each source independently: k_cur of 3 windows with HW == 2.
    expect_validation_error(
        [] {
            DraftBlockMask(P(element::f16, {4, 128, 4}),
                           P(element::f16, {4, 128, 4}),
                           P(element::f16, {3, 128, 4}),
                           P(element::boolean, {2, 2}),
                           I32(3),
                           I32(1),
                           2,
                           2);
        },
        "k_cur_windows block count");
    expect_validation_error(
        [] {
            DraftBlockMask(P(element::f16, {4, 128, 4}),
                           P(element::f16, {4, 128, 4}),
                           P(element::f16, {2, 128, 4}),
                           P(element::boolean, {2, 3}),
                           I32(3),
                           I32(1),
                           2,
                           2);
        },
        "local_mask must be square");
    // num_slots / num_heads must be positive.
    expect_validation_error(
        [] {
            DraftBlockMask(P(element::f16, PartialShape::dynamic(3)),
                           P(element::f16, PartialShape::dynamic(3)),
                           P(element::f16, PartialShape::dynamic(3)),
                           P(element::boolean, PartialShape::dynamic(2)),
                           I32(1),
                           I32(1),
                           2,
                           0);
        },
        "num_slots must be positive");
    expect_validation_error(
        [] {
            DraftBlockMask(P(element::f16, PartialShape::dynamic(3)),
                           P(element::f16, PartialShape::dynamic(3)),
                           P(element::f16, PartialShape::dynamic(3)),
                           P(element::boolean, PartialShape::dynamic(2)),
                           I32(1),
                           I32(1),
                           0,
                           1);
        },
        "num_heads must be positive");
}

// FlashVSR form: raw int8 by-channel ring cache (layout u8_by_channel) + runtime valid_slots.
TEST(DraftBlockMaskOp, MultiSourceInt8ValidSlots) {
    auto op = std::make_shared<DraftBlockMask>(P(element::f16, {-1, 128, 1536}),
                                               P(element::u8, {1, 3 * 128 * 4, 12, 160}),
                                               P(element::f16, {-1, 128, 1536}),
                                               P(element::u8, {-1, -1}),
                                               P(element::i64, {1}),
                                               P(element::i64, {1}),
                                               12,
                                               3,
                                               DraftBlockMask::kLayoutU8ByChannel);
    EXPECT_EQ(op->get_input_size(), DraftBlockMask::kInputs);
    EXPECT_TRUE(op->is_k_ring_compressed());
    EXPECT_EQ(op->get_output_partial_shape(0), (PartialShape{1, 12, -1, -1}));
    auto cloned = ov::as_type_ptr<DraftBlockMask>(op->clone_with_new_inputs(op->input_values()));
    ASSERT_NE(cloned, nullptr);
    EXPECT_EQ(cloned->get_input_size(), DraftBlockMask::kInputs);
    EXPECT_EQ(cloned->get_num_slots(), 3);
    EXPECT_EQ(cloned->get_num_heads(), 12);
    EXPECT_EQ(cloned->get_k_ring_layout(), "u8_by_channel");
    EXPECT_TRUE(cloned->is_k_ring_compressed());
    // The raw u8 cache has no host reference.
    EXPECT_FALSE(cloned->has_evaluate());
}

// Layout "u8_by_token"/"u8_by_channel": k_ring is the RAW rank-4 cache [1, Lk_cache, Hkv, E(+meta)] and
// Nk_ring = Lk_cache / block_s.
TEST(DraftBlockMaskOp, RawU8CacheWindowCount) {
    const auto make = [](int64_t lk_cache, const char* layout) {
        return std::make_shared<DraftBlockMask>(P(element::f16, {4, 4, 8}),                  // block_s = 4
                                                P(element::u8, {1, lk_cache, 2, 12}),        // raw cache
                                                P(element::f16, {2, 4, 8}),                  // Nk_cur = 2
                                                P(element::boolean, {2, 2}),                 // HW = 2
                                                I32(2),
                                                I32(1),
                                                2,
                                                2,
                                                layout);
    };
    for (const char* layout : {DraftBlockMask::kLayoutU8ByToken, DraftBlockMask::kLayoutU8ByChannel}) {
        SCOPED_TRACE(layout);
        // Lk_cache = 16 -> 4 ring windows; Nk = 4 + 2.
        auto ok = make(16, layout);
        EXPECT_EQ(ok->get_output_partial_shape(0), (PartialShape{1, 2, 4, 6}));
        EXPECT_EQ(ok->get_k_ring_layout(), layout);
        // Lk_cache is not a multiple of block_s.
        expect_validation_error([&] { make(18, layout); }, "must be divisible by block_s");
    }
    // A dynamic Lk_cache leaves Nk dynamic but is accepted.
    EXPECT_NO_THROW(DraftBlockMask(P(element::f16, {4, 4, 8}),
                                   P(element::u8, {1, -1, 2, 12}),
                                   P(element::f16, {2, 4, 8}),
                                   P(element::boolean, {2, 2}),
                                   I32(2),
                                   I32(1),
                                   2,
                                   2,
                                   DraftBlockMask::kLayoutU8ByToken));
}

// A rank-4 k_ring_windows is the raw int8 cache and must be u8, whatever the layout attribute says.
TEST(DraftBlockMaskOp, Rank4KRingMustBeU8) {
    for (const char* layout : {DraftBlockMask::kLayoutUncompressed, DraftBlockMask::kLayoutU8ByToken}) {
        SCOPED_TRACE(layout);
        expect_validation_error(
            [&] {
                DraftBlockMask(P(element::f16, {4, 4, 8}),
                               P(element::f16, {1, 16, 2, 12}),
                               P(element::f16, {2, 4, 8}),
                               P(element::boolean, {2, 2}),
                               I32(2),
                               I32(1),
                               2,
                               2,
                               layout);
            },
            "must be u8");
    }
}

// The rank of k_ring_windows is read, not folded: an unknown rank is compatible with both forms, a known rank must be
// the form the layout names. Rank 0 (a scalar) carries no window, so it is refused like any other wrong rank; the
// negative case below fails if "rank unknown" and "rank 0" are read as one value again.
TEST(DraftBlockMaskOp, Rank0KRingIsRejectedUnlikeAnUnknownRank) {
    // Rank 0: refused, with the message of a wrongly ranked ring.
    for (const char* layout : {DraftBlockMask::kLayoutUncompressed, DraftBlockMask::kLayoutU8ByToken}) {
        SCOPED_TRACE(layout);
        const bool compressed = std::string(layout) != DraftBlockMask::kLayoutUncompressed;
        const auto ring = compressed ? P(element::u8, PartialShape{}) : P(element::f16, PartialShape{});
        expect_validation_error(
            [&] {
                DraftBlockMask(P(element::f16, {4, 4, 8}),
                               ring,
                               P(element::f16, {2, 4, 8}),
                               P(element::boolean, {2, 2}),
                               I32(2),
                               I32(1),
                               2,
                               2,
                               layout);
            },
            compressed ? "k_ring_windows must be rank 4 for k_ring_layout 'u8_by_token'"
                       : "k_ring_windows must be rank 3 for k_ring_layout 'uncompressed'");
    }
    // An unknown rank is not a rank 0: the same node with a fully dynamic k_ring_windows is accepted.
    EXPECT_NO_THROW(DraftBlockMask(P(element::f16, {4, 4, 8}),
                                   P(element::f16, PartialShape::dynamic()),
                                   P(element::f16, {2, 4, 8}),
                                   P(element::boolean, {2, 2}),
                                   I32(2),
                                   I32(1),
                                   2,
                                   2,
                                   DraftBlockMask::kLayoutUncompressed));
}

// The output's Nq is q_windows' own extent: its symbol and its interval are carried over verbatim (they describe the same
// axis of the same node), while the derived extents get their own plain dimension. Dropping the symbol (e.g. by
// rebuilding the dimension from its value) is what this test fails on.
TEST(DraftBlockMaskOp, OutputNqKeepsTheQuerySymbolAndInterval) {
    // A query of unknown rank carries no Nq to copy: indexing its extent by value would throw (the output's Nq is dynamic).
    auto unknown = P(element::f16, PartialShape::dynamic());
    EXPECT_NO_THROW({
        DraftBlockMask no_throw(unknown,
                                P(element::f16, {4, 128, 4}),
                                P(element::f16, {2, 128, 4}),
                                P(element::u8, {2, 2}),
                                I32(2),
                                I32(1),
                                2,
                                2);
        EXPECT_EQ(no_throw.get_output_partial_shape(0), (PartialShape{1, 2, Dimension::dynamic(), 6}));
    });
    const auto symbol = std::make_shared<ov::Symbol>();
    auto q_shape = PartialShape{Dimension::dynamic(), 128, 4};
    q_shape[0].set_symbol(symbol);
    auto q = std::make_shared<ov::op::v0::Parameter>(element::f16, q_shape);
    auto op = std::make_shared<DraftBlockMask>(q->output(0),
                                               P(element::f16, {4, 128, 4}),
                                               P(element::f16, {2, 128, 4}),
                                               P(element::boolean, {2, 2}),
                                               I32(2),
                                               I32(1),
                                               2,
                                               2);
    const auto out = op->get_output_partial_shape(0);
    ASSERT_EQ(out.rank().get_length(), 4);
    EXPECT_TRUE(out[2].get_symbol() == symbol);
    EXPECT_EQ(out[2], Dimension::dynamic());
    // A known interval is carried over too (not collapsed to its static value, and not widened).
    auto ranged = std::make_shared<ov::op::v0::Parameter>(element::f16, PartialShape{Dimension(8, 16), 128, 4});
    auto op2 = std::make_shared<DraftBlockMask>(ranged->output(0),
                                                P(element::f16, {4, 128, 4}),
                                                P(element::f16, {2, 128, 4}),
                                                P(element::boolean, {2, 2}),
                                                I32(2),
                                                I32(1),
                                                2,
                                                2);
    EXPECT_EQ(op2->get_output_partial_shape(0)[2], Dimension(8, 16));
}

TEST(DraftBlockMaskOp, InvalidLayoutAndLayoutRankMismatchAreRejected) {
    // Unknown layout string.
    expect_validation_error(
        [] {
            DraftBlockMask(P(element::f16, {4, 4, 8}),
                           P(element::f16, {4, 4, 8}),
                           P(element::f16, {2, 4, 8}),
                           P(element::boolean, {2, 2}),
                           I32(2),
                           I32(1),
                           2,
                           2,
                           "u8_per_token");
        },
        "k_ring_layout must be");
    // "uncompressed" with a rank-4 u8 raw cache: the ring must be the rank-3 float view of the query type.
    EXPECT_THROW(DraftBlockMask(P(element::f16, {4, 4, 8}),
                                P(element::u8, {1, 16, 2, 12}),
                                P(element::f16, {2, 4, 8}),
                                P(element::boolean, {2, 2}),
                                I32(2),
                                I32(1),
                                2,
                                2,
                                DraftBlockMask::kLayoutUncompressed),
                 ov::NodeValidationFailure);
    // "u8_by_token" with a rank-3 f16 ring: the layout requires a u8 ring ...
    expect_validation_error(
        [] {
            DraftBlockMask(P(element::f16, {4, 4, 8}),
                           P(element::f16, {4, 4, 8}),
                           P(element::f16, {2, 4, 8}),
                           P(element::boolean, {2, 2}),
                           I32(2),
                           I32(1),
                           2,
                           2,
                           DraftBlockMask::kLayoutU8ByToken);
        },
        "requires a u8 k_ring_windows");
    // ... and a u8 ring of rank 3 is not the raw rank-4 cache either.
    expect_validation_error(
        [] {
            DraftBlockMask(P(element::f16, {4, 4, 8}),
                           P(element::u8, {4, 4, 8}),
                           P(element::f16, {2, 4, 8}),
                           P(element::boolean, {2, 2}),
                           I32(2),
                           I32(1),
                           2,
                           2,
                           DraftBlockMask::kLayoutU8ByToken);
        },
        "must be rank 4");
}

// The raw int8 cache is one batch slice: its dim 1 is that slice's own Lk_cache (a JIT define of the pooling stages), so a
// batched cache would have every batch but the first silently ignored. It is rejected; a dynamic dim 0 stays allowed.
TEST(DraftBlockMaskOp, BatchedInt8KRingIsRejected) {
    for (const char* layout : {DraftBlockMask::kLayoutU8ByToken, DraftBlockMask::kLayoutU8ByChannel}) {
        SCOPED_TRACE(layout);
        expect_validation_error(
            [&] {
                DraftBlockMask(P(element::f16, {4, 4, 8}),
                               P(element::u8, {2, 16, 2, 12}),
                               P(element::f16, {2, 4, 8}),
                               P(element::boolean, {2, 2}),
                               I32(2),
                               I32(1),
                               2,
                               2,
                               layout);
            },
            "dim 0 must be 1");
        EXPECT_NO_THROW(DraftBlockMask(P(element::f16, {4, 4, 8}),
                                       P(element::u8, {Dimension::dynamic(), 16, 2, 12}),
                                       P(element::f16, {2, 4, 8}),
                                       P(element::boolean, {2, 2}),
                                       I32(2),
                                       I32(1),
                                       2,
                                       2,
                                       layout));
    }
}

// Form table: one fixed arity; layout/slots/heads attributes are validated at construction.
TEST(DraftBlockMaskOp, FormTableConstructorsAreConsistent) {
    auto q = P(element::f16, PartialShape::dynamic(3));
    auto k = P(element::f16, PartialShape::dynamic(3));
    auto k_cur = P(element::f16, PartialShape::dynamic(3));
    auto mask = P(element::boolean, PartialShape::dynamic(2));
    auto topk = P(element::i64, {1});
    auto valid = P(element::i64, {1});
    EXPECT_NO_THROW(DraftBlockMask(q, k, k_cur, mask, topk, valid, 2, 1));
    EXPECT_NO_THROW(DraftBlockMask(q, k, k_cur, mask, topk, valid, 2, 3, DraftBlockMask::kLayoutUncompressed));
    EXPECT_NO_THROW(DraftBlockMask(q, P(element::u8, PartialShape::dynamic(4)), k_cur, mask, topk, valid, 2, 3,
                                   DraftBlockMask::kLayoutU8ByChannel));
    expect_validation_error(
        [&] {
            DraftBlockMask(q, k, k_cur, mask, topk, valid, 2, 0);
        },
        "num_slots must be positive");
}

// ---------------------------------------------------------------------------------------------------------------
// DraftBlockMask reference evaluation (CPU, f32)
// ---------------------------------------------------------------------------------------------------------------

namespace {

// block_s = 4, D = 4, 2 heads, HW = 2: Nq = 4 query windows, a 4-window ring split into 2 slots and 2 cur windows.
struct DbmEvalCase {
    std::shared_ptr<DraftBlockMask> op;
    ov::TensorVector inputs;  // [q, k_ring, k_cur, local_mask, topk, valid_slots]
};

DbmEvalCase make_dbm_eval_case(int64_t valid_slots) {
    DbmEvalCase c;
    c.op = std::make_shared<DraftBlockMask>(P(element::f32, {4, 4, 4}),
                                            P(element::f32, {4, 4, 4}),
                                            P(element::f32, {2, 4, 4}),
                                            P(element::boolean, {2, 2}),
                                            P(element::i64, {}),
                                            P(element::i64, {}),
                                            2,
                                            2);
    c.inputs = {make_tensor(element::f32, {4, 4, 4}, random_f32(4 * 4 * 4, 31)),
                make_tensor(element::f32, {4, 4, 4}, random_f32(4 * 4 * 4, 32)),
                make_tensor(element::f32, {2, 4, 4}, random_f32(2 * 4 * 4, 33)),
                make_bool_tensor({2, 2}, {1, 1, 1, 1}),
                make_i64_scalar(2),
                make_i64_scalar(valid_slots)};
    return c;
}

}  // namespace

// valid_slots is a runtime value: negative or beyond num_slots is rejected, 0 and num_slots are legal.
TEST(DraftBlockMaskOp, EvaluateValidSlotsRange) {
    for (const int64_t bad : {int64_t{-1}, int64_t{3}}) {
        SCOPED_TRACE("valid_slots = " + std::to_string(bad));
        auto c = make_dbm_eval_case(bad);
        ASSERT_TRUE(c.op->has_evaluate());
        ov::TensorVector outputs{ov::Tensor(element::boolean, ov::Shape{1, 2, 4, 6})};
        EXPECT_THROW(c.op->evaluate(outputs, c.inputs), ov::Exception);
    }
    for (const int64_t good : {int64_t{0}, int64_t{2}}) {
        SCOPED_TRACE("valid_slots = " + std::to_string(good));
        auto c = make_dbm_eval_case(good);
        ov::TensorVector outputs{ov::Tensor(element::boolean, ov::Shape{1, 2, 4, 6})};
        ASSERT_NO_THROW(EXPECT_TRUE(c.op->evaluate(outputs, c.inputs)));
        EXPECT_EQ(outputs[0].get_shape(), (ov::Shape{1, 2, 4, 6}));
        const char* m = outputs[0].data<const char>();
        bool any = false;
        bool ring_selected = false;
        for (size_t row = 0; row < 2 * 4; ++row) {
            for (size_t col = 0; col < 6; ++col) {
                any = any || m[row * 6 + col] != 0;
                ring_selected = ring_selected || (col < 4 && m[row * 6 + col] != 0);
            }
        }
        EXPECT_TRUE(any);
        if (good == 0) {
            // No valid ring slot: no ring window can be selected.
            EXPECT_FALSE(ring_selected);
        }
    }
}

// The mask is computed once: the output batch dim is always 1 and BlockSparseAttention-family ops broadcast it, so it
// is accepted as block_mask of a batch-2 attention at shape-inference level.
TEST(DraftBlockMaskOp, OutputBatchIsOneAndBroadcastsIntoBatchedAttention) {
    const int64_t bs = 128, E = 64;
    auto dbm = std::make_shared<DraftBlockMask>(P(element::f16, {4, bs, 2 * E}),    // Nq = 4
                                                P(element::f16, {4, bs, 2 * E}),    // Nk_ring = 4
                                                P(element::f16, {2, bs, 2 * E}),    // Nk_cur = 2
                                                P(element::boolean, {2, 2}),        // HW = 2
                                                I32(2),
                                                I32(1),
                                                2,
                                                2);
    EXPECT_EQ(dbm->get_output_partial_shape(0), (PartialShape{1, 2, 4, 6}));
    EXPECT_EQ(dbm->get_output_element_type(0), element::boolean);

    const int64_t B = 2;
    std::shared_ptr<DualSourceBlockSparseAttention> attn;
    ASSERT_NO_THROW(attn = std::make_shared<DualSourceBlockSparseAttention>(P(element::f16, {B, 4 * bs, 2, E}),
                                                                             P(element::f16, {B, 4 * bs, 2, E}),
                                                                             P(element::f16, {B, 4 * bs, 2, E}),
                                                                             P(element::f16, {B, 2 * bs, 2, E}),
                                                                             P(element::f16, {B, 2 * bs, 2, E}),
                                                                             dbm,
                                                                             S(),
                                                                             bs,
                                                                             bs));
    EXPECT_EQ(attn->get_output_partial_shape(0), (PartialShape{B, 4 * bs, 2, E}));
    // An explicit mask of batch B != 1 and != B is still rejected by the consumer.
    expect_validation_error(
        [&] {
            DualSourceBlockSparseAttention(P(element::f16, {B + 2, 4 * bs, 2, E}),
                                           P(element::f16, {B + 2, 4 * bs, 2, E}),
                                           P(element::f16, {B + 2, 4 * bs, 2, E}),
                                           P(element::f16, {B + 2, 2 * bs, 2, E}),
                                           P(element::f16, {B + 2, 2 * bs, 2, E}),
                                           P(element::boolean, {B, 2, 4, 6}),
                                           S(),
                                           bs,
                                           bs);
        },
        "block_mask batch dim");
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
    auto topk = P(element::i64, {1});
    auto valid = P(element::i64, {1});
    auto dbm = std::make_shared<DraftBlockMask>(q_win,
                                                k_cache,
                                                k_cur_win,
                                                local_mask,
                                                topk,
                                                valid,
                                                2,
                                                3,
                                                DraftBlockMask::kLayoutU8ByChannel);
    auto q = P(element::f16, {1, -1, 2, 128});
    auto k_cur = P(element::f16, {1, -1, 2, 128});
    auto v_cur = P(element::f16, {1, -1, 2, 128});
    auto scale = S();
    auto wi = P(element::i64, {-1});
    auto bsa = std::make_shared<BlockSparseAttentionWithCacheWrite>(q,
                                                                   k_cache,
                                                                   v_cache,
                                                                   k_cur,
                                                                   v_cur,
                                                                   dbm,
                                                                   scale,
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
                                                           topk,
                                                           valid,
                                                           q,
                                                           k_cur,
                                                           v_cur,
                                                           scale,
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
    EXPECT_EQ(bsa->get_input_size(), BlockSparseAttentionWithCacheWrite::kInputs);
    EXPECT_EQ(bsa->input_value(BlockSparseAttentionWithCacheWrite::WRITE_INDICES).get_element_type(), element::i64);
    EXPECT_EQ(dbm->get_num_slots(), 3);
    EXPECT_EQ(dbm->get_num_heads(), 2);
    EXPECT_EQ(dbm->get_k_ring_layout(), DraftBlockMask::kLayoutU8ByChannel);
    EXPECT_TRUE(dbm->is_k_ring_compressed());
    EXPECT_EQ(dbm->get_input_size(), DraftBlockMask::kInputs);
}

// Read-only dual-source and single-source ops keep their attributes through the IR round trip too.
TEST(FlashVsrOpsIr, RoundTripReadOnlyAttentionOps) {
    ov::Core core;
    core.add_extension(extension_library());
    auto q = P(element::f16, {1, 256, 2, 64});
    auto k = P(element::f16, {1, 256, 2, 64});
    auto v = P(element::f16, {1, 256, 2, 64});
    auto mask1 = P(element::boolean, {1, 2, 2, 2});
    auto scale = S();
    auto single = std::make_shared<BlockSparseAttention>(q, k, v, mask1, scale, 128, 128, false);
    auto mask2 = P(element::boolean, {1, 2, 2, 4});
    auto dual = std::make_shared<DualSourceBlockSparseAttention>(q, k, v, k, v, mask2, scale, 128, 128, true);
    const auto model_in = std::make_shared<ov::Model>(ov::OutputVector{single, dual},
                                                      ov::ParameterVector{q, k, v, mask1, mask2, scale});
    const auto ir = serialize(model_in);
    EXPECT_NE(ir.xml.find("type=\"BlockSparseAttention\" version=\"ve1\""), std::string::npos);
    EXPECT_NE(ir.xml.find("type=\"DualSourceBlockSparseAttention\" version=\"ve1\""), std::string::npos);

    auto model = core.read_model(ir.xml, ir.weights());
    auto single_out = find_op<BlockSparseAttention>(model);
    auto dual_out = find_op<DualSourceBlockSparseAttention>(model);
    ASSERT_NE(single_out, nullptr);
    ASSERT_NE(dual_out, nullptr);
    EXPECT_FALSE(single_out->get_causal());
    EXPECT_EQ(single_out->get_block_size_q(), 128);
    EXPECT_EQ(single_out->get_input_size(), BlockSparseAttention::kInputs);
    EXPECT_TRUE(dual_out->get_causal());
    EXPECT_EQ(dual_out->get_block_size_q(), 128);
    EXPECT_EQ(dual_out->get_block_size_kv(), 128);
    EXPECT_EQ(dual_out->get_input_size(), DualSourceBlockSparseAttention::kInputs);
}

// ---------------------------------------------------------------------------------------------------------------
// Legacy IRs (version "extension") read through LegacyUpgradeOpExtension: one ve1 node per legacy node, same output
// count and order, and saved back as ve1. Forms that cannot be expressed as an XML layer of the new fixed-arity node
// (fewer legacy ports than the new node has inputs, or more) are driven through create_from_legacy() directly.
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

// Rewrites a ve1 layer of an already-serialized IR into the legacy `("BlockSparseAttention"|"DraftBlockMask",
// "extension")` layer the FlashVSR fork exported. Only those two types have a legacy reader
// (`LegacyUpgradeOpExtension`); every other node keeps `ve1`. The new ve1 attributes that the fork never wrote are
// simply absent from the legacy layer (the reader keeps the default).
SerializedModel to_legacy_version(SerializedModel ir, const std::string& ve1_type, const std::string& legacy_type) {
    ir.xml = std::regex_replace(ir.xml,
                                std::regex("type=\"" + ve1_type + "\" version=\"ve1\""),
                                "type=\"" + legacy_type + "\" version=\"extension\"");
    EXPECT_NE(ir.xml.find("type=\"" + legacy_type + "\" version=\"extension\""), std::string::npos);
    return ir;
}

// Read-only attention models. Legacy BlockSparseAttention layers with 5 inputs (single source, scale given) and 7
// inputs (dual source, scale given) are expressed with the ve1 classes that have the same port layout.
std::shared_ptr<ov::Model> make_bsa_model() {
    auto q = P(element::f16, PartialShape::dynamic(4));
    auto k = P(element::f16, PartialShape::dynamic(4));
    auto v = P(element::f16, PartialShape::dynamic(4));
    auto mask = P(element::boolean, PartialShape::dynamic(4));
    auto scale = S();
    auto bsa = std::make_shared<BlockSparseAttention>(q, k, v, mask, scale, 128, 128);
    return std::make_shared<ov::Model>(ov::OutputVector{bsa}, ov::ParameterVector{q, k, v, mask, scale});
}

std::shared_ptr<ov::Model> make_dual_source_model() {
    auto q = P(element::f16, PartialShape::dynamic(4));
    auto kc = P(element::f16, PartialShape::dynamic(4));
    auto vc = P(element::f16, PartialShape::dynamic(4));
    auto kn = P(element::f16, PartialShape::dynamic(4));
    auto vn = P(element::f16, PartialShape::dynamic(4));
    auto mask = P(element::boolean, PartialShape::dynamic(4));
    auto scale = S();
    auto bsa = std::make_shared<DualSourceBlockSparseAttention>(q, kc, vc, kn, vn, mask, scale, 128, 128);
    return std::make_shared<ov::Model>(ov::OutputVector{bsa}, ov::ParameterVector{q, kc, vc, kn, vn, mask, scale});
}

// Cache-write attention (8 inputs: scale + write_indices).
std::shared_ptr<ov::Model> make_bsa_cache_write_model() {
    auto q = P(element::f16, PartialShape::dynamic(4));
    auto kc = P(element::f16, PartialShape::dynamic(4));
    auto vc = P(element::f16, PartialShape::dynamic(4));
    auto kn = P(element::f16, PartialShape::dynamic(4));
    auto vn = P(element::f16, PartialShape::dynamic(4));
    auto mask = P(element::boolean, PartialShape::dynamic(4));
    auto scale = S();
    auto wi = P(element::i64, {-1});
    auto bsa =
        std::make_shared<BlockSparseAttentionWithCacheWrite>(q, kc, vc, kn, vn, mask, scale, wi, 128, 128);
    return std::make_shared<ov::Model>(ov::OutputVector{bsa},
                                       ov::ParameterVector{q, kc, vc, kn, vn, mask, scale, wi});
}

// DraftBlockMask with its fixed 6 inputs [q, k_ring, k_cur, local_mask, topk, valid_slots].
std::shared_ptr<ov::Model> make_dbm_model() {
    auto q = P(element::f16, PartialShape::dynamic(3));
    auto kr = P(element::f16, PartialShape::dynamic(3));
    auto kcur = P(element::f16, PartialShape::dynamic(3));
    auto mask = P(element::boolean, PartialShape::dynamic(2));
    auto topk = P(element::i64, {1});
    auto valid = P(element::i64, {1});
    auto dbm = std::make_shared<DraftBlockMask>(q, kr, kcur, mask, topk, valid, 2, 3);
    return std::make_shared<ov::Model>(ov::OutputVector{dbm}, ov::ParameterVector{q, kr, kcur, mask, topk, valid});
}

// Attribute values of a legacy BlockSparseAttention layer, in the visitor map form of the legacy reader.
ov::AnyMap legacy_bsa_attrs(bool write_to_cache, bool key_cache_by_channel = false) {
    return {{"causal", false},
            {"write_to_cache", write_to_cache},
            {"key_cache_by_channel", key_cache_by_channel},
            {"block_size_q", int64_t{128}},
            {"block_size_kv", int64_t{128}}};
}

ov::OutputVector legacy_bsa_from(const ov::OutputVector& inputs, ov::AnyMap attrs) {
    MapAttributeVisitor visitor{std::move(attrs)};
    return BlockSparseAttention::create_from_legacy(inputs, visitor);
}

// The scale input of an upgraded node, as a scalar Constant value.
float constant_scale_value(const ov::Output<ov::Node>& scale, element::Type expected_type) {
    const auto c = ov::as_type_ptr<ov::op::v0::Constant>(scale.get_node_shared_ptr());
    EXPECT_NE(c, nullptr) << "the scale must be a synthesized Constant";
    if (c == nullptr) {
        return 0.0f;
    }
    EXPECT_EQ(c->get_element_type(), expected_type);
    EXPECT_EQ(c->get_shape(), ov::Shape{});
    return c->cast_vector<float>().at(0);
}

}  // namespace

// Legacy BlockSparseAttention read from a real version="extension" IR: 5 inputs (single source, scale given) become
// ve1::BlockSparseAttention, 7 inputs with a float input 6 (dual source, scale given) become
// ve1::DualSourceBlockSparseAttention.
TEST(FlashVsrOpsIr, LegacyBlockSparseAttentionReadOnly) {
    ov::Core core;
    core.add_extension(extension_library());
    {
        const auto legacy = to_legacy_version(serialize(make_bsa_model()), "BlockSparseAttention", "BlockSparseAttention");
        ASSERT_NO_FATAL_FAILURE(expect_legacy_upgrade(core, legacy.xml, legacy.weights(), "BlockSparseAttention", 5u));
    }
    {
        const auto legacy = to_legacy_version(serialize(make_dual_source_model()),
                                              "DualSourceBlockSparseAttention",
                                              "BlockSparseAttention");
        ASSERT_NO_FATAL_FAILURE(
            expect_legacy_upgrade(core, legacy.xml, legacy.weights(), "DualSourceBlockSparseAttention", 7u));
        auto model = core.read_model(legacy.xml, legacy.weights());
        auto op = find_op<DualSourceBlockSparseAttention>(model);
        ASSERT_NE(op, nullptr);
        EXPECT_EQ(op->get_block_size_q(), 128);
        EXPECT_FALSE(op->get_causal());
    }
}

// Legacy cache-write BlockSparseAttention: the fork selected this form with `write_to_cache="true"` on the SAME
// ("BlockSparseAttention", "extension") layer (here the 8-input form). It must come back as the fixed-arity
// BlockSparseAttentionWithCacheWrite, with no mode attribute to carry in the new IR.
TEST(FlashVsrOpsIr, LegacyBlockSparseAttentionWithCacheWrite) {
    ov::Core core;
    core.add_extension(extension_library());
    auto ir = to_legacy_version(serialize(make_bsa_cache_write_model()),
                                "BlockSparseAttentionWithCacheWrite",
                                "BlockSparseAttention");
    // Inject the legacy mode attribute right after the opening <data of that layer.
    const auto node_pos = ir.xml.find("type=\"BlockSparseAttention\" version=\"extension\"");
    ASSERT_NE(node_pos, std::string::npos);
    const auto data_pos = ir.xml.find("<data ", node_pos);
    ASSERT_NE(data_pos, std::string::npos);
    ir.xml.insert(data_pos + std::strlen("<data "), "write_to_cache=\"true\" ");

    ASSERT_NO_FATAL_FAILURE(
        expect_legacy_upgrade(core, ir.xml, ir.weights(), "BlockSparseAttentionWithCacheWrite", 8u));
    auto model = core.read_model(ir.xml, ir.weights());
    auto op = find_op<BlockSparseAttentionWithCacheWrite>(model);
    ASSERT_NE(op, nullptr);
    EXPECT_EQ(op->input_value(BlockSparseAttentionWithCacheWrite::WRITE_INDICES).get_element_type(), element::i64);
    // `write_to_cache` is the class itself in ve1: the re-serialized IR carries no such attribute.
    const auto resaved = serialize(model);
    EXPECT_EQ(resaved.xml.find("write_to_cache="), std::string::npos);

    // A write-back layer that does not say write_to_cache="true" is inconsistent and must not be read.
    auto inconsistent = to_legacy_version(serialize(make_bsa_cache_write_model()),
                                          "BlockSparseAttentionWithCacheWrite",
                                          "BlockSparseAttention");
    EXPECT_THROW(core.read_model(inconsistent.xml, inconsistent.weights()), ov::Exception);
}

// Legacy forms without a scale: create_from_legacy() synthesizes the scalar Constant 1/sqrt(E) of the query type.
TEST(FlashVsrOpsIr, LegacyBlockSparseAttention4InputSynthesizesScale) {
    for (const auto& [et, E] : {std::pair<element::Type, int64_t>{element::f32, 48},
                                std::pair<element::Type, int64_t>{element::f16, 64}}) {
        SCOPED_TRACE(et.get_type_name());
        auto q = P(et, {1, 128, 2, E});
        auto k = P(et, {1, 128, 2, E});
        auto v = P(et, {1, 128, 2, E});
        auto mask = P(element::boolean, {1, 2, 1, 1});
        const auto outputs = legacy_bsa_from({q, k, v, mask}, legacy_bsa_attrs(false));
        ASSERT_EQ(outputs.size(), 1u);
        auto op = ov::as_type_ptr<BlockSparseAttention>(outputs[0].get_node_shared_ptr());
        ASSERT_NE(op, nullptr);
        EXPECT_STREQ(op->get_type_info().version_id, "ve1");
        ASSERT_EQ(op->get_input_size(), 5u);
        EXPECT_EQ(op->get_block_size_q(), 128);
        EXPECT_EQ(op->input_value(0).get_node_shared_ptr(), q);
        EXPECT_NEAR(constant_scale_value(op->input_value(BlockSparseAttention::SCALE), et),
                    1.0f / std::sqrt(static_cast<float>(E)),
                    1e-3f);
    }
}

// A scale that the legacy IR carries is kept as it is (5 inputs), not replaced by a synthesized one.
TEST(FlashVsrOpsIr, LegacyBlockSparseAttention5InputKeepsScale) {
    auto q = P(element::f16, {1, 128, 2, 64});
    auto k = P(element::f16, {1, 128, 2, 64});
    auto v = P(element::f16, {1, 128, 2, 64});
    auto mask = P(element::boolean, {1, 2, 1, 1});
    auto scale = S();
    const auto outputs = legacy_bsa_from({q, k, v, mask, scale}, legacy_bsa_attrs(false));
    ASSERT_EQ(outputs.size(), 1u);
    auto op = ov::as_type_ptr<BlockSparseAttention>(outputs[0].get_node_shared_ptr());
    ASSERT_NE(op, nullptr);
    EXPECT_EQ(op->input_value(BlockSparseAttention::SCALE).get_node_shared_ptr(), scale);
}

// 6 inputs (dual source, no scale) -> DualSourceBlockSparseAttention with a synthesized scale; 7 inputs with a
// floating-point input 6 -> DualSourceBlockSparseAttention with that scale.
TEST(FlashVsrOpsIr, LegacyBlockSparseAttentionDualSourceForms) {
    const int64_t E = 64;
    auto q = P(element::f16, {1, 128, 2, E});
    auto kc = P(element::f16, {1, 128, 2, E});
    auto vc = P(element::f16, {1, 128, 2, E});
    auto kn = P(element::f16, {1, 128, 2, E});
    auto vn = P(element::f16, {1, 128, 2, E});
    auto mask = P(element::boolean, {1, 2, 1, 2});
    {
        const auto outputs = legacy_bsa_from({q, kc, vc, kn, vn, mask}, legacy_bsa_attrs(false));
        ASSERT_EQ(outputs.size(), 1u);
        auto op = ov::as_type_ptr<DualSourceBlockSparseAttention>(outputs[0].get_node_shared_ptr());
        ASSERT_NE(op, nullptr);
        ASSERT_EQ(op->get_input_size(), 7u);
        EXPECT_NEAR(constant_scale_value(op->input_value(DualSourceBlockSparseAttention::SCALE), element::f16),
                    1.0f / std::sqrt(static_cast<float>(E)),
                    1e-3f);
    }
    {
        auto scale = S();
        const auto outputs = legacy_bsa_from({q, kc, vc, kn, vn, mask, scale}, legacy_bsa_attrs(false));
        ASSERT_EQ(outputs.size(), 1u);
        auto op = ov::as_type_ptr<DualSourceBlockSparseAttention>(outputs[0].get_node_shared_ptr());
        ASSERT_NE(op, nullptr);
        ASSERT_EQ(op->get_input_size(), 7u);
        EXPECT_EQ(op->input_value(DualSourceBlockSparseAttention::SCALE).get_node_shared_ptr(), scale);
    }
}

// 7 inputs whose input 6 is i32/i64: write_indices (no scale) -> BlockSparseAttentionWithCacheWrite with a synthesized
// scale; the legacy write_to_cache attribute must say so. 8 inputs -> BlockSparseAttentionWithCacheWrite as is.
TEST(FlashVsrOpsIr, LegacyBlockSparseAttentionWriteForms) {
    const int64_t E = 64;
    auto q = P(element::f16, {1, 128, 2, E});
    auto kc = P(element::f16, {1, 128, 2, E});
    auto vc = P(element::f16, {1, 128, 2, E});
    auto kn = P(element::f16, {1, 128, 2, E});
    auto vn = P(element::f16, {1, 128, 2, E});
    auto mask = P(element::boolean, {1, 2, 1, 2});
    for (const auto index_type : {element::i32, element::i64}) {
        SCOPED_TRACE(index_type.get_type_name());
        auto wi = P(index_type, {1});
        const auto outputs = legacy_bsa_from({q, kc, vc, kn, vn, mask, wi}, legacy_bsa_attrs(true));
        ASSERT_EQ(outputs.size(), 1u);
        auto op = ov::as_type_ptr<BlockSparseAttentionWithCacheWrite>(outputs[0].get_node_shared_ptr());
        ASSERT_NE(op, nullptr);
        ASSERT_EQ(op->get_input_size(), BlockSparseAttentionWithCacheWrite::kInputs);
        EXPECT_NEAR(constant_scale_value(op->input_value(BlockSparseAttentionWithCacheWrite::SCALE), element::f16),
                    1.0f / std::sqrt(static_cast<float>(E)),
                    1e-3f);
        EXPECT_EQ(op->input_value(BlockSparseAttentionWithCacheWrite::WRITE_INDICES).get_node_shared_ptr(), wi);
        EXPECT_FALSE(op->get_key_cache_by_channel());
    }
    {
        // The legacy key_cache_by_channel attribute is carried over (int8 cache, 7 inputs with write_indices).
        const auto k_last = BlockSparseAttentionWithCacheWrite::get_packed_cache_last_dim(E, true, true);
        const auto v_last = BlockSparseAttentionWithCacheWrite::get_packed_cache_last_dim(E, true, false);
        const auto outputs = legacy_bsa_from({q,
                                              P(element::u8, {1, 128, 2, k_last}),
                                              P(element::u8, {1, 128, 2, v_last}),
                                              kn,
                                              vn,
                                              mask,
                                              P(element::i32, {1})},
                                             legacy_bsa_attrs(true, true));
        auto op = ov::as_type_ptr<BlockSparseAttentionWithCacheWrite>(outputs.at(0).get_node_shared_ptr());
        ASSERT_NE(op, nullptr);
        EXPECT_TRUE(op->get_key_cache_by_channel());
    }
    {
        auto scale = S();
        auto wi = P(element::i64, {1});
        const auto outputs = legacy_bsa_from({q, kc, vc, kn, vn, mask, scale, wi}, legacy_bsa_attrs(true));
        auto op = ov::as_type_ptr<BlockSparseAttentionWithCacheWrite>(outputs.at(0).get_node_shared_ptr());
        ASSERT_NE(op, nullptr);
        EXPECT_EQ(op->input_value(BlockSparseAttentionWithCacheWrite::SCALE).get_node_shared_ptr(), scale);
        EXPECT_EQ(op->input_value(BlockSparseAttentionWithCacheWrite::WRITE_INDICES).get_node_shared_ptr(), wi);
    }
}

// The input count and the legacy write_to_cache attribute must agree; unsupported element types and counts throw.
TEST(FlashVsrOpsIr, LegacyBlockSparseAttentionRejectsInconsistentForms) {
    const int64_t E = 64;
    auto q = P(element::f16, {1, 128, 2, E});
    auto k = P(element::f16, {1, 128, 2, E});
    auto v = P(element::f16, {1, 128, 2, E});
    auto mask = P(element::boolean, {1, 2, 1, 2});
    auto single_mask = P(element::boolean, {1, 2, 1, 1});
    // Write form (i64 input 6) without write_to_cache="true".
    EXPECT_THROW(legacy_bsa_from({q, k, v, k, v, mask, P(element::i64, {1})}, legacy_bsa_attrs(false)), ov::Exception);
    // Read-only form with write_to_cache="true".
    EXPECT_THROW(legacy_bsa_from({q, k, v, single_mask}, legacy_bsa_attrs(true)), ov::Exception);
    EXPECT_THROW(legacy_bsa_from({q, k, v, k, v, mask, S()}, legacy_bsa_attrs(true)), ov::Exception);
    // 7 inputs whose input 6 is neither a floating-point scale nor an integer write_indices.
    EXPECT_THROW(legacy_bsa_from({q, k, v, k, v, mask, P(element::boolean, {1})}, legacy_bsa_attrs(false)),
                 ov::Exception);
    EXPECT_THROW(legacy_bsa_from({q, k, v, k, v, mask, P(element::boolean, {1})}, legacy_bsa_attrs(true)),
                 ov::Exception);
    // Unsupported input counts.
    EXPECT_THROW(legacy_bsa_from({q, k, v}, legacy_bsa_attrs(false)), ov::Exception);
    // A synthesized scale needs a floating-point query of static shape [B, Lq, Hq, E].
    EXPECT_THROW(legacy_bsa_from({P(element::f16, PartialShape::dynamic(4)), k, v, single_mask},
                                 legacy_bsa_attrs(false)),
                 ov::Exception);
}

// Legacy DraftBlockMask read from a real version="extension" IR. The legacy 6-input form is
// [q, k_ring, k_cur, local_mask, seqlen, topk]; the ve1 node has 6 inputs with the legacy `topk` at input 4 and a
// synthesized valid_slots Constant at input 5 (this form does not keep the legacy `seqlen` at all). The XML is obtained
// by renaming the version of a canonical 6-port IR (the legacy `num_heads` attribute is shared; `num_slots` /
// `k_ring_layout` are ignored or derived by the legacy reader), so its 6 `<input><port>` entries map onto the 6 ports of
// the new node.
// The 7-port legacy form (valid_slots form) is read from a real IR too: the upgraded node keeps an ignored 7th input
// (`seqlen`), see the LEGACY WORKAROUND in the op header (LegacyDraftBlockMask7PortXmlIsReadBack below).
TEST(FlashVsrOpsIr, LegacyDraftBlockMask6InputXmlDropsSeqlen) {
    ov::Core core;
    core.add_extension(extension_library());
    const auto legacy = to_legacy_version(serialize(make_dbm_model()), "DraftBlockMask", "DraftBlockMask");
    ASSERT_NO_FATAL_FAILURE(expect_legacy_upgrade(core, legacy.xml, legacy.weights(), "DraftBlockMask", 6u));
    auto model = core.read_model(legacy.xml, legacy.weights());
    auto dbm = find_op<DraftBlockMask>(model);
    ASSERT_NE(dbm, nullptr);
    EXPECT_EQ(dbm->get_num_heads(), 2);
    // The 6-input legacy form has no valid_slots: one slot, fully valid.
    EXPECT_EQ(dbm->get_num_slots(), 1);
    EXPECT_EQ(dbm->get_k_ring_layout(), DraftBlockMask::kLayoutUncompressed);
    const auto valid = ov::as_type_ptr<ov::op::v0::Constant>(
        dbm->input_value(DraftBlockMask::VALID_SLOTS).get_node_shared_ptr());
    ASSERT_NE(valid, nullptr);
    EXPECT_EQ(valid->get_element_type(), element::i32);
    EXPECT_EQ(valid->cast_vector<int64_t>().at(0), 1);
    EXPECT_EQ(dbm->clone_with_new_inputs(dbm->input_values())->get_input_size(), DraftBlockMask::kInputs);
}

// LEGACY WORKAROUND: the real dit.xml legacy layer has 7 ports [q, k_ring, k_cur, local_mask, seqlen, topk,
// valid_slots]. The upgraded ve1 node keeps `seqlen` as an ignored 7th input, so the IR reader can address every XML
// port (`node->input(i)` per <port>; without it the read fails with "node index is out of range"). The upgraded model is
// re-serialized with all 7 ports and read back.
TEST(FlashVsrOpsIr, LegacyDraftBlockMask7PortXmlIsReadBack) {
    ov::Core core;
    core.add_extension(extension_library());
    auto q = P(element::f16, {-1, 128, 1536});
    auto k_ring = P(element::u8, {1, -1, 12, 160});
    auto k_cur = P(element::f16, {-1, 128, 1536});
    auto mask = P(element::u8, {-1, -1});
    auto seqlen = P(element::i64, {1});
    auto topk = P(element::i64, {1});
    auto valid = P(element::i64, {1});
    seqlen->set_friendly_name("seqlen");
    topk->set_friendly_name("topk");
    valid->set_friendly_name("valid_slots");
    auto dbm = std::make_shared<DraftBlockMask>(q, k_ring, k_cur, mask, topk, valid, 12, 3,
                                                DraftBlockMask::kLayoutU8ByChannel);
    auto model_in = std::make_shared<ov::Model>(ov::OutputVector{dbm},
                                                ov::ParameterVector{q, k_ring, k_cur, mask, seqlen, topk, valid});
    auto legacy = to_legacy_version(serialize(model_in), "DraftBlockMask", "DraftBlockMask");

    // The serialized ve1 layer has the 6 ports [q, k_ring, k_cur, local_mask, topk, valid_slots]; the unused `seqlen` is
    // parameter layer 4. Both edits below replace one whole block, so no offset has to survive an insertion.
    const auto k_layer = legacy.xml.find("type=\"DraftBlockMask\" version=\"extension\"");
    ASSERT_NE(k_layer, std::string::npos);
    // 0. The legacy layer carried `key_cache_by_channel` instead of `k_ring_layout`; the ve1 attribute is dropped by the
    //    reader anyway, so it is replaced here by the legacy one (which is what selects u8_by_channel below).
    auto data_end = legacy.xml.find("/>", legacy.xml.find("<data", k_layer));
    ASSERT_NE(data_end, std::string::npos);
    legacy.xml.insert(data_end, " key_cache_by_channel=\"true\"");
    // 1. The ports from local_mask (3) on: [seqlen, topk, valid_slots] join them as 4, 5, 6.
    const auto k_port3 = legacy.xml.find("<port id=\"3\"", legacy.xml.find("<input>", k_layer));
    const auto k_input_end = legacy.xml.find("</input>", k_port3);
    ASSERT_LT(k_port3, k_input_end);
    legacy.xml.replace(k_port3,
                       k_input_end - k_port3,
                       "<port id=\"3\" precision=\"U8\">\n\t\t\t\t\t<dim>-1</dim>\n\t\t\t\t\t<dim>-1</dim>\n\t\t\t\t</port>"
                       "\n\t\t\t\t<port id=\"4\" precision=\"I64\">\n\t\t\t\t\t<dim>1</dim>\n\t\t\t\t</port>"
                       "\n\t\t\t\t<port id=\"5\" precision=\"I64\">\n\t\t\t\t\t<dim>1</dim>\n\t\t\t\t</port>"
                       "\n\t\t\t\t<port id=\"6\" precision=\"I64\">\n\t\t\t\t\t<dim>1</dim>\n\t\t\t\t</port>");
    // 2. The edges into the layer, in the legacy port order: [q, k_ring, k_cur, local_mask, seqlen, topk, valid_slots]
    //    = layers [0, 1, 2, 3, 4, 5, 6] (local_mask is parameter layer 3, `seqlen` layer 4).
    const auto k_edges = legacy.xml.find("<edges>");
    ASSERT_NE(k_edges, std::string::npos);
    const auto k_edges_end = legacy.xml.find("</edges>", k_edges);
    ASSERT_NE(k_edges_end, std::string::npos);
    std::string edges;
    for (const auto& [from_layer, to_port] :
         {std::pair<const char*, int>{"0", 0}, {"1", 1}, {"2", 2}, {"3", 3}, {"4", 4}, {"5", 5}, {"6", 6}}) {
        edges += std::string("\n\t\t<edge from-layer=\"") + from_layer + "\" from-port=\"0\" to-layer=\"7\" to-port=\"" +
                 std::to_string(to_port) + "\" />";
    }
    // The edges out of the layer (into Result) are kept verbatim.
    for (auto it = legacy.xml.find("<edge from-layer=\"7\"", k_edges); it < k_edges_end;
         it = legacy.xml.find("<edge from-layer=\"7\"", it + 1)) {
        const auto close = legacy.xml.find("/>", it);
        edges += "\n\t\t" + legacy.xml.substr(it, close + 2 - it);
    }
    legacy.xml.replace(k_edges, k_edges_end - k_edges + std::strlen("</edges>"), "<edges>" + edges + "\n\t</edges>");

    ASSERT_NO_FATAL_FAILURE(expect_legacy_upgrade(core, legacy.xml, legacy.weights(), "DraftBlockMask", 7u));

    auto model = core.read_model(legacy.xml, legacy.weights());
    auto upgraded = find_op<DraftBlockMask>(model);
    ASSERT_NE(upgraded, nullptr);
    // The canonical indices are kept: topk / valid_slots are what the legacy 6th / 7th ports feed, and input 6 is the
    // ignored `seqlen` the upgrade carries for the reader.
    EXPECT_EQ(upgraded->get_input_size(), DraftBlockMask::kLegacyInputs);
    const auto source = [&](size_t i) {
        return upgraded->input_value(i).get_node()->get_friendly_name();
    };
    EXPECT_EQ(source(DraftBlockMask::TOPK), "topk");
    EXPECT_EQ(source(DraftBlockMask::VALID_SLOTS), "valid_slots");
    EXPECT_EQ(source(DraftBlockMask::kLegacyInputs - 1), "seqlen");
    EXPECT_EQ(upgraded->get_num_heads(), 12);
    EXPECT_EQ(upgraded->get_num_slots(), 3);
    EXPECT_EQ(upgraded->get_k_ring_layout(), DraftBlockMask::kLayoutU8ByChannel);
    EXPECT_FALSE(upgraded->has_evaluate());

    // The upgraded model re-serializes the 7-port node and reads it back as itself.
    const auto resaved = serialize(model);
    auto replayed = find_op<DraftBlockMask>(core.read_model(resaved.xml, resaved.weights()));
    ASSERT_NE(replayed, nullptr);
    EXPECT_EQ(replayed->get_input_size(), DraftBlockMask::kLegacyInputs);
    EXPECT_EQ(replayed->get_k_ring_layout(), DraftBlockMask::kLayoutU8ByChannel);
}
namespace {

ov::OutputVector legacy_dbm_from(const ov::OutputVector& inputs, bool key_cache_by_channel = false, int64_t topk = 3) {
    MapAttributeVisitor visitor{{{"num_heads", int64_t{2}},
                                 {"seqlen", int64_t{-1}},
                                 {"topk", topk},
                                 {"batch_size", int64_t{1}},
                                 {"num_slots", int64_t{3}},
                                 {"key_cache_by_channel", key_cache_by_channel}}};
    return DraftBlockMask::create_from_legacy(inputs, visitor);
}

}  // namespace

// Legacy 6-input form (runtime seqlen + topk): topk is kept, valid_slots is synthesized as Constant(i32 1) with a single
// slot; this form does not keep the `seqlen` input at all (only the 7-input form does, see kLegacyInputs).
TEST(FlashVsrOpsIr, LegacyDraftBlockMask6InputDropsSeqlen) {
    auto q = P(element::f16, PartialShape::dynamic(3));
    auto kr = P(element::f16, PartialShape::dynamic(3));
    auto kcur = P(element::f16, PartialShape::dynamic(3));
    auto mask = P(element::boolean, PartialShape::dynamic(2));
    auto seqlen_param = P(element::i64, {1});
    auto topk_param = P(element::i64, {1});
    const auto outputs = legacy_dbm_from({q, kr, kcur, mask, seqlen_param, topk_param});
    ASSERT_EQ(outputs.size(), 1u) << "one node per legacy node, same output count";
    auto dbm = ov::as_type_ptr<DraftBlockMask>(outputs.at(0).get_node_shared_ptr());
    ASSERT_NE(dbm, nullptr);
    EXPECT_STREQ(dbm->get_type_info().version_id, "ve1");
    ASSERT_EQ(dbm->get_input_size(), DraftBlockMask::kInputs);
    EXPECT_EQ(dbm->input_value(DraftBlockMask::Q_WINDOWS).get_node_shared_ptr(), q);
    EXPECT_EQ(dbm->input_value(DraftBlockMask::K_RING).get_node_shared_ptr(), kr);
    EXPECT_EQ(dbm->input_value(DraftBlockMask::K_CUR).get_node_shared_ptr(), kcur);
    EXPECT_EQ(dbm->input_value(DraftBlockMask::LOCAL_MASK).get_node_shared_ptr(), mask);
    // The old topk (input 5) moves to input 4; the seqlen parameter is not consumed (only the 7-input form keeps it).
    EXPECT_EQ(dbm->input_value(DraftBlockMask::TOPK).get_node_shared_ptr(), topk_param);
    EXPECT_TRUE(seqlen_param->output(0).get_target_inputs().empty());
    const auto valid = ov::as_type_ptr<ov::op::v0::Constant>(
        dbm->input_value(DraftBlockMask::VALID_SLOTS).get_node_shared_ptr());
    ASSERT_NE(valid, nullptr);
    EXPECT_EQ(valid->get_element_type(), element::i32);
    EXPECT_EQ(valid->cast_vector<int64_t>().at(0), 1);
    EXPECT_EQ(dbm->get_num_slots(), 1);
    EXPECT_EQ(dbm->get_num_heads(), 2);
    EXPECT_EQ(dbm->get_k_ring_layout(), DraftBlockMask::kLayoutUncompressed);
    EXPECT_EQ(dbm->get_output_size(), 1u);
    // LEGACY WORKAROUND: only the 7-input form keeps the extra input; a 6-input legacy form still upgrades to 6.
    EXPECT_EQ(dbm->get_input_size(), 6u);
}

// Legacy 4-input form (attribute topk): topk becomes an i32 Constant, valid_slots the Constant 1 (num_slots = 1).
TEST(FlashVsrOpsIr, LegacyDraftBlockMask4InputSynthesizesTopk) {
    auto q = P(element::f16, {4, 128, 4});
    auto kr = P(element::f16, {2, 128, 4});
    auto kcur = P(element::f16, {2, 128, 4});
    auto mask = P(element::boolean, {2, 2});
    const auto outputs = legacy_dbm_from({q, kr, kcur, mask}, false, 3);
    auto dbm = ov::as_type_ptr<DraftBlockMask>(outputs.at(0).get_node_shared_ptr());
    ASSERT_NE(dbm, nullptr);
    ASSERT_EQ(dbm->get_input_size(), DraftBlockMask::kInputs);
    const auto topk = ov::as_type_ptr<ov::op::v0::Constant>(dbm->input_value(DraftBlockMask::TOPK).get_node_shared_ptr());
    ASSERT_NE(topk, nullptr);
    EXPECT_EQ(topk->get_element_type(), element::i32);
    EXPECT_EQ(topk->cast_vector<int64_t>().at(0), 3);
    const auto valid = ov::as_type_ptr<ov::op::v0::Constant>(
        dbm->input_value(DraftBlockMask::VALID_SLOTS).get_node_shared_ptr());
    ASSERT_NE(valid, nullptr);
    EXPECT_EQ(valid->cast_vector<int64_t>().at(0), 1);
    EXPECT_EQ(dbm->get_num_slots(), 1);
    EXPECT_EQ(dbm->get_output_partial_shape(0), (PartialShape{1, 2, 4, 4}));
}

// Legacy 7-input form keeps its valid_slots input and its num_slots attribute; the layout follows the ring dtype
// (u8 -> by_channel when the legacy key_cache_by_channel attribute is set, by_token otherwise).
TEST(FlashVsrOpsIr, LegacyDraftBlockMask7InputKeepsValidSlotsAndLayout) {
    auto q = P(element::f16, PartialShape::dynamic(3));
    auto kcur = P(element::f16, PartialShape::dynamic(3));
    auto mask = P(element::boolean, PartialShape::dynamic(2));
    auto seqlen_param = P(element::i64, {1});
    auto topk_param = P(element::i64, {1});
    auto valid_param = P(element::i64, {1});
    {
        auto kr = P(element::f16, PartialShape::dynamic(3));
        const auto outputs = legacy_dbm_from({q, kr, kcur, mask, seqlen_param, topk_param, valid_param});
        auto dbm = ov::as_type_ptr<DraftBlockMask>(outputs.at(0).get_node_shared_ptr());
        ASSERT_NE(dbm, nullptr);
        // LEGACY WORKAROUND: the 7-input form keeps `seqlen` as an ignored 7th input (kLegacyInputs).
        ASSERT_EQ(dbm->get_input_size(), DraftBlockMask::kLegacyInputs);
        EXPECT_EQ(dbm->input_value(DraftBlockMask::TOPK).get_node_shared_ptr(), topk_param);
        EXPECT_EQ(dbm->input_value(DraftBlockMask::VALID_SLOTS).get_node_shared_ptr(), valid_param);
        EXPECT_EQ(dbm->input_value(6).get_node_shared_ptr(), seqlen_param);
        EXPECT_EQ(dbm->get_num_slots(), 3);
        EXPECT_EQ(dbm->get_k_ring_layout(), DraftBlockMask::kLayoutUncompressed);
    }
    for (const bool by_channel : {false, true}) {
        SCOPED_TRACE(by_channel ? "by_channel" : "by_token");
        auto kr = P(element::u8, {1, 1536, 2, 160});
        const auto outputs =
            legacy_dbm_from({q, kr, kcur, mask, seqlen_param, topk_param, valid_param}, by_channel);
        auto dbm = ov::as_type_ptr<DraftBlockMask>(outputs.at(0).get_node_shared_ptr());
        ASSERT_NE(dbm, nullptr);
        EXPECT_EQ(dbm->get_k_ring_layout(),
                  by_channel ? DraftBlockMask::kLayoutU8ByChannel : DraftBlockMask::kLayoutU8ByToken);
        EXPECT_TRUE(dbm->is_k_ring_compressed());
    }
}

// TEMPORARY single-source 5-input form [q, k, local_mask, seqlen, topk]: k becomes k_cur behind an empty ring.
TEST(FlashVsrOpsIr, LegacyDraftBlockMask5InputMapsToAnEmptyRing) {
    // Dynamic window counts and HW, as in the exported DiT.
    auto q = P(element::f32, {-1, 4, 4});
    auto k = P(element::f32, {-1, 4, 4});
    auto mask = P(element::boolean, {-1, -1});
    auto seqlen = P(element::i64, {1});
    auto topk = P(element::i64, {1});
    const auto outputs = legacy_dbm_from({q, k, mask, seqlen, topk});

    ASSERT_EQ(outputs.size(), 1u);
    auto dbm = ov::as_type_ptr<DraftBlockMask>(outputs.at(0).get_node_shared_ptr());
    ASSERT_NE(dbm, nullptr);
    EXPECT_EQ(dbm->input_value(DraftBlockMask::K_CUR).get_node_shared_ptr(), k);
    EXPECT_EQ(dbm->input_value(DraftBlockMask::LOCAL_MASK).get_node_shared_ptr(), mask);
    EXPECT_EQ(dbm->input_value(DraftBlockMask::TOPK).get_node_shared_ptr(), topk);
    EXPECT_TRUE(seqlen->output(0).get_target_inputs().empty());
    EXPECT_EQ(dbm->input_value(DraftBlockMask::K_RING).get_partial_shape(), (PartialShape{0, 4, 4}));
    EXPECT_EQ(dbm->get_num_slots(), 1);
    EXPECT_EQ(dbm->get_output_partial_shape(0), (PartialShape{1, 2, -1, -1}));

    // evaluate_op() needs a static output shape, so the output tensor starts empty here.
    ov::TensorVector out{ov::Tensor(element::boolean, ov::Shape{0})};
    ASSERT_TRUE(dbm->evaluate(out,
                              {make_tensor(element::f32, {4, 4, 4}, random_f32(64, 41)),
                               ov::Tensor(element::f32, {0, 4, 4}),
                               make_tensor(element::f32, {2, 4, 4}, random_f32(32, 42)),
                               make_bool_tensor({2, 2}, {1, 1, 1, 1}),
                               make_i64_scalar(1),
                               make_i64_scalar(1)}));
    EXPECT_EQ(out[0].get_shape(), (ov::Shape{1, 2, 4, 2}));

    // The empty ring Constant must survive serialization.
    const auto resaved = serialize(std::make_shared<ov::Model>(outputs, ov::ParameterVector{q, k, mask, seqlen, topk}));
    ov::Core core;
    core.add_extension(extension_library());
    auto replayed = find_op<DraftBlockMask>(core.read_model(resaved.xml, resaved.weights()));
    ASSERT_NE(replayed, nullptr);
    EXPECT_EQ(replayed->input_value(DraftBlockMask::K_RING).get_partial_shape(), (PartialShape{0, 4, 4}));
}

// Only the dual-source forms (4, 6, 7 inputs) and the bridged 5-input form are readable.
TEST(FlashVsrOpsIr, LegacyDraftBlockMaskSingleSourceFormsAreRejected) {
    auto q = P(element::f16, PartialShape::dynamic(3));
    auto k = P(element::f16, PartialShape::dynamic(3));
    auto mask = P(element::boolean, PartialShape::dynamic(2));
    // 3: [q, k, local_mask]
    EXPECT_THROW(legacy_dbm_from({q, k, mask}), ov::Exception);
    // 5: the empty ring needs static block_s and D.
    EXPECT_THROW(legacy_dbm_from({q, k, mask, P(element::i64, {1}), P(element::i64, {1})}), ov::Exception);
}

// ---------------------------------------------------------------------------------------------------------------
// Fixed-arity IRs: every ve1 op reads back as itself and an IR with a wrong attribute value is rejected on read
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

TEST(FlashVsrOpsIr, FixedArityIrsStillRead) {
    ov::Core core;
    core.add_extension(extension_library());
    for (const auto& model : {make_bsa_model(), make_dual_source_model(), make_bsa_cache_write_model(), make_dbm_model()}) {
        const auto ir = serialize(model);
        EXPECT_NO_THROW(core.read_model(ir.xml, ir.weights()));
    }
}

// The new DraftBlockMask attributes are validated on read: an unknown k_ring_layout and a non-positive num_slots are
// inconsistent IRs.
TEST(FlashVsrOpsIr, DraftBlockMaskRejectsInvalidAttributesOnRead) {
    {
        auto ir = serialize(make_dbm_model());
        ASSERT_NO_FATAL_FAILURE(set_attribute(ir.xml, "k_ring_layout", "uncompressed", "u8_per_token"));
        expect_read_rejected(ir.xml, ir.weights());
    }
    {
        auto ir = serialize(make_dbm_model());
        ASSERT_NO_FATAL_FAILURE(set_attribute(ir.xml, "num_slots", "3", "0"));
        expect_read_rejected(ir.xml, ir.weights());
    }
}

// ---------------------------------------------------------------------------------------------------------------
// OpenVINO internal ops of FlashVSR IRs (RMS / RoPE, type version "ie_internal_opset"): the extension library registers
// them (until host-side GPU / IR-frontend read support for ie_internal_opset lands), so a GPU-only Core can read such an IR.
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
    config.cos_sin_ndims = 4;
    auto rope = std::make_shared<RoPE>(ov::OutputVector{rms, cos, sin}, config);
    return std::make_shared<ov::Model>(ov::OutputVector{rope}, ov::ParameterVector{x, gamma, cos, sin});
}

void expect_internal_ops_read(ov::Core& core, const SerializedModel& ir) {
    std::shared_ptr<ov::Model> model;
    ASSERT_NO_THROW(model = core.read_model(ir.xml, ir.weights()));
    ASSERT_NE(find_op<ov::op::internal::RMS>(model), nullptr);
    auto rope = find_op<ov::op::internal::RoPE>(model);
    ASSERT_NE(rope, nullptr);
    EXPECT_EQ(rope->get_config().rotary_ndims, 8u);
    EXPECT_EQ(rope->get_config().cos_sin_ndims, 4u);
}

}  // namespace

TEST(FlashVsrOpsIr, InternalOpsAreRegisteredByTheLibrary) {
    const auto ir = serialize(make_internal_ops_model());
    EXPECT_NE(ir.xml.find("version=\"ie_internal_opset\""), std::string::npos);

    {
        // A fresh Core without any plugin or extension cannot read ie_internal_opset.
        ov::Core core;
        EXPECT_THROW(core.read_model(ir.xml, ir.weights()), ov::Exception);
    }
    {
        // The extension library registers RMS / RoPE, so a GPU-only read_model of a FlashVSR IR succeeds without
        // pre-loading the CPU plugin.
        ov::Core core;
        core.add_extension(extension_library());
        expect_internal_ops_read(core, ir);
    }
}

// Registering RMS / RoPE in the Core as well is harmless; the order relative to the extension library is irrelevant.
TEST(FlashVsrOpsIr, InternalOpsReadWithOwnRegistration) {
    const auto ir = serialize(make_internal_ops_model());
    for (const bool own_first : {false, true}) {
        ov::Core core;
        const auto add_internal_ops = [&] {
            core.add_extension(std::make_shared<ov::OpExtension<ov::op::internal::RMS>>());
            core.add_extension(std::make_shared<ov::OpExtension<ov::op::internal::RoPE>>());
        };
        if (own_first) {
            add_internal_ops();
        }
        core.add_extension(extension_library());
        if (!own_first) {
            add_internal_ops();
        }
        expect_internal_ops_read(core, ir);
    }
}

TEST(FlashVsrOpsIr, InternalRoPECosSinNdimsGpuRoundTripParity) {
    ov::Core core;
    bool has_gpu = false;
    for (const auto& d : core.get_available_devices()) {
        has_gpu |= d.rfind("GPU", 0) == 0;
    }
    if (!has_gpu) {
        GTEST_SKIP() << "No GPU device available";
    }
    core.add_extension(extension_library());

    auto direct_model = make_internal_ops_model();
    const auto ir = serialize(direct_model);
    auto reloaded_model = core.read_model(ir.xml, ir.weights());
    auto rope = find_op<ov::op::internal::RoPE>(reloaded_model);
    ASSERT_NE(rope, nullptr);
    EXPECT_EQ(rope->get_config().cos_sin_ndims, 4u);

    auto run = [&](const std::shared_ptr<ov::Model>& model) {
        auto compiled = core.compile_model(model, "GPU");
        auto req = compiled.create_infer_request();
        ov::Tensor x(element::f32, {1, 4, 2, 8});
        ov::Tensor gamma(element::f32, {8});
        ov::Tensor cos_t(element::f32, {1, 1, 4, 4});
        ov::Tensor sin_t(element::f32, {1, 1, 4, 4});
        auto fill = [](ov::Tensor& t, float base, float step) {
            auto* p = t.data<float>();
            for (size_t i = 0; i < t.get_size(); ++i) {
                p[i] = base + step * static_cast<float>(i % 13);
            }
        };
        fill(x, -0.5f, 0.1f);
        fill(gamma, 0.8f, 0.05f);
        fill(cos_t, 0.5f, 0.03f);
        fill(sin_t, -0.4f, 0.04f);
        req.set_input_tensor(0, x);
        req.set_input_tensor(1, gamma);
        req.set_input_tensor(2, cos_t);
        req.set_input_tensor(3, sin_t);
        req.infer();
        const auto out = req.get_output_tensor(0);
        return std::vector<float>(out.data<const float>(), out.data<const float>() + out.get_size());
    };

    const auto ref = run(direct_model);
    const auto got = run(reloaded_model);
    ASSERT_EQ(ref.size(), got.size());
    for (size_t i = 0; i < ref.size(); ++i) {
        EXPECT_NEAR(got[i], ref[i], 1e-4f) << "mismatch at index " << i;
    }
}
