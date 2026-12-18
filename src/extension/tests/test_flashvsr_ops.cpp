// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// L1: ve1::BlockSparseAttention / ve1::DraftBlockMask shape inference, attribute IR round trip and the read-only
// "extension" alias used by IRs exported with the FlashVSR fork. No device required.

#include <gtest/gtest.h>

#include <regex>

#include "openvino/core/except.hpp"
#include "openvino/core/op_extension.hpp"
#include "openvino/extension/dev/ops/ve1/block_sparse_attention.hpp"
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
TEST(BlockSparseAttentionOp, MultiSourceInt8WriteBack) {
    const int64_t E = 128;
    const auto k_last = BlockSparseAttention::get_packed_cache_last_dim(E, true, true);
    const auto v_last = BlockSparseAttention::get_packed_cache_last_dim(E, true, false);
    EXPECT_EQ(k_last, 160);
    EXPECT_EQ(v_last, 132);
    auto op = std::make_shared<BlockSparseAttention>(P(element::f16, {1, -1, 12, E}),
                                                     P(element::u8, {1, -1, 12, k_last}),
                                                     P(element::u8, {1, -1, 12, v_last}),
                                                     P(element::f16, {1, -1, 12, E}),
                                                     P(element::f16, {1, -1, 12, E}),
                                                     P(element::boolean, {1, 12, -1, -1}),
                                                     P(element::i64, {-1}),
                                                     128,
                                                     128,
                                                     false,
                                                     true,
                                                     true);
    EXPECT_TRUE(op->is_multisource());
    EXPECT_TRUE(op->get_write_to_cache());
    EXPECT_EQ(op->get_output_partial_shape(0), (PartialShape{1, -1, 12, E}));
    // 7 inputs are ambiguous by count alone: clone must keep the write-back form.
    auto cloned = ov::as_type_ptr<BlockSparseAttention>(op->clone_with_new_inputs(op->input_values()));
    ASSERT_NE(cloned, nullptr);
    EXPECT_TRUE(cloned->get_write_to_cache());
    EXPECT_TRUE(cloned->get_key_cache_by_channel());
}

// evaluate() never writes the cache: the write-back form must not claim a reference implementation, even with
// a floating point cache, otherwise a reference execution would silently leave the cache stale.
TEST(BlockSparseAttentionOp, WriteBackHasNoEvaluate) {
    const int64_t E = 64;
    auto make = [&](bool write) -> std::shared_ptr<BlockSparseAttention> {
        auto q = P(element::f16, {1, 128, 2, E});
        auto kc = P(element::f16, {1, 128, 2, E});
        auto vc = P(element::f16, {1, 128, 2, E});
        auto kn = P(element::f16, {1, 128, 2, E});
        auto vn = P(element::f16, {1, 128, 2, E});
        auto mask = P(element::boolean, {1, 2, 1, 2});
        if (write) {
            return std::make_shared<
                BlockSparseAttention>(q, kc, vc, kn, vn, mask, P(element::i32, {1}), 128, 128, false, true, false);
        }
        return std::make_shared<BlockSparseAttention>(q, kc, vc, kn, vn, mask, 128, 128);
    };
    EXPECT_TRUE(make(false)->has_evaluate());
    EXPECT_FALSE(make(true)->has_evaluate());
}

// Form table: write_to_cache=false allows 4/5/6/7 inputs, write_to_cache=true allows 7/8 inputs
// (docs/ops/block_sparse_attention.md).
TEST(BlockSparseAttentionOp, FormTableLegalForms) {
    const int64_t E = 64;
    auto q = P(element::f16, {1, 128, 2, E});
    auto kc = P(element::f16, {1, 128, 2, E});
    auto vc = P(element::f16, {1, 128, 2, E});
    auto kn = P(element::f16, {1, 128, 2, E});
    auto vn = P(element::f16, {1, 128, 2, E});
    auto mask = P(element::boolean, {1, 2, 1, 2});
    auto scale = P(element::f16, {});
    auto write_indices = P(element::i64, {1});
    // 7 inputs without write_to_cache: dual-source + scale.
    EXPECT_NO_THROW(BlockSparseAttention(q, kc, vc, kn, vn, mask, scale, 128, 128));
    // 7 inputs with write_to_cache: dual-source + write_indices (no scale).
    EXPECT_NO_THROW(BlockSparseAttention(q, kc, vc, kn, vn, mask, write_indices, 128, 128, false, true, false));
    // 8 inputs with write_to_cache: dual-source + scale + write_indices.
    EXPECT_NO_THROW(BlockSparseAttention(q, kc, vc, kn, vn, mask, scale, write_indices, 128, 128, false, true, false));
}

// The public 8-input constructor accepts write_to_cache=false: the two extra inputs (here floating point, like the
// scale) used to pass validation and were silently ignored.
TEST(BlockSparseAttentionOp, EightInputsWithoutWriteToCacheAreRejected) {
    const int64_t E = 64;
    auto q = P(element::f16, {1, 128, 2, E});
    auto kc = P(element::f16, {1, 128, 2, E});
    auto vc = P(element::f16, {1, 128, 2, E});
    auto kn = P(element::f16, {1, 128, 2, E});
    auto vn = P(element::f16, {1, 128, 2, E});
    auto mask = P(element::boolean, {1, 2, 1, 2});
    expect_validation_error(
        [&] {
            BlockSparseAttention(q,
                                 kc,
                                 vc,
                                 kn,
                                 vn,
                                 mask,
                                 P(element::f16, {}),
                                 P(element::f16, {1}),
                                 128,
                                 128,
                                 false,
                                 false,
                                 false);
        },
        "unsupported combination of 8 inputs and write_to_cache=false");
}

// int8 key_cache/value_cache is only defined for the write-back form (the GPU provider rejects it otherwise).
TEST(BlockSparseAttentionOp, Int8CacheWithoutWriteToCacheIsRejected) {
    const int64_t E = 64;
    const auto k_last = BlockSparseAttention::get_packed_cache_last_dim(E, true, false);
    expect_validation_error(
        [&] {
            BlockSparseAttention(P(element::f16, {1, 128, 2, E}),
                                 P(element::u8, {1, 128, 2, k_last}),
                                 P(element::u8, {1, 128, 2, k_last}),
                                 P(element::f16, {1, 128, 2, E}),
                                 P(element::f16, {1, 128, 2, E}),
                                 P(element::boolean, {1, 2, 1, 2}),
                                 128,
                                 128);
        },
        "only supported together with write_to_cache");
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

TEST(DraftBlockMaskOp, RuntimeSeqlenTopk) {
    auto op = std::make_shared<DraftBlockMask>(P(element::f16, PartialShape::dynamic(3)),
                                               P(element::f16, PartialShape::dynamic(3)),
                                               P(element::boolean, PartialShape::dynamic(2)),
                                               P(element::i64, PartialShape::dynamic()),
                                               P(element::i64, PartialShape::dynamic()),
                                               2);
    EXPECT_EQ(op->get_output_partial_shape(0), (PartialShape{1, 2, Dimension::dynamic(), Dimension::dynamic()}));
    EXPECT_EQ(op->get_seqlen(), -1);
    EXPECT_EQ(op->get_topk(), -1);
    EXPECT_EQ(op->clone_with_new_inputs(op->input_values())->get_input_size(), 5u);
}

TEST(DraftBlockMaskOp, ValidationErrors) {
    expect_validation_error(
        [] {
            DraftBlockMask(P(element::f16, {Dimension::dynamic(), 128, 5}),
                           P(element::f16, {Dimension::dynamic(), 128, 5}),
                           P(element::boolean, PartialShape::dynamic(2)),
                           P(element::i64, {1}),
                           P(element::i64, {1}),
                           2);
        },
        "must be divisible by num_heads");
    expect_validation_error(
        [] {
            DraftBlockMask(P(element::f16, PartialShape::dynamic(3)),
                           P(element::f16, PartialShape::dynamic(3)),
                           P(element::boolean, PartialShape::dynamic(2)),
                           P(element::f32, {1}),
                           P(element::i64, {1}),
                           2);
        },
        "i32 or i64 seqlen/topk");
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
    EXPECT_TRUE(op->has_valid_slots());
    EXPECT_EQ(op->get_output_partial_shape(0), (PartialShape{1, 12, -1, -1}));
    auto cloned = ov::as_type_ptr<DraftBlockMask>(op->clone_with_new_inputs(op->input_values()));
    ASSERT_NE(cloned, nullptr);
    EXPECT_EQ(cloned->get_num_slots(), 3);
    EXPECT_TRUE(cloned->get_key_cache_by_channel());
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
    // 5/6 inputs: runtime seqlen/topk (attributes are -1 by construction).
    EXPECT_NO_THROW(DraftBlockMask(q, k, mask, seqlen, topk, 2));
    EXPECT_NO_THROW(DraftBlockMask(q, k, k_cur, mask, seqlen, topk, 2, 1, false));
    // 7 inputs: runtime seqlen/topk plus valid_slots, num_slots must be positive.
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
    auto bsa =
        std::make_shared<BlockSparseAttention>(q, k_cache, v_cache, k_cur, v_cur, dbm, wi, 128, 128, false, true, true);
    return std::make_shared<ov::Model>(
        ov::OutputVector{bsa},
        ov::ParameterVector{q_win, k_cache, v_cache, k_cur_win, local_mask, seqlen, topk, valid, q, k_cur, v_cur, wi});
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
    EXPECT_NE(ir.xml.find("type=\"BlockSparseAttention\" version=\"ve1\""), std::string::npos);
    EXPECT_NE(ir.xml.find("type=\"DraftBlockMask\" version=\"ve1\""), std::string::npos);

    auto model = core.read_model(ir.xml, ir.weights());
    auto bsa = find_op<BlockSparseAttention>(model);
    auto dbm = find_op<DraftBlockMask>(model);
    ASSERT_NE(bsa, nullptr);
    ASSERT_NE(dbm, nullptr);
    EXPECT_TRUE(bsa->get_write_to_cache());
    EXPECT_TRUE(bsa->get_key_cache_by_channel());
    EXPECT_EQ(bsa->get_block_size_q(), 128);
    EXPECT_EQ(bsa->get_input_size(), 7u);
    EXPECT_EQ(dbm->get_num_slots(), 3);
    EXPECT_EQ(dbm->get_num_heads(), 2);
    EXPECT_TRUE(dbm->get_key_cache_by_channel());
    EXPECT_TRUE(dbm->has_valid_slots());
}

// IRs exported by the FlashVSR fork carry version="extension": they are read as ve1 and saved back as ve1.
TEST(FlashVsrOpsIr, LegacyExtensionVersionAlias) {
    ov::Core core;
    core.add_extension(extension_library());
    auto ir = serialize(make_flashvsr_like_model());
    ir.xml = std::regex_replace(ir.xml, std::regex("version=\"ve1\""), "version=\"extension\"");
    ASSERT_EQ(ir.xml.find("version=\"ve1\""), std::string::npos);

    auto model = core.read_model(ir.xml, ir.weights());
    ASSERT_NE(find_op<BlockSparseAttention>(model), nullptr);
    ASSERT_NE(find_op<DraftBlockMask>(model), nullptr);
    const auto resaved = serialize(model);
    EXPECT_NE(resaved.xml.find("type=\"BlockSparseAttention\" version=\"ve1\""), std::string::npos);
    EXPECT_EQ(resaved.xml.find("version=\"extension\""), std::string::npos);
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

// Dual-source BlockSparseAttention: 6 inputs, 7 inputs with write_indices, or 8 inputs with scale and write_indices
// (`with_scale` is only used together with `write_to_cache`).
std::shared_ptr<ov::Model> make_bsa_model(bool with_scale, bool write_to_cache) {
    auto q = P(element::f16, PartialShape::dynamic(4));
    auto kc = P(element::f16, PartialShape::dynamic(4));
    auto vc = P(element::f16, PartialShape::dynamic(4));
    auto kn = P(element::f16, PartialShape::dynamic(4));
    auto vn = P(element::f16, PartialShape::dynamic(4));
    auto mask = P(element::boolean, PartialShape::dynamic(4));
    auto scale = P(element::f16, {});
    auto wi = P(element::i64, {-1});
    ov::ParameterVector params{q, kc, vc, kn, vn, mask};
    std::shared_ptr<BlockSparseAttention> bsa;
    if (with_scale && write_to_cache) {
        bsa = std::make_shared<BlockSparseAttention>(q, kc, vc, kn, vn, mask, scale, wi, 128, 128, false, true, false);
        params.push_back(scale);
        params.push_back(wi);
    } else if (write_to_cache) {
        bsa = std::make_shared<BlockSparseAttention>(q, kc, vc, kn, vn, mask, wi, 128, 128, false, true, false);
        params.push_back(wi);
    } else {
        bsa = std::make_shared<BlockSparseAttention>(q, kc, vc, kn, vn, mask, 128, 128);
    }
    return std::make_shared<ov::Model>(ov::OutputVector{bsa}, params);
}

// DraftBlockMask in the 5-input (runtime seqlen/topk) or 7-input (+ valid_slots) form.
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

void expect_read_rejected(const std::string& xml, const ov::Tensor& weights) {
    ov::Core core;
    core.add_extension(extension_library());
    EXPECT_THROW(core.read_model(xml, weights), ov::Exception);
}

}  // namespace

TEST(FlashVsrOpsIr, FormTableLegalIrsStillRead) {
    ov::Core core;
    core.add_extension(extension_library());
    for (const auto& model : {make_bsa_model(false, false),
                              make_bsa_model(false, true),
                              make_bsa_model(true, true),
                              make_dbm_model(false),
                              make_dbm_model(true)}) {
        const auto ir = serialize(model);
        EXPECT_NO_THROW(core.read_model(ir.xml, ir.weights()));
    }
}

TEST(FlashVsrOpsIr, BlockSparseAttentionWriteToCacheWithoutWriteIndicesIsRejected) {
    auto ir = serialize(make_bsa_model(false, false));
    ASSERT_NO_FATAL_FAILURE(set_attribute(ir.xml, "write_to_cache", "false", "true"));
    expect_read_rejected(ir.xml, ir.weights());
}

TEST(FlashVsrOpsIr, DraftBlockMaskRuntimeFormsRequireMinusOneSeqlenTopk) {
    for (const bool with_valid_slots : {false, true}) {
        for (const char* attr : {"seqlen", "topk"}) {
            auto ir = serialize(make_dbm_model(with_valid_slots));
            ASSERT_NO_FATAL_FAILURE(set_attribute(ir.xml, attr, "-1", "4"));
            expect_read_rejected(ir.xml, ir.weights());
        }
    }
}

TEST(FlashVsrOpsIr, DraftBlockMaskNumSlotsMustMatchValidSlotsForm) {
    auto without_slots = serialize(make_dbm_model(false));
    ASSERT_NO_FATAL_FAILURE(set_attribute(without_slots.xml, "num_slots", "0", "3"));
    expect_read_rejected(without_slots.xml, without_slots.weights());

    auto with_slots = serialize(make_dbm_model(true));
    ASSERT_NO_FATAL_FAILURE(set_attribute(with_slots.xml, "num_slots", "3", "0"));
    expect_read_rejected(with_slots.xml, with_slots.weights());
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
    EXPECT_EQ(rope->get_config().cos_sin_ndims, 4u);  // serialized since B3 (docs/upstream_ledger.md)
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
