// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// UT-DEVAPI: the way a consumer outside this repository (the GenAI extension) uses the library: only the developer API
// headers and the exported library are used, no extension source is compiled. The test depends on the public OpenVINO
// API only.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <sstream>
#include <string>
#include <vector>

#include "openvino/core/model.hpp"
#include "openvino/extension/dev/ops/ve1/block_sparse_attention.hpp"
#include "openvino/extension/dev/ops/ve1/block_sparse_attention_cache_write.hpp"
#include "openvino/extension/dev/ops/ve1/draft_block_mask.hpp"
#include "openvino/extension/dev/ops/ve1/dual_source_block_sparse_attention.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/pass/serialize.hpp"
#include "openvino/core/any.hpp"
#include "openvino/runtime/core.hpp"
#include "openvino/runtime/intel_gpu/properties.hpp"
#include "openvino/runtime/properties.hpp"

namespace {

using ov::op::extension::ve1::BlockSparseAttention;
using ov::op::extension::ve1::BlockSparseAttentionWithCacheWrite;
using ov::op::extension::ve1::DraftBlockMask;
using ov::op::extension::ve1::DualSourceBlockSparseAttention;

std::shared_ptr<ov::op::v0::Parameter> P(ov::element::Type et, ov::PartialShape shape) {
    return std::make_shared<ov::op::v0::Parameter>(et, std::move(shape));
}

// Single-source BlockSparseAttention: 5 inputs (query, key, value, block_mask, scale).
std::shared_ptr<ov::Model> make_bsa_model(size_t* num_params = nullptr) {
    auto q = P(ov::element::f16, {1, 256, 8, 64});
    auto k = P(ov::element::f16, {1, 256, 2, 64});
    auto v = P(ov::element::f16, {1, 256, 2, 64});
    auto mask = P(ov::element::boolean, {1, 1, 2, 2});
    auto scale = P(ov::element::f16, ov::PartialShape{});
    auto bsa = std::make_shared<BlockSparseAttention>(q, k, v, mask, scale, 128, 128, false);
    if (num_params) {
        *num_params = 5;
    }
    return std::make_shared<ov::Model>(ov::OutputVector{bsa}, ov::ParameterVector{q, k, v, mask, scale});
}

// DualSourceBlockSparseAttention: 7 inputs, read only.
std::shared_ptr<ov::Model> make_dual_source_model() {
    auto q = P(ov::element::f16, {1, 4, 8, 64});
    auto kc = P(ov::element::f16, {1, 256, 2, 64});
    auto vc = P(ov::element::f16, {1, 256, 2, 64});
    auto kcur = P(ov::element::f16, {1, 4, 2, 64});
    auto vcur = P(ov::element::f16, {1, 4, 2, 64});
    auto mask = P(ov::element::boolean, {1, 1, 1, 3});
    auto scale = P(ov::element::f16, ov::PartialShape{});
    auto op = std::make_shared<DualSourceBlockSparseAttention>(q, kc, vc, kcur, vcur, mask, scale, 128, 128);
    return std::make_shared<ov::Model>(ov::OutputVector{op}, ov::ParameterVector{q, kc, vc, kcur, vcur, mask, scale});
}

// Dual-source write-back form: 8 inputs (INOUT key_cache / value_cache).
std::shared_ptr<ov::Model> make_bsa_cache_write_model() {
    auto q = P(ov::element::f16, {1, 4, 8, 64});
    auto kc = P(ov::element::f16, {1, 256, 2, 64});
    auto vc = P(ov::element::f16, {1, 256, 2, 64});
    auto kcur = P(ov::element::f16, {1, 4, 2, 64});
    auto vcur = P(ov::element::f16, {1, 4, 2, 64});
    auto mask = P(ov::element::boolean, {1, 1, 1, 3});
    auto scale = P(ov::element::f16, ov::PartialShape{});
    auto idx = P(ov::element::i32, {4});
    auto op = std::make_shared<BlockSparseAttentionWithCacheWrite>(q, kc, vc, kcur, vcur, mask, scale, idx, 128, 128);
    return std::make_shared<ov::Model>(ov::OutputVector{op},
                                       ov::ParameterVector{q, kc, vc, kcur, vcur, mask, scale, idx});
}

// DraftBlockMask: 6 inputs, the uncompressed ring (rank-3 f16 k_ring_windows): Nq = 4, Nk_ring = 4 (2 slots), Nk_cur = 2.
std::shared_ptr<ov::Model> make_draft_block_mask_model() {
    auto q = P(ov::element::f16, {4, 128, 64});
    auto k_ring = P(ov::element::f16, {4, 128, 64});
    auto k_cur = P(ov::element::f16, {2, 128, 64});
    auto local_mask = P(ov::element::boolean, {2, 2});
    auto topk = P(ov::element::i64, ov::PartialShape{});
    auto valid_slots = P(ov::element::i64, ov::PartialShape{});
    auto op = std::make_shared<DraftBlockMask>(q, k_ring, k_cur, local_mask, topk, valid_slots, 2, 2);
    return std::make_shared<ov::Model>(ov::OutputVector{op},
                                       ov::ParameterVector{q, k_ring, k_cur, local_mask, topk, valid_slots});
}

// The serialized weights (empty for a model without constants) as the tensor ov::Core::read_model() takes.
ov::Tensor make_weights(const std::stringstream& bin) {
    ov::Tensor weights(ov::element::u8, ov::Shape{bin.str().size()});
    if (!bin.str().empty()) {
        std::memcpy(weights.data(), bin.str().data(), bin.str().size());
    }
    return weights;
}

template <class T>
std::shared_ptr<T> find_op(const std::shared_ptr<ov::Model>& model) {
    for (const auto& node : model->get_ordered_ops()) {
        if (auto typed = ov::as_type_ptr<T>(node)) {
            return typed;
        }
    }
    return nullptr;
}

bool has_gpu(ov::Core& core) {
    for (const auto& d : core.get_available_devices()) {
        if (d.rfind("GPU", 0) == 0) {
            return true;
        }
    }
    return false;
}

/// The extension library this test links. The gates of an installed package hand it over through the environment (see
/// ov_ext_gates.CTestfile.in), so the same binary runs against the library of the package it was installed into.
std::filesystem::path library_path() {
    if (const char* env = std::getenv("OV_EXT_LIBRARY_PATH"); env != nullptr && *env != '\0') {
        return std::filesystem::path(env);
    }
    return std::filesystem::path(OV_EXT_LIBRARY_PATH);
}

}  // namespace

TEST(RuntimeExtensionDevApi, ConstructAndInspect) {
    auto q = P(ov::element::f16, {1, 256, 8, 64});
    auto k = P(ov::element::f16, {1, 256, 2, 64});
    auto v = P(ov::element::f16, {1, 256, 2, 64});
    auto mask = P(ov::element::boolean, {1, 1, 2, 2});
    auto scale = P(ov::element::f16, ov::PartialShape{});
    auto op = std::make_shared<BlockSparseAttention>(q, k, v, mask, scale, 128, 128, true);

    EXPECT_EQ(std::string(op->get_type_info().name), "BlockSparseAttention");
    EXPECT_EQ(std::string(op->get_type_info().version_id), "ve1");
    EXPECT_EQ(op->get_input_size(), 5u);
    EXPECT_EQ(BlockSparseAttention::kInputs, 5u);
    EXPECT_EQ(op->input_value(BlockSparseAttention::SCALE).get_node_shared_ptr(), scale);
    EXPECT_EQ(op->get_output_size(), 1u);
    EXPECT_EQ(op->get_output_element_type(0), ov::element::f16);
    EXPECT_EQ(op->get_output_partial_shape(0), (ov::PartialShape{1, 256, 8, 64}));
    EXPECT_EQ(op->get_block_size_q(), 128);
    EXPECT_EQ(op->get_block_size_kv(), 128);
    EXPECT_TRUE(op->get_causal());
    // Reference evaluation of the plain form is available (no device needed).
    EXPECT_TRUE(op->has_evaluate());
}

// The fixed arity is part of the op class: another input count is not a form of BlockSparseAttention.
TEST(RuntimeExtensionDevApi, BlockSparseAttentionHasASingleFixedArity) {
    auto q = P(ov::element::f16, {1, 256, 8, 64});
    auto k = P(ov::element::f16, {1, 256, 2, 64});
    auto v = P(ov::element::f16, {1, 256, 2, 64});
    auto mask = P(ov::element::boolean, {1, 1, 2, 2});
    auto scale = P(ov::element::f16, ov::PartialShape{});
    auto op = std::make_shared<BlockSparseAttention>(q, k, v, mask, scale, 128, 128);
    EXPECT_FALSE(op->get_causal());
    EXPECT_THROW(op->clone_with_new_inputs({q, k, v, mask}), ov::Exception);
    EXPECT_THROW(BlockSparseAttention(q, k, v, mask, scale, 0, 128), ov::Exception);
}

// The dual-source read-only form is its own class with a fixed arity, so a consumer never overloads the input count.
TEST(RuntimeExtensionDevApi, DualSourceFormIsASeparateClass) {
    auto q = P(ov::element::f16, {1, 4, 8, 64});
    auto kc = P(ov::element::f16, {1, 256, 2, 64});
    auto vc = P(ov::element::f16, {1, 256, 2, 64});
    auto kcur = P(ov::element::f16, {1, 4, 2, 64});
    auto vcur = P(ov::element::f16, {1, 4, 2, 64});
    auto mask = P(ov::element::boolean, {1, 1, 1, 3});
    auto scale = P(ov::element::f16, ov::PartialShape{});
    auto op = std::make_shared<DualSourceBlockSparseAttention>(q, kc, vc, kcur, vcur, mask, scale, 128, 128);

    EXPECT_EQ(std::string(op->get_type_info().name), "DualSourceBlockSparseAttention");
    EXPECT_EQ(std::string(op->get_type_info().version_id), "ve1");
    EXPECT_EQ(op->get_input_size(), 7u);
    EXPECT_EQ(DualSourceBlockSparseAttention::kInputs, 7u);
    EXPECT_EQ(static_cast<size_t>(DualSourceBlockSparseAttention::SCALE), 6u);
    EXPECT_EQ(op->input_value(DualSourceBlockSparseAttention::SCALE).get_node_shared_ptr(), scale);
    EXPECT_EQ(op->get_output_element_type(0), ov::element::f16);
    EXPECT_EQ(op->get_output_partial_shape(0), (ov::PartialShape{1, 4, 8, 64}));
    EXPECT_EQ(op->get_block_size_q(), 128);
    EXPECT_EQ(op->get_block_size_kv(), 128);
    EXPECT_FALSE(op->get_causal());
    // Read only: it has a host reference like BlockSparseAttention, unlike the write-back op.
    EXPECT_TRUE(op->has_evaluate());
    // It is not any of the other attention op classes.
    EXPECT_FALSE(ov::is_type<BlockSparseAttention>(op));
    EXPECT_FALSE(ov::is_type<BlockSparseAttentionWithCacheWrite>(op));
}

// The write-back form is its own class with a fixed arity, so a consumer never overloads the input count.
TEST(RuntimeExtensionDevApi, CacheWriteFormIsASeparateClass) {
    auto q = P(ov::element::f16, {1, 4, 8, 64});
    auto kc = P(ov::element::f16, {1, 256, 2, 64});
    auto vc = P(ov::element::f16, {1, 256, 2, 64});
    auto kcur = P(ov::element::f16, {1, 4, 2, 64});
    auto vcur = P(ov::element::f16, {1, 4, 2, 64});
    auto mask = P(ov::element::boolean, {1, 1, 1, 3});
    auto scale = P(ov::element::f16, ov::PartialShape{});
    auto idx = P(ov::element::i32, {4});
    auto op = std::make_shared<BlockSparseAttentionWithCacheWrite>(q, kc, vc, kcur, vcur, mask, scale, idx, 128, 128);

    EXPECT_EQ(std::string(op->get_type_info().name), "BlockSparseAttentionWithCacheWrite");
    EXPECT_EQ(std::string(op->get_type_info().version_id), "ve1");
    EXPECT_EQ(op->get_input_size(), 8u);
    EXPECT_EQ(BlockSparseAttentionWithCacheWrite::kInputs, 8u);
    EXPECT_EQ(static_cast<size_t>(BlockSparseAttentionWithCacheWrite::SCALE), 6u);
    EXPECT_EQ(static_cast<size_t>(BlockSparseAttentionWithCacheWrite::WRITE_INDICES), 7u);
    EXPECT_EQ(op->input_value(BlockSparseAttentionWithCacheWrite::SCALE).get_node_shared_ptr(), scale);
    EXPECT_EQ(op->input_value(BlockSparseAttentionWithCacheWrite::WRITE_INDICES).get_node_shared_ptr(), idx);
    EXPECT_FALSE(op->get_key_cache_by_channel());
    // The attention output only: the cache update is an in-place side effect, so there is no host reference.
    EXPECT_FALSE(op->has_evaluate());
    // The packed int8 cache width helper lives on the write-back op only: BY_TOKEN adds a 4-byte (scale, zp) pair.
    EXPECT_EQ(BlockSparseAttentionWithCacheWrite::get_packed_cache_last_dim(64, false, false), 64);
    EXPECT_EQ(BlockSparseAttentionWithCacheWrite::get_packed_cache_last_dim(64, true, false), 68);
}

// The runtime scalars `topk` and `valid_slots` are inputs; the ring geometry and layout are attributes.
TEST(RuntimeExtensionDevApi, DraftBlockMaskHasAFixedSixInputContract) {
    auto q = P(ov::element::f16, {4, 128, 64});
    auto k_ring = P(ov::element::f16, {4, 128, 64});
    auto k_cur = P(ov::element::f16, {2, 128, 64});
    auto mask = P(ov::element::boolean, {2, 2});
    auto topk = P(ov::element::i64, ov::PartialShape{});
    auto valid_slots = P(ov::element::i64, ov::PartialShape{});

    auto op = std::make_shared<DraftBlockMask>(q, k_ring, k_cur, mask, topk, valid_slots, 2, 2);
    EXPECT_EQ(std::string(op->get_type_info().name), "DraftBlockMask");
    EXPECT_EQ(std::string(op->get_type_info().version_id), "ve1");
    EXPECT_EQ(op->get_input_size(), 6u);
    EXPECT_EQ(DraftBlockMask::kInputs, 6u);
    EXPECT_EQ(op->input_value(DraftBlockMask::Q_WINDOWS).get_node_shared_ptr(), q);
    EXPECT_EQ(op->input_value(DraftBlockMask::K_RING).get_node_shared_ptr(), k_ring);
    EXPECT_EQ(op->input_value(DraftBlockMask::K_CUR).get_node_shared_ptr(), k_cur);
    EXPECT_EQ(op->input_value(DraftBlockMask::LOCAL_MASK).get_node_shared_ptr(), mask);
    EXPECT_EQ(op->input_value(DraftBlockMask::TOPK).get_node_shared_ptr(), topk);
    EXPECT_EQ(op->input_value(DraftBlockMask::VALID_SLOTS).get_node_shared_ptr(), valid_slots);

    // Attributes: {num_heads, num_slots, k_ring_layout}; the layout defaults to the uncompressed ring.
    EXPECT_EQ(op->get_num_heads(), 2);
    EXPECT_EQ(op->get_num_slots(), 2);
    EXPECT_EQ(op->get_k_ring_layout(), "uncompressed");
    EXPECT_FALSE(op->is_k_ring_compressed());
    EXPECT_TRUE(op->has_evaluate());

    // The mask is batch independent: a single batch slice [1, num_heads, Nq, Nk_ring + Nk_cur].
    EXPECT_EQ(op->get_output_size(), 1u);
    EXPECT_EQ(op->get_output_element_type(0), ov::element::boolean);
    EXPECT_EQ(op->get_output_partial_shape(0), (ov::PartialShape{1, 2, 4, 6}));

    // The raw int8 cache layouts: a rank-4 u8 k_ring_windows, no host reference.
    auto k_ring_u8 = P(ov::element::u8, {1, 512, 2, 68});
    for (const char* layout : {"u8_by_token", "u8_by_channel"}) {
        auto u8_op = std::make_shared<DraftBlockMask>(q, k_ring_u8, k_cur, mask, topk, valid_slots, 2, 2, layout);
        EXPECT_EQ(u8_op->get_k_ring_layout(), layout);
        EXPECT_TRUE(u8_op->is_k_ring_compressed());
        EXPECT_FALSE(u8_op->has_evaluate());
        EXPECT_EQ(u8_op->get_output_partial_shape(0), (ov::PartialShape{1, 2, 4, 6})) << layout;
    }

    // The layout must match the k_ring_windows tensor and be one of the three values.
    EXPECT_THROW(DraftBlockMask(q, k_ring_u8, k_cur, mask, topk, valid_slots, 2, 2), ov::Exception);
    EXPECT_THROW(DraftBlockMask(q, k_ring, k_cur, mask, topk, valid_slots, 2, 2, "u8_by_token"), ov::Exception);
    EXPECT_THROW(DraftBlockMask(q, k_ring, k_cur, mask, topk, valid_slots, 2, 2, "bogus"), ov::Exception);
    // num_slots must evenly divide Nk_ring (4), num_heads must divide D (64).
    EXPECT_THROW(DraftBlockMask(q, k_ring, k_cur, mask, topk, valid_slots, 2, 3), ov::Exception);
    EXPECT_THROW(DraftBlockMask(q, k_ring, k_cur, mask, topk, valid_slots, 3, 2), ov::Exception);

    // Clone keeps the attributes.
    auto clone = ov::as_type_ptr<DraftBlockMask>(
        op->clone_with_new_inputs({q, k_ring, k_cur, mask, topk, valid_slots}));
    ASSERT_NE(clone, nullptr);
    EXPECT_EQ(clone->get_num_heads(), 2);
    EXPECT_EQ(clone->get_num_slots(), 2);
    EXPECT_EQ(clone->get_k_ring_layout(), "uncompressed");
    EXPECT_THROW(op->clone_with_new_inputs({q, k_ring, k_cur, mask, topk}), ov::Exception);

    // LEGACY WORKAROUND: an upgraded legacy node carries one extra, ignored input (`seqlen`).
    auto legacy_op = std::make_shared<DraftBlockMask>(
        q, k_ring, k_cur, mask, topk, valid_slots, topk, 2, 2);
    EXPECT_EQ(legacy_op->get_input_size(), DraftBlockMask::kLegacyInputs);
    EXPECT_EQ(legacy_op->get_output_partial_shape(0), (ov::PartialShape{1, 2, 4, 6}));
    auto legacy_clone = legacy_op->clone_with_new_inputs(legacy_op->input_values());
    EXPECT_EQ(legacy_clone->get_input_size(), DraftBlockMask::kLegacyInputs);
    EXPECT_EQ(legacy_clone->get_output_partial_shape(0), (ov::PartialShape{1, 2, 4, 6}));
    EXPECT_THROW(op->clone_with_new_inputs({q, k_ring, k_cur, mask, topk, valid_slots, topk, topk}), ov::Exception);
}

// RTTI across the shared library boundary: the typeinfo of the class is exported, so casts work in both directions.
TEST(RuntimeExtensionDevApi, RttiAndClone) {
    auto q = P(ov::element::f16, {1, 256, 8, 64});
    auto k = P(ov::element::f16, {1, 256, 2, 64});
    auto v = P(ov::element::f16, {1, 256, 2, 64});
    auto mask = P(ov::element::boolean, {1, 1, 2, 2});
    auto scale = P(ov::element::f16, ov::PartialShape{});
    std::shared_ptr<ov::Node> op = std::make_shared<BlockSparseAttention>(q, k, v, mask, scale, 128, 128, true);

    EXPECT_TRUE(ov::is_type<BlockSparseAttention>(op));
    EXPECT_NE(std::dynamic_pointer_cast<BlockSparseAttention>(op), nullptr);

    auto clone = op->clone_with_new_inputs({q, k, v, mask, scale});
    auto typed = ov::as_type_ptr<BlockSparseAttention>(clone);
    ASSERT_NE(typed, nullptr);
    EXPECT_EQ(typed->get_block_size_q(), 128);
    EXPECT_TRUE(typed->get_causal());
}

TEST(RuntimeExtensionDevApi, DualSourceRttiAndClone) {
    auto q = P(ov::element::f16, {1, 4, 8, 64});
    auto kc = P(ov::element::f16, {1, 256, 2, 64});
    auto vc = P(ov::element::f16, {1, 256, 2, 64});
    auto kcur = P(ov::element::f16, {1, 4, 2, 64});
    auto vcur = P(ov::element::f16, {1, 4, 2, 64});
    auto mask = P(ov::element::boolean, {1, 1, 1, 3});
    auto scale = P(ov::element::f16, ov::PartialShape{});
    std::shared_ptr<ov::Node> op =
        std::make_shared<DualSourceBlockSparseAttention>(q, kc, vc, kcur, vcur, mask, scale, 128, 128);

    EXPECT_TRUE(ov::is_type<DualSourceBlockSparseAttention>(op));
    EXPECT_NE(std::dynamic_pointer_cast<DualSourceBlockSparseAttention>(op), nullptr);
    EXPECT_FALSE(ov::is_type<BlockSparseAttention>(op));

    auto clone = op->clone_with_new_inputs({q, kc, vc, kcur, vcur, mask, scale});
    auto typed = ov::as_type_ptr<DualSourceBlockSparseAttention>(clone);
    ASSERT_NE(typed, nullptr);
    EXPECT_EQ(typed->get_input_size(), 7u);
    EXPECT_EQ(typed->get_block_size_q(), 128);
    EXPECT_EQ(typed->get_block_size_kv(), 128);
    EXPECT_FALSE(typed->get_causal());
    // A clone with another arity is not a form of the op.
    EXPECT_THROW(op->clone_with_new_inputs({q, kc, vc, kcur, vcur, mask}), ov::Exception);
    EXPECT_THROW(op->clone_with_new_inputs({q, kc, vc, kcur, vcur, mask, scale, scale}), ov::Exception);
}

TEST(RuntimeExtensionDevApi, SerializeAndReadBack) {
    std::stringstream xml, bin;
    ov::pass::Serialize(xml, bin).run_on_model(make_bsa_model());

    // Without the extension the IR cannot be read.
    ov::Core without_extension;
    ov::Tensor weights(ov::element::u8, ov::Shape{bin.str().size()});
    if (!bin.str().empty()) {
        std::memcpy(weights.data(), bin.str().data(), bin.str().size());
    }
    EXPECT_THROW(without_extension.read_model(xml.str(), weights), ov::Exception);

    // The same library (linked by this test) is loaded by path: the instance is shared.
    ov::Core core;
    core.add_extension(library_path());
    auto model = core.read_model(xml.str(), weights);

    auto found = find_op<BlockSparseAttention>(model);
    ASSERT_NE(found, nullptr);
    EXPECT_EQ(found->get_input_size(), 5u);
    EXPECT_EQ(found->get_block_size_q(), 128);
    EXPECT_EQ(found->get_block_size_kv(), 128);
    EXPECT_FALSE(found->get_causal());
}

// The dual-source read-only class survives the IR round trip as itself.
TEST(RuntimeExtensionDevApi, DualSourceFormRoundTrip) {
    std::stringstream xml, bin;
    ov::pass::Serialize(xml, bin).run_on_model(make_dual_source_model());
    EXPECT_NE(xml.str().find("type=\"DualSourceBlockSparseAttention\" version=\"ve1\""), std::string::npos);

    ov::Core core;
    core.add_extension(library_path());
    auto model = core.read_model(xml.str(), make_weights(bin));
    auto found = find_op<DualSourceBlockSparseAttention>(model);
    ASSERT_NE(found, nullptr);
    EXPECT_EQ(found->get_input_size(), 7u);
    EXPECT_EQ(found->get_block_size_q(), 128);
    EXPECT_EQ(found->get_block_size_kv(), 128);
    EXPECT_FALSE(found->get_causal());
    // It is not read back as another attention op class.
    EXPECT_EQ(find_op<BlockSparseAttention>(model), nullptr);
    EXPECT_EQ(find_op<BlockSparseAttentionWithCacheWrite>(model), nullptr);
}

// The write-back class survives the IR round trip as itself (the INOUT caches are plain model parameters there).
TEST(RuntimeExtensionDevApi, CacheWriteFormRoundTrip) {
    std::stringstream xml, bin;
    ov::pass::Serialize(xml, bin).run_on_model(make_bsa_cache_write_model());
    EXPECT_NE(xml.str().find("type=\"BlockSparseAttentionWithCacheWrite\" version=\"ve1\""), std::string::npos);

    ov::Core core;
    core.add_extension(library_path());
    auto model = core.read_model(xml.str(), make_weights(bin));
    auto found = find_op<BlockSparseAttentionWithCacheWrite>(model);
    ASSERT_NE(found, nullptr);
    EXPECT_EQ(found->get_input_size(), 8u);
    EXPECT_EQ(found->get_block_size_q(), 128);
    EXPECT_FALSE(found->get_key_cache_by_channel());
    EXPECT_EQ(found->input_value(BlockSparseAttentionWithCacheWrite::WRITE_INDICES).get_element_type(),
              ov::element::i32);
}

// The DraftBlockMask attributes {num_heads, num_slots, k_ring_layout} are the IR contract.
TEST(RuntimeExtensionDevApi, DraftBlockMaskRoundTrip) {
    std::stringstream xml, bin;
    ov::pass::Serialize(xml, bin).run_on_model(make_draft_block_mask_model());
    EXPECT_NE(xml.str().find("type=\"DraftBlockMask\" version=\"ve1\""), std::string::npos);
    EXPECT_NE(xml.str().find("num_heads=\"2\""), std::string::npos);
    EXPECT_NE(xml.str().find("num_slots=\"2\""), std::string::npos);
    EXPECT_NE(xml.str().find("k_ring_layout=\"uncompressed\""), std::string::npos);

    ov::Core core;
    core.add_extension(library_path());
    auto model = core.read_model(xml.str(), make_weights(bin));
    auto found = find_op<DraftBlockMask>(model);
    ASSERT_NE(found, nullptr);
    EXPECT_EQ(found->get_input_size(), 6u);
    EXPECT_EQ(found->get_num_heads(), 2);
    EXPECT_EQ(found->get_num_slots(), 2);
    EXPECT_EQ(found->get_k_ring_layout(), "uncompressed");
    EXPECT_EQ(found->get_output_partial_shape(0), (ov::PartialShape{1, 2, 4, 6}));
}

// The FlashVSR operation runs on the GPU through the library this test loads: the developer API, the handshake and the
// ve1 DraftBlockMask provider end to end. The numbers are the reference semantics (mask = value > topk), not a golden file.
TEST(RuntimeExtensionDevApi, InferOnGpu) {
    ov::Core core;
    if (!has_gpu(core)) {
        GTEST_SKIP() << "No GPU device available";
    }
    // The provider runs CM kernels, which need systolic arrays: the same device gate as the FlashVSR GPU suite.
    const auto caps = core.get_property("GPU", ov::device::capabilities);
    if (std::find(caps.begin(), caps.end(), ov::intel_gpu::capability::HW_MATMUL) == caps.end()) {
        GTEST_SKIP() << "CM kernels of the FlashVSR operations require a GPU with systolic arrays";
    }
    // q_windows [Nq=4, block_s=128, D=64], the pre-windowed uncompressed ring [Nk_ring=4, block_s, D], the current
    // windows [Nk_cur=2, block_s, D], topk and valid_slots as scalars and a boolean local_mask [HW, HW].
    auto q = P(ov::element::f16, {4, 128, 64});
    auto k_ring = P(ov::element::f16, {4, 128, 64});
    auto k_cur = P(ov::element::f16, {2, 128, 64});
    auto local_mask = P(ov::element::boolean, {2, 2});
    auto topk = P(ov::element::i64, ov::PartialShape{});
    auto valid_slots = P(ov::element::i64, ov::PartialShape{});
    auto dbm = std::make_shared<DraftBlockMask>(q, k_ring, k_cur, local_mask, topk, valid_slots, 2, 2);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{dbm},
                                             ov::ParameterVector{q, k_ring, k_cur, local_mask, topk, valid_slots});
    model->output(0).set_names({"mask"});

    core.add_extension(library_path());
    auto compiled = core.compile_model(model, "GPU", ov::AnyMap{ov::hint::inference_precision(ov::element::f16)});
    auto req = compiled.create_infer_request();

    auto fill = [](ov::Tensor& tensor, float base) {
        auto* data = tensor.data<ov::float16>();
        for (size_t i = 0; i < tensor.get_size(); ++i) {
            data[i] = ov::float16(base + static_cast<float>(i % 5) * 0.25f);
        }
    };
    ov::Tensor tq(ov::element::f16, ov::Shape{4, 128, 64});
    ov::Tensor tkr(ov::element::f16, ov::Shape{4, 128, 64});
    ov::Tensor tkc(ov::element::f16, ov::Shape{2, 128, 64});
    fill(tq, 0.0f);
    fill(tkr, 1.0f);
    fill(tkc, 2.0f);
    ov::Tensor tmask(ov::element::boolean, ov::Shape{2, 2});
    for (size_t i = 0; i < tmask.get_size(); ++i) {
        static_cast<uint8_t*>(tmask.data())[i] = static_cast<uint8_t>(i % 2);
    }
    ov::Tensor ttopk(ov::element::i64, ov::Shape{});
    ov::Tensor tslots(ov::element::i64, ov::Shape{});
    ttopk.data<int64_t>()[0] = 2;
    tslots.data<int64_t>()[0] = 2;
    req.set_input_tensor(0, tq);
    req.set_input_tensor(1, tkr);
    req.set_input_tensor(2, tkc);
    req.set_input_tensor(3, tmask);
    req.set_input_tensor(4, ttopk);
    req.set_input_tensor(5, tslots);
    req.infer();

    const auto out = req.get_output_tensor();
    ASSERT_EQ(out.get_element_type(), ov::element::boolean) << "the mask is boolean";
    // [1, num_heads=2, Nq=4, Nk=Nk_ring(4)+Nk_cur(2)].
    ASSERT_EQ(out.get_shape(), (ov::Shape{1, 2, 4, 6}));

    // The expected mask is the reference semantics on this process's own host: the op's evaluate() (which pools, scores,
    // softmaxes and keeps the top-k per (head, temporal block) of HW = 2 rows) over the very same tensors.
    const auto* mask_bytes = static_cast<const uint8_t*>(out.data());
    ov::Tensor expected(ov::element::boolean, out.get_shape());
    const ov::TensorVector evaluate_in{ov::Tensor(tq),
                                       ov::Tensor(tkr),
                                       ov::Tensor(tkc),
                                       ov::Tensor(tmask),
                                       ov::Tensor(ttopk),
                                       ov::Tensor(tslots)};
    ov::TensorVector evaluate_out{expected};
    ASSERT_TRUE(dbm->evaluate(evaluate_out, evaluate_in)) << "DraftBlockMask::evaluate() is the reference of this case";
    ASSERT_EQ(expected.get_shape(), out.get_shape());
    const auto* expected_bytes = static_cast<const uint8_t*>(expected.data());

    // The reference value itself: the producer supplies every key block, the query / key windows differ block by block
    // and no value ties another, so the top-k is well defined. A reference that silently dropped to all zeros (or all
    // ones) would make the comparison below vacuous, so it is checked to hold both values here.
    size_t ones = 0;
    for (size_t i = 0; i < expected.get_size(); ++i) {
        EXPECT_LE(static_cast<uint32_t>(expected_bytes[i]), 1u) << "reference byte " << i;
        ones += expected_bytes[i] & 1u;
    }
    EXPECT_GT(ones, 0u) << "the reference mask sets no block";
    EXPECT_LT(ones, expected.get_size()) << "the reference mask sets every block";

    // Element by element, not a summary: a mask that lost one block compared with the reference is a failure.
    for (size_t i = 0; i < out.get_size(); ++i) {
        EXPECT_LE(static_cast<uint32_t>(mask_bytes[i]), 1u) << "index " << i;
        EXPECT_EQ(mask_bytes[i], expected_bytes[i]) << "the device mask and the reference mask differ at index " << i;
    }
}
