// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// UT-DEVAPI: the way a consumer outside this repository (the GenAI extension) uses the library: only the developer API
// headers and the exported library are used, no extension source is compiled. The test depends on the public OpenVINO
// API only.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

#include "openvino/core/model.hpp"
#include "openvino/extension/dev/ops/ve1/block_sparse_attention.hpp"
#include "openvino/extension/dev/ops/ve1/block_sparse_attention_cache_write.hpp"
#include "openvino/extension/dev/ops/ve1/draft_block_mask.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/pass/serialize.hpp"
#include "openvino/runtime/core.hpp"

namespace {

using ov::op::extension::ve1::BlockSparseAttention;
using ov::op::extension::ve1::BlockSparseAttentionWithCacheWrite;
using ov::op::extension::ve1::DraftBlockMask;

std::shared_ptr<ov::op::v0::Parameter> P(ov::element::Type et, ov::PartialShape shape) {
    return std::make_shared<ov::op::v0::Parameter>(et, std::move(shape));
}

// Single-source BlockSparseAttention: 4 inputs.
std::shared_ptr<ov::Model> make_bsa_model(size_t* extra_params = nullptr) {
    auto q = P(ov::element::f16, {1, 256, 8, 64});
    auto k = P(ov::element::f16, {1, 256, 2, 64});
    auto v = P(ov::element::f16, {1, 256, 2, 64});
    auto mask = P(ov::element::boolean, {1, 1, 2, 2});
    auto bsa = std::make_shared<BlockSparseAttention>(q, k, v, mask, 128, 128, false);
    if (extra_params) {
        *extra_params = 4;
    }
    return std::make_shared<ov::Model>(ov::OutputVector{bsa}, ov::ParameterVector{q, k, v, mask});
}

// Dual-source write-back form: 7 inputs (INOUT key_cache / value_cache).
std::shared_ptr<ov::Model> make_bsa_cache_write_model() {
    auto q = P(ov::element::f16, {1, 4, 8, 64});
    auto kc = P(ov::element::f16, {1, 256, 2, 64});
    auto vc = P(ov::element::f16, {1, 256, 2, 64});
    auto kcur = P(ov::element::f16, {1, 4, 2, 64});
    auto vcur = P(ov::element::f16, {1, 4, 2, 64});
    auto mask = P(ov::element::boolean, {1, 1, 1, 3});
    auto idx = P(ov::element::i32, {4});
    auto op = std::make_shared<BlockSparseAttentionWithCacheWrite>(q, kc, vc, kcur, vcur, mask, idx, 128, 128);
    return std::make_shared<ov::Model>(ov::OutputVector{op}, ov::ParameterVector{q, kc, vc, kcur, vcur, mask, idx});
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

}  // namespace

TEST(RuntimeExtensionDevApi, ConstructAndInspect) {
    auto q = P(ov::element::f16, {1, 256, 8, 64});
    auto k = P(ov::element::f16, {1, 256, 2, 64});
    auto v = P(ov::element::f16, {1, 256, 2, 64});
    auto mask = P(ov::element::boolean, {1, 1, 2, 2});
    auto op = std::make_shared<BlockSparseAttention>(q, k, v, mask, 128, 128, true);

    EXPECT_EQ(std::string(op->get_type_info().name), "BlockSparseAttention");
    EXPECT_EQ(std::string(op->get_type_info().version_id), "ve1");
    EXPECT_EQ(op->get_input_size(), 4u);
    EXPECT_EQ(op->get_output_size(), 1u);
    EXPECT_EQ(op->get_output_element_type(0), ov::element::f16);
    EXPECT_EQ(op->get_output_partial_shape(0), (ov::PartialShape{1, 256, 8, 64}));
    EXPECT_EQ(op->get_block_size_q(), 128);
    EXPECT_EQ(op->get_block_size_kv(), 128);
    EXPECT_TRUE(op->get_causal());
    EXPECT_FALSE(op->is_multisource());
    EXPECT_FALSE(op->has_scale());
    // Reference evaluation of the plain form is available (no device needed).
    EXPECT_TRUE(op->has_evaluate());
}

// The write-back form is its own class with a fixed arity, so a consumer never overloads the input count (R31-6).
TEST(RuntimeExtensionDevApi, CacheWriteFormIsASeparateClass) {
    auto q = P(ov::element::f16, {1, 4, 8, 64});
    auto kc = P(ov::element::f16, {1, 256, 2, 64});
    auto vc = P(ov::element::f16, {1, 256, 2, 64});
    auto kcur = P(ov::element::f16, {1, 4, 2, 64});
    auto vcur = P(ov::element::f16, {1, 4, 2, 64});
    auto mask = P(ov::element::boolean, {1, 1, 1, 3});
    auto idx = P(ov::element::i32, {4});
    auto op = std::make_shared<BlockSparseAttentionWithCacheWrite>(q, kc, vc, kcur, vcur, mask, idx, 128, 128);

    EXPECT_EQ(std::string(op->get_type_info().name), "BlockSparseAttentionWithCacheWrite");
    EXPECT_EQ(std::string(op->get_type_info().version_id), "ve1");
    EXPECT_EQ(op->get_input_size(), 7u);
    EXPECT_FALSE(op->has_scale());
    EXPECT_EQ(op->write_indices_idx(), 6u);
    // The attention output only: the cache update is an in-place side effect, so there is no host reference.
    EXPECT_FALSE(op->has_evaluate());
}

// Scheme B: the runtime forms keep a `seqlen` placeholder input in front of `topk`, so the port count and order match
// the legacy "extension" IR (docs/ops/draft_block_mask.md). The execution semantics still derive seqlen from Nq / HW.
TEST(RuntimeExtensionDevApi, DraftBlockMaskKeepsRuntimeSeqlenPlaceholder) {
    auto q = P(ov::element::f16, {4, 128, 64});
    auto k = P(ov::element::f16, {4, 128, 64});
    auto mask = P(ov::element::boolean, {2, 2});
    auto seqlen = P(ov::element::i64, {});
    auto topk = P(ov::element::i64, {});

    auto attr_form = std::make_shared<DraftBlockMask>(q, k, mask, 2, 2, 2);
    EXPECT_EQ(attr_form->get_input_size(), 3u);
    EXPECT_EQ(attr_form->get_seqlen(), 2);
    EXPECT_TRUE(attr_form->has_evaluate());

    auto runtime_form = std::make_shared<DraftBlockMask>(q, k, mask, seqlen, topk, 2);
    EXPECT_EQ(runtime_form->get_input_size(), 5u);
    EXPECT_EQ(runtime_form->get_seqlen(), -1);
    EXPECT_EQ(runtime_form->input_value(3).get_node_shared_ptr(), seqlen);
    EXPECT_EQ(runtime_form->input_value(4).get_node_shared_ptr(), topk);
    EXPECT_TRUE(runtime_form->has_evaluate());
}

// RTTI across the shared library boundary: the typeinfo of the class is exported, so casts work in both directions.
TEST(RuntimeExtensionDevApi, RttiAndClone) {
    auto q = P(ov::element::f16, {1, 256, 8, 64});
    auto k = P(ov::element::f16, {1, 256, 2, 64});
    auto v = P(ov::element::f16, {1, 256, 2, 64});
    auto mask = P(ov::element::boolean, {1, 1, 2, 2});
    std::shared_ptr<ov::Node> op = std::make_shared<BlockSparseAttention>(q, k, v, mask, 128, 128, true);

    EXPECT_TRUE(ov::is_type<BlockSparseAttention>(op));
    EXPECT_NE(std::dynamic_pointer_cast<BlockSparseAttention>(op), nullptr);

    auto clone = op->clone_with_new_inputs({q, k, v, mask});
    auto typed = ov::as_type_ptr<BlockSparseAttention>(clone);
    ASSERT_NE(typed, nullptr);
    EXPECT_EQ(typed->get_block_size_q(), 128);
    EXPECT_TRUE(typed->get_causal());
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
    core.add_extension(OV_EXT_LIBRARY_PATH);
    auto model = core.read_model(xml.str(), weights);

    auto found = find_op<BlockSparseAttention>(model);
    ASSERT_NE(found, nullptr);
    EXPECT_EQ(found->get_block_size_q(), 128);
    EXPECT_EQ(found->get_block_size_kv(), 128);
    EXPECT_FALSE(found->get_causal());
}

// The write-back class survives the IR round trip as itself (the INOUT caches are plain model parameters there).
TEST(RuntimeExtensionDevApi, CacheWriteFormRoundTrip) {
    std::stringstream xml, bin;
    ov::pass::Serialize(xml, bin).run_on_model(make_bsa_cache_write_model());
    EXPECT_NE(xml.str().find("type=\"BlockSparseAttentionWithCacheWrite\" version=\"ve1\""), std::string::npos);

    ov::Core core;
    core.add_extension(OV_EXT_LIBRARY_PATH);
    ov::Tensor weights(ov::element::u8, ov::Shape{bin.str().size()});
    if (!bin.str().empty()) {
        std::memcpy(weights.data(), bin.str().data(), bin.str().size());
    }
    auto model = core.read_model(xml.str(), weights);
    auto found = find_op<BlockSparseAttentionWithCacheWrite>(model);
    ASSERT_NE(found, nullptr);
    EXPECT_EQ(found->get_input_size(), 7u);
    EXPECT_EQ(found->write_indices_idx(), 6u);
}
