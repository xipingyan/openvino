// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// Reader of IRs exported with the legacy ("extension") opset version, see legacy_upgrade.hpp.

#include <memory>
#include <vector>

#include "openvino/core/except.hpp"
#include "openvino/extension/dev/ops/ve1/draft_block_mask.hpp"
#include "openvino/op/constant.hpp"

namespace ov::op::extension::ve1 {

namespace {

// Attributes shared by every legacy DraftBlockMask form. Legacy ("extension") IRs exported by the FlashVSR fork did not
// carry `multisource` or `has_valid_slots`; the form is derived exclusively from the legacy input count.
struct LegacyDbmAttributes {
    int64_t num_heads = 0;
    int64_t topk = 0;
    int64_t num_slots = 0;
    bool key_cache_by_channel = false;
};

LegacyDbmAttributes read_dbm_attributes(ov::AttributeVisitor& visitor) {
    LegacyDbmAttributes a;
    // `seqlen` and `batch_size` are read (the schema is fixed) but have no counterpart any more: the number of temporal
    // blocks is always Nq / HW, and the mask has a single batch slice that its consumer broadcasts.
    int64_t seqlen = 0;
    int64_t batch_size = 1;
    visitor.on_attribute("num_heads", a.num_heads);
    visitor.on_attribute("seqlen", seqlen);
    visitor.on_attribute("topk", a.topk);
    visitor.on_attribute("batch_size", batch_size);
    visitor.on_attribute("num_slots", a.num_slots);
    visitor.on_attribute("key_cache_by_channel", a.key_cache_by_channel);
    return a;
}

ov::Output<ov::Node> i32_scalar(int64_t value) {
    return ov::op::v0::Constant::create(element::i32, ov::Shape{}, std::vector<int32_t>{static_cast<int32_t>(value)});
}

// An empty ring [0, block_s, D] of the query type, for the single-source form that has none.
ov::Output<ov::Node> empty_k_ring(const ov::Output<ov::Node>& q_windows) {
    const auto& shape = q_windows.get_partial_shape();
    OPENVINO_ASSERT(shape.rank().is_static() && shape.size() == 3 && shape[1].is_static() && shape[2].is_static(),
                    "legacy DraftBlockMask: the 5-input form needs q_windows [Nq, block_s, D] with static block_s and D, "
                    "got ",
                    shape,
                    ".");
    const ov::Shape empty{0, static_cast<size_t>(shape[1].get_length()), static_cast<size_t>(shape[2].get_length())};
    return ov::op::v0::Constant::create(q_windows.get_element_type(), empty, {0});
}

}  // namespace

ov::OutputVector DraftBlockMask::create_from_legacy(const ov::OutputVector& inputs, ov::AttributeVisitor& visitor) {
    // The legacy forms, port for port; all but the 3-input form map to ve1:
    //
    //   single source, attributes   : 3 [q_windows, k_windows, local_mask]                       (not supported)
    //   dual source, attributes     : 4 [q_windows, k_ring_windows, k_cur_windows, local_mask]
    //   single source, runtime      : 5 [q_windows, k_windows, local_mask, seqlen, topk]         (temporary bridge)
    //   dual source, runtime        : 6 [q_windows, k_ring_windows, k_cur_windows, local_mask, seqlen, topk]
    //   dual source, runtime + slots: 7 [..., local_mask, seqlen, topk, valid_slots]
    //
    // The canonical op is dual source with the fixed inputs [q, k_ring, k_cur, local_mask, topk, valid_slots]:
    // `seqlen` (always Nq / HW) is never read, the `topk` attribute of the 4-input form becomes a `topk` constant, and a
    // form without `valid_slots` has its whole ring valid, i.e. one slot with `valid_slots` = 1. The layout of the ring
    // follows its element type: a `u8` ring is the raw int8 cache, BY_CHANNEL or BY_TOKEN as the legacy
    // `key_cache_by_channel` attribute says.
    //
    // NOTE: the 5-input form is TEMPORARY support for pre-ve1 single-source FlashVSR IRs; remove it once those IRs are
    // re-exported. Its `k_windows` becomes `k_cur` behind an empty ring.
    const auto a = read_dbm_attributes(visitor);
    const size_t n = inputs.size();
    OPENVINO_ASSERT(n == 4 || n == 5 || n == 6 || n == 7,
                    "legacy DraftBlockMask: ",
                    n,
                    " inputs have no ve1 counterpart (only the 4-, 5-, 6- and 7-input forms are supported; the "
                    "3-input single-source form is not).");

    const bool single_source = n == 5;
    const auto k_ring = single_source ? empty_k_ring(inputs[0]) : inputs[1];
    const auto& k_cur = inputs[single_source ? 1 : 2];
    const auto& local_mask = inputs[single_source ? 2 : 3];
    ov::Output<ov::Node> topk;
    ov::Output<ov::Node> valid_slots;
    // LEGACY WORKAROUND: the 7-input form keeps its `seqlen` as an ignored 7th input, so that the upgraded node has a
    // port for every `<port>` of the legacy layer (the IR reader addresses node->input(i) per XML port).
    ov::Output<ov::Node> seqlen;
    int64_t num_slots = a.num_slots;
    if (n == 4) {
        OPENVINO_ASSERT(a.topk > 0, "legacy DraftBlockMask: topk attribute must be positive, got ", a.topk, ".");
        topk = i32_scalar(a.topk);
    } else {
        topk = inputs[single_source ? 4 : 5];
    }
    if (n == 7) {
        seqlen = inputs[4];
        valid_slots = inputs[6];
    } else {
        num_slots = 1;
        valid_slots = i32_scalar(1);
    }

    const char* layout = DraftBlockMask::kLayoutUncompressed;
    if (k_ring.get_element_type() == element::u8) {
        layout = a.key_cache_by_channel ? DraftBlockMask::kLayoutU8ByChannel : DraftBlockMask::kLayoutU8ByToken;
    }
    // LEGACY WORKAROUND: only the 7-input form produces the 7-input node (kLegacyInputs); every other form stays at 6.
    const auto node = n == 7 ? std::make_shared<DraftBlockMask>(inputs[0],
                                                               k_ring,
                                                               k_cur,
                                                               local_mask,
                                                               topk,
                                                               valid_slots,
                                                               seqlen,
                                                               a.num_heads,
                                                               num_slots,
                                                               layout)
                             : std::make_shared<DraftBlockMask>(inputs[0],
                                                               k_ring,
                                                               k_cur,
                                                               local_mask,
                                                               topk,
                                                               valid_slots,
                                                               a.num_heads,
                                                               num_slots,
                                                               layout);
    return node->outputs();
}

}  // namespace ov::op::extension::ve1
