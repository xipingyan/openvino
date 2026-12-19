// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// Reader of IRs exported with the legacy ("extension") opset version, see legacy_upgrade.hpp.

#include <memory>

#include "openvino/core/except.hpp"
#include "openvino/extension/dev/ops/ve1/draft_block_mask.hpp"

namespace ov::op::extension::ve1 {

namespace {

// Attributes shared by every legacy DraftBlockMask form.
// Legacy ("extension") IRs exported by the FlashVSR fork did not carry `multisource` or
// `has_valid_slots`; those mode attributes are derived exclusively from the legacy input count.
struct LegacyDbmAttributes {
    int64_t num_heads = 0;
    int64_t seqlen = 0;
    int64_t topk = 0;
    int64_t batch_size = 1;
    int64_t num_slots = 0;
    bool key_cache_by_channel = false;
};

LegacyDbmAttributes read_dbm_attributes(ov::AttributeVisitor& visitor) {
    LegacyDbmAttributes a;
    visitor.on_attribute("num_heads", a.num_heads);
    visitor.on_attribute("seqlen", a.seqlen);
    visitor.on_attribute("topk", a.topk);
    visitor.on_attribute("batch_size", a.batch_size);
    visitor.on_attribute("num_slots", a.num_slots);
    visitor.on_attribute("key_cache_by_channel", a.key_cache_by_channel);
    return a;
}

}  // namespace

ov::OutputVector DraftBlockMask::create_from_legacy(const ov::OutputVector& inputs, ov::AttributeVisitor& visitor) {
    // The legacy forms, port for port:
    //
    //   single source, attributes   : 3 [q_windows, k_windows, local_mask]
    //   dual source, attributes     : 4 [q_windows, k_ring_windows, k_cur_windows, local_mask]
    //   single source, runtime      : 5 [q_windows, k_windows, local_mask, seqlen, topk]
    //   dual source, runtime        : 6 [q_windows, k_ring_windows, k_cur_windows, local_mask, seqlen, topk]
    //   dual source, runtime + slots: 7 [..., local_mask, seqlen, topk, valid_slots]
    //
    // The canonical op keeps the same port count and order ("Scheme B"): the deserializer walks the XML `<input>`
    // `<port>` list by index and addresses `ovNode->input(index)`
    // (src/core/xml_util/src/xml_deserialize_util.cpp), so a node with fewer inputs than the legacy layer declared
    // throws "Input index out of range". `seqlen` therefore stays as a validated placeholder input, while the
    // execution semantics still derive the value from Nq / HW.
    const auto a = read_dbm_attributes(visitor);
    const size_t n = inputs.size();

    OPENVINO_ASSERT(n >= 3 && n <= 7, "legacy DraftBlockMask: unexpected ", n, " inputs.");

    std::shared_ptr<DraftBlockMask> node;
    switch (n) {
    case 7:  // dual source, runtime seqlen + topk + valid_slots
        node = std::make_shared<DraftBlockMask>(inputs[0],
                                                inputs[1],
                                                inputs[2],
                                                inputs[3],
                                                inputs[4],  // seqlen
                                                inputs[5],  // topk
                                                inputs[6],  // valid_slots
                                                a.num_heads,
                                                a.num_slots,
                                                a.batch_size,
                                                a.key_cache_by_channel);
        break;
    case 6:  // dual source, runtime seqlen + topk
        node = std::make_shared<DraftBlockMask>(inputs[0],
                                                inputs[1],
                                                inputs[2],
                                                inputs[3],
                                                inputs[4],  // seqlen
                                                inputs[5],  // topk
                                                a.num_heads,
                                                a.batch_size,
                                                a.key_cache_by_channel);
        break;
    case 5:  // single source, runtime seqlen + topk
        node = std::make_shared<DraftBlockMask>(inputs[0],
                                                inputs[1],
                                                inputs[2],
                                                inputs[3],  // seqlen
                                                inputs[4],  // topk
                                                a.num_heads,
                                                a.batch_size);
        break;
    case 4:  // dual source, attribute seqlen/topk
        node = std::make_shared<DraftBlockMask>(inputs[0],
                                                inputs[1],
                                                inputs[2],
                                                inputs[3],
                                                a.num_heads,
                                                a.seqlen,
                                                a.topk,
                                                a.batch_size,
                                                a.key_cache_by_channel);
        break;
    default:  // 3: single source, attribute seqlen/topk
        node = std::make_shared<DraftBlockMask>(inputs[0],
                                                inputs[1],
                                                inputs[2],
                                                a.num_heads,
                                                a.seqlen,
                                                a.topk,
                                                a.batch_size);
        break;
    }
    // Every attribute of the canonical node is explicit: num_heads/seqlen/topk/batch_size/num_slots/
    // key_cache_by_channel come from the legacy XML, and multisource/has_valid_slots are derived from the
    // legacy input count (the fork's serializer never wrote them).
    return node->outputs();
}

}  // namespace ov::op::extension::ve1
