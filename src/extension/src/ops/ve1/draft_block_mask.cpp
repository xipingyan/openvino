// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/extension/dev/ops/ve1/draft_block_mask.hpp"

#include <algorithm>
#include <vector>

#include "openvino/core/type/element_type_traits.hpp"
#include "openvino/core/validation_util.hpp"
#include "ops/common/draft_block_mask_shape_inference.hpp"
#include "ops/common/shape_infer_utils.hpp"
#include "ops/reference/draft_block_mask.hpp"

namespace ov::op::extension::ve1 {

DraftBlockMask::DraftBlockMask(const Output<Node>& q_windows,
                               const Output<Node>& k_ring_windows,
                               const Output<Node>& k_cur_windows,
                               const Output<Node>& local_mask,
                               const Output<Node>& topk,
                               const Output<Node>& valid_slots,
                               int64_t num_heads,
                               int64_t num_slots,
                               const std::string& k_ring_layout)
    : Op({q_windows, k_ring_windows, k_cur_windows, local_mask, topk, valid_slots}),
      m_num_heads(num_heads),
      m_num_slots(num_slots),
    m_k_ring_layout(k_ring_layout) {
    constructor_validate_and_infer_types();
}

// LEGACY WORKAROUND: the ignored legacy `seqlen` input is only carried, never read (not even validated).
DraftBlockMask::DraftBlockMask(const Output<Node>& q_windows,
                               const Output<Node>& k_ring_windows,
                               const Output<Node>& k_cur_windows,
                               const Output<Node>& local_mask,
                               const Output<Node>& topk,
                               const Output<Node>& valid_slots,
                               const Output<Node>& seqlen,
                               int64_t num_heads,
                               int64_t num_slots,
                               const std::string& k_ring_layout)
    : Op({q_windows, k_ring_windows, k_cur_windows, local_mask, topk, valid_slots, seqlen}),
      m_num_heads(num_heads),
      m_num_slots(num_slots),
      m_k_ring_layout(k_ring_layout) {
    constructor_validate_and_infer_types();
}

void DraftBlockMask::validate_and_infer_types() {
    OV_OP_SCOPE(DraftBlockMask_validate_and_infer_types);

    // LEGACY WORKAROUND: a node upgraded from a 7-port legacy IR has the extra, ignored `seqlen` input (kLegacyInputs).
    NODE_VALIDATION_CHECK(this,
                          get_input_size() == kInputs || get_input_size() == kLegacyInputs,
                          "DraftBlockMask expects 6 inputs (q_windows, k_ring_windows, k_cur_windows, local_mask, "
                          "topk, valid_slots) -- or 7 with the ignored legacy seqlen input -- but it has ",
                          get_input_size());
    NODE_VALIDATION_CHECK(this, m_num_heads > 0, "num_heads must be positive, got: ", m_num_heads);
    NODE_VALIDATION_CHECK(this, m_num_slots > 0, "num_slots must be positive, got: ", m_num_slots);
    NODE_VALIDATION_CHECK(this,
                          m_k_ring_layout == kLayoutUncompressed || m_k_ring_layout == kLayoutU8ByToken ||
                              m_k_ring_layout == kLayoutU8ByChannel,
                          "DraftBlockMask: k_ring_layout must be '",
                          kLayoutUncompressed,
                          "', '",
                          kLayoutU8ByToken,
                          "' or '",
                          kLayoutU8ByChannel,
                          "', got: '",
                          m_k_ring_layout,
                          "'.");

    // The runtime scalars: `topk` and `valid_slots`.
    const std::pair<size_t, const char*> scalar_inputs[] = {{TOPK, "topk"}, {VALID_SLOTS, "valid_slots"}};
    for (const auto& [idx, name] : scalar_inputs) {
        input_check(this, idx, name, {0, 1});
        const auto& t = get_input_element_type(idx);
        NODE_VALIDATION_CHECK(this,
                              t.is_dynamic() || t == element::i32 || t == element::i64,
                              "DraftBlockMask expects an i32 or i64 ",
                              name,
                              " element type.");
    }

    // k_ring_windows (the persistent K-cache source): either the pre-windowed floating-point view `[Nk_ring,
    // block_s, D]` ("uncompressed") or, for the int8 KV-cache, the RAW (unwindowed) cache `[1, Lk_cache, Hkv, E(+meta)]`
    // of type `u8` whose per-(token, kv_head) affine scale/zero-point pair is packed into the tail of its own
    // (enlarged) last dimension ("u8_by_token" / "u8_by_channel", the granularity PagedAttention calls
    // `is_key_by_channel`). Once scale/zp live inside the tensor, a generic Reshape can no longer safely sit between
    // FlashVSR's RemoteTensor-bound cache Parameter and this op, so the CM kernel does its own window-index arithmetic
    // (see draft_block_mask_pool.cm). The layout is an explicit attribute: it is never guessed from dtype or rank.
    const bool compressed = is_k_ring_compressed();
    const auto& k_ring_type = get_input_element_type(K_RING);
    const auto& k_ring_rank = get_input_partial_shape(K_RING).rank();
    NODE_VALIDATION_CHECK(this,
                          !(k_ring_rank.is_static() && k_ring_rank.get_length() == 4) || k_ring_type.is_dynamic() ||
                              k_ring_type == element::u8,
                          "DraftBlockMask: a rank-4 k_ring_windows (the raw int8 cache) must be u8, got ",
                          k_ring_type,
                          ".");
    NODE_VALIDATION_CHECK(this,
                          !compressed || k_ring_type.is_dynamic() || k_ring_type == element::u8,
                          "DraftBlockMask: k_ring_layout '",
                          m_k_ring_layout,
                          "' requires a u8 k_ring_windows, got ",
                          k_ring_type,
                          ".");

    const auto& q_type = get_input_element_type(Q_WINDOWS);
    element::Type merged_type = q_type;
    NODE_VALIDATION_CHECK(this,
                          q_type.is_dynamic() || q_type.is_real(),
                          "DraftBlockMask expects a floating-point q_windows element type.");
    if (!compressed) {
        NODE_VALIDATION_CHECK(this,
                              element::Type::merge(merged_type, merged_type, k_ring_type),
                              "q_windows and k_ring_windows must have the same element type.");
    }
    NODE_VALIDATION_CHECK(this,
                          element::Type::merge(merged_type, merged_type, get_input_element_type(K_CUR)),
                          "q_windows and k_cur_windows must have the same element type.");

    // `element::u8` is accepted alongside `element::boolean`: mirrors BlockSparseAttention's own
    // dual-accept precedent -- plugins (e.g. intel_gpu's ConvertPrecision pass) may rewrite `boolean`
    // mask edges to `u8` ahead of this op's own validation, and both types share the same
    // one-byte-per-element 0/1 layout the reference/GPU kernels read as raw bytes.
    const auto& mask_type = get_input_element_type(LOCAL_MASK);
    NODE_VALIDATION_CHECK(this,
                          mask_type.is_dynamic() || mask_type == element::boolean || mask_type == element::u8,
                          "DraftBlockMask expects a boolean (or u8) local_mask element type.");

    const auto output_shapes = shape_infer(this, node_input_partial_shapes(*this));
    set_output_type(0, element::boolean, output_shapes[0]);
}

bool DraftBlockMask::visit_attributes(AttributeVisitor& visitor) {
    OV_OP_SCOPE(DraftBlockMask_visit_attributes);
    visitor.on_attribute("num_heads", m_num_heads);
    visitor.on_attribute("num_slots", m_num_slots);
    visitor.on_attribute("k_ring_layout", m_k_ring_layout);
    return true;
}

std::shared_ptr<ov::Node> DraftBlockMask::clone_with_new_inputs(const ov::OutputVector& new_args) const {
    OV_OP_SCOPE(DraftBlockMask_clone_with_new_inputs);
    // LEGACY WORKAROUND: a 6- or 7-input node is cloned as it is (the legacy `seqlen` input is carried over).
    check_new_args_count(this, new_args);
    if (new_args.size() == kLegacyInputs) {
        return std::make_shared<DraftBlockMask>(new_args.at(Q_WINDOWS),
                                                new_args.at(K_RING),
                                                new_args.at(K_CUR),
                                                new_args.at(LOCAL_MASK),
                                                new_args.at(TOPK),
                                                new_args.at(VALID_SLOTS),
                                                new_args.at(kLegacyInputs - 1),
                                                m_num_heads,
                                                m_num_slots,
                                                m_k_ring_layout);
    }
    return std::make_shared<DraftBlockMask>(new_args.at(Q_WINDOWS),
                                            new_args.at(K_RING),
                                            new_args.at(K_CUR),
                                            new_args.at(LOCAL_MASK),
                                            new_args.at(TOPK),
                                            new_args.at(VALID_SLOTS),
                                            m_num_heads,
                                            m_num_slots,
                                            m_k_ring_layout);
}

bool DraftBlockMask::has_evaluate() const {
    OV_OP_SCOPE(DraftBlockMask_has_evaluate);
    // No CPU reference for the int8 cache (k_ring_windows is u8, packed with embedded scale/zp, and the raw
    // unwindowed cache rather than a [Nk,block_s,D] view) -- mirrors BlockSparseAttention's former identical guard.
    if (is_k_ring_compressed()) {
        return false;
    }
    switch (get_input_element_type(Q_WINDOWS)) {
    case element::f32:
    case element::f16:
    case element::bf16:
        return true;
    default:
        return false;
    }
}

namespace {
// evaluate() support: logically concatenates k_ring_windows+k_cur_windows along the window axis into a temporary
// contiguous buffer, then defers to the single-source reference -- mirrors the aboutSHW multisource test suite's oracle
// construction (pool each source independently, concatenate only the small pooled result -- here the "concatenation"
// is of the raw windows themselves since this op does its own pooling internally, but the effect for a CPU reference
// is the same: a correctness oracle, not the GPU kernel's actual zero-copy execution path).
template <typename T>
std::vector<T> concat_k_windows(const ov::Tensor& k_ring, const ov::Tensor& k_cur, size_t block_s, size_t D) {
    const size_t Nk_ring = k_ring.get_shape()[0];
    const size_t Nk_cur = k_cur.get_shape()[0];
    std::vector<T> out((Nk_ring + Nk_cur) * block_s * D);
    std::copy_n(k_ring.data<const T>(), Nk_ring * block_s * D, out.data());
    std::copy_n(k_cur.data<const T>(), Nk_cur * block_s * D, out.data() + Nk_ring * block_s * D);
    return out;
}

template <typename T>
void evaluate_draft_block_mask(const ov::TensorVector& inputs,
                               ov::Tensor& output,
                               size_t block_s,
                               size_t D,
                               size_t Nq,
                               size_t Nk,
                               size_t num_heads,
                               size_t HW,
                               size_t topk,
                               size_t ring_window_count,
                               size_t valid_ring_windows) {
    const std::vector<T> k_cat = concat_k_windows<T>(inputs[DraftBlockMask::K_RING],
                                                     inputs[DraftBlockMask::K_CUR],
                                                     block_s,
                                                     D);
    // seqlen is always derived from Nq/HW, matching the GPU CM kernel's behavior; the mask carries one batch slice.
    reference::draft_block_mask<T>(inputs[DraftBlockMask::Q_WINDOWS].data<const T>(),
                                   k_cat.data(),
                                   inputs[DraftBlockMask::LOCAL_MASK].data<const char>(),
                                   output.data<char>(),
                                   Nq,
                                   Nk,
                                   block_s,
                                   D,
                                   num_heads,
                                   HW,
                                   HW == 0 ? 0 : Nq / HW,
                                   topk,
                                   1,
                                   ring_window_count,
                                   valid_ring_windows);
}
}  // namespace

bool DraftBlockMask::evaluate(ov::TensorVector& outputs, const ov::TensorVector& inputs) const {
    OV_OP_SCOPE(DraftBlockMask_evaluate);
    // LEGACY WORKAROUND: inputs beyond kInputs (the ignored legacy `seqlen`) are never read.
    OPENVINO_ASSERT((inputs.size() == kInputs || inputs.size() == kLegacyInputs) && outputs.size() == 1,
                    "DraftBlockMask::evaluate: unexpected input count");

    const auto& q_shape = inputs[Q_WINDOWS].get_shape();  // [Nq, block_s, D]
    const size_t Nq = q_shape[0];
    const size_t block_s = q_shape[1];
    const size_t D = q_shape[2];
    const size_t Nk_ring = inputs[K_RING].get_shape()[0];
    const size_t Nk = Nk_ring + inputs[K_CUR].get_shape()[0];
    const size_t num_heads = static_cast<size_t>(m_num_heads);

    const auto& mask_shape = inputs[LOCAL_MASK].get_shape();  // [HW, HW]
    OPENVINO_ASSERT(mask_shape.size() == 2 && mask_shape[0] == mask_shape[1],
                    "DraftBlockMask::evaluate: local_mask must be square, got shape ",
                    mask_shape,
                    ".");
    const size_t HW = mask_shape[0];
    OPENVINO_ASSERT(HW == 0 ? Nq == 0 : Nq % HW == 0,
                    "DraftBlockMask::evaluate: q_windows block count (",
                    Nq,
                    ") must be a multiple of local_mask's HW (",
                    HW,
                    ").");

    // Reads a rank-{0,1} i32/i64 scalar tensor's single value.
    const auto read_scalar = [](const ov::Tensor& t) -> int64_t {
        return t.get_element_type() == element::i32 ? static_cast<int64_t>(*t.data<const int32_t>())
                                                    : *t.data<const int64_t>();
    };
    const int64_t topk_val = read_scalar(inputs[TOPK]);
    OPENVINO_ASSERT(topk_val >= 0, "DraftBlockMask::evaluate: topk (", topk_val, ") must be non-negative.");
    const size_t topk = static_cast<size_t>(topk_val);

    // `valid_slots` is a runtime value: a negative one would wrap around as an unsigned window count, and one beyond
    // num_slots would claim ring windows that do not exist -- both silently corrupt the mask, so they are rejected.
    const int64_t valid_slots = read_scalar(inputs[VALID_SLOTS]);
    OPENVINO_ASSERT(valid_slots >= 0 && valid_slots <= m_num_slots,
                    "DraftBlockMask::evaluate: valid_slots (",
                    valid_slots,
                    ") must be in [0, num_slots=",
                    m_num_slots,
                    "].");
    const size_t windows_per_slot = Nk_ring / static_cast<size_t>(m_num_slots);
    const size_t valid_ring_windows = static_cast<size_t>(valid_slots) * windows_per_slot;

    outputs[0].set_shape({1, num_heads, Nq, Nk});

    switch (inputs[Q_WINDOWS].get_element_type()) {
    case element::f32:
        evaluate_draft_block_mask<element_type_traits<element::f32>::value_type>(inputs,
                                                                                 outputs[0],
                                                                                 block_s,
                                                                                 D,
                                                                                 Nq,
                                                                                 Nk,
                                                                                 num_heads,
                                                                                 HW,
                                                                                 topk,
                                                                                 Nk_ring,
                                                                                 valid_ring_windows);
        return true;
    case element::f16:
        evaluate_draft_block_mask<element_type_traits<element::f16>::value_type>(inputs,
                                                                                 outputs[0],
                                                                                 block_s,
                                                                                 D,
                                                                                 Nq,
                                                                                 Nk,
                                                                                 num_heads,
                                                                                 HW,
                                                                                 topk,
                                                                                 Nk_ring,
                                                                                 valid_ring_windows);
        return true;
    case element::bf16:
        evaluate_draft_block_mask<element_type_traits<element::bf16>::value_type>(inputs,
                                                                                  outputs[0],
                                                                                  block_s,
                                                                                  D,
                                                                                  Nq,
                                                                                  Nk,
                                                                                  num_heads,
                                                                                  HW,
                                                                                  topk,
                                                                                  Nk_ring,
                                                                                  valid_ring_windows);
        return true;
    default:
        return false;
    }
}

}  // namespace ov::op::extension::ve1
