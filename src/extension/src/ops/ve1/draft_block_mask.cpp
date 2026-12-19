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
                               const Output<Node>& k_windows,
                               const Output<Node>& local_mask,
                               int64_t num_heads,
                               int64_t seqlen,
                               int64_t topk,
                               int64_t batch_size)
    : Op({q_windows, k_windows, local_mask}),
      m_num_heads(num_heads),
      m_seqlen(seqlen),
      m_topk(topk),
      m_batch_size(batch_size),
      m_multisource(false) {
    constructor_validate_and_infer_types();
}

DraftBlockMask::DraftBlockMask(const Output<Node>& q_windows,
                               const Output<Node>& k_windows,
                               const Output<Node>& local_mask,
                               const Output<Node>& seqlen,
                               const Output<Node>& topk,
                               int64_t num_heads,
                               int64_t batch_size)
    : Op({q_windows, k_windows, local_mask, seqlen, topk}),
      m_num_heads(num_heads),
      m_seqlen(-1),
      m_topk(-1),
      m_batch_size(batch_size),
      m_multisource(false) {
    constructor_validate_and_infer_types();
}

DraftBlockMask::DraftBlockMask(const Output<Node>& q_windows,
                               const Output<Node>& k_ring_windows,
                               const Output<Node>& k_cur_windows,
                               const Output<Node>& local_mask,
                               int64_t num_heads,
                               int64_t seqlen,
                               int64_t topk,
                               int64_t batch_size,
                               bool key_cache_by_channel)
    : Op({q_windows, k_ring_windows, k_cur_windows, local_mask}),
      m_num_heads(num_heads),
      m_seqlen(seqlen),
      m_topk(topk),
      m_batch_size(batch_size),
      m_key_cache_by_channel(key_cache_by_channel),
      m_multisource(true) {
    constructor_validate_and_infer_types();
}

DraftBlockMask::DraftBlockMask(const Output<Node>& q_windows,
                               const Output<Node>& k_ring_windows,
                               const Output<Node>& k_cur_windows,
                               const Output<Node>& local_mask,
                               const Output<Node>& seqlen,
                               const Output<Node>& topk,
                               int64_t num_heads,
                               int64_t batch_size,
                               bool key_cache_by_channel)
    : Op({q_windows, k_ring_windows, k_cur_windows, local_mask, seqlen, topk}),
      m_num_heads(num_heads),
      m_seqlen(-1),
      m_topk(-1),
      m_batch_size(batch_size),
      m_key_cache_by_channel(key_cache_by_channel),
      m_multisource(true) {
    constructor_validate_and_infer_types();
}

DraftBlockMask::DraftBlockMask(const Output<Node>& q_windows,
                               const Output<Node>& k_ring_windows,
                               const Output<Node>& k_cur_windows,
                               const Output<Node>& local_mask,
                               const Output<Node>& seqlen,
                               const Output<Node>& topk,
                               const Output<Node>& valid_slots,
                               int64_t num_heads,
                               int64_t num_slots,
                               int64_t batch_size,
                               bool key_cache_by_channel)
    : Op({q_windows, k_ring_windows, k_cur_windows, local_mask, seqlen, topk, valid_slots}),
      m_num_heads(num_heads),
      m_seqlen(-1),
      m_topk(-1),
      m_batch_size(batch_size),
      m_num_slots(num_slots),
      m_key_cache_by_channel(key_cache_by_channel),
      m_multisource(true),
      m_has_valid_slots(true) {
    constructor_validate_and_infer_types();
}

void DraftBlockMask::validate_and_infer_types() {
    OV_OP_SCOPE(DraftBlockMask_validate_and_infer_types);

    const auto& input_size = get_input_size();
    NODE_VALIDATION_CHECK(this,
                          input_size == SINGLE_ATTRIBUTES || input_size == DUAL_ATTRIBUTES ||
                              input_size == SINGLE_RUNTIME_SEQLEN_TOPK || input_size == DUAL_RUNTIME_SEQLEN_TOPK ||
                              input_size == DUAL_VALID_SLOTS,
                          "DraftBlockMask expects 3, 4, 5, 6 or 7 inputs, but it has ",
                          input_size);
    NODE_VALIDATION_CHECK(this, m_num_heads > 0, "num_heads must be positive, got: ", m_num_heads);
    NODE_VALIDATION_CHECK(this, m_batch_size > 0, "batch_size must be positive, got: ", m_batch_size);

    // The source shape and the valid_slots form are attributes, not an input-count guess:
    //   single source: [q_windows, k_windows, local_mask(, seqlen, topk)]
    //   dual source:   [q_windows, k_ring_windows, k_cur_windows, local_mask(, seqlen, topk(, valid_slots))]
    const bool multisource = m_multisource;
    const bool has_valid_slots = m_has_valid_slots;
    NODE_VALIDATION_CHECK(this,
                          !has_valid_slots || multisource,
                          "DraftBlockMask: has_valid_slots requires multisource.");
    const size_t attributes_form = multisource ? DUAL_ATTRIBUTES : SINGLE_ATTRIBUTES;
    const size_t runtime_form =
        multisource ? (has_valid_slots ? DUAL_VALID_SLOTS : DUAL_RUNTIME_SEQLEN_TOPK) : SINGLE_RUNTIME_SEQLEN_TOPK;
    const bool has_runtime_seqlen_topk = input_size == runtime_form;
    const size_t mask_idx = multisource ? 3 : 2;
    NODE_VALIDATION_CHECK(this,
                          input_size == attributes_form || has_runtime_seqlen_topk,
                          "DraftBlockMask: ",
                          input_size,
                          " inputs do not match the ",
                          multisource ? "dual-source" : "single-source",
                          has_valid_slots ? " valid_slots" : "",
                          " form (expected ",
                          attributes_form,
                          " or ",
                          runtime_form,
                          ").");

    // Form table (the single source of truth; DraftBlockMaskProvider::validate() enforces the identical table, see
    // docs/ops/draft_block_mask.md). Each input count is exactly one form; the attributes must agree with it:
    //   3/4 inputs (static topk)      : seqlen > 0 and topk > 0, num_slots == 0
    //   5/6 inputs (runtime topk)     : seqlen == -1 and topk == -1, num_slots == 0
    //   7 inputs (runtime + slots)    : seqlen == -1 and topk == -1, num_slots > 0
    // A mismatch (e.g. 5 inputs with seqlen=4) is an inconsistent IR and is rejected instead of being ignored.
    // The runtime `seqlen` input is a compatibility placeholder: it is validated (rank and dtype) but the execution
    // semantics derive the value from Nq / HW. See docs/ops/draft_block_mask.md ("Scheme B").
    const size_t seqlen_idx = multisource ? 4 : 3;
    const size_t topk_idx = multisource ? 5 : 4;
    if (!has_runtime_seqlen_topk) {
        NODE_VALIDATION_CHECK(this, m_seqlen > 0, "seqlen must be positive, got: ", m_seqlen);
        NODE_VALIDATION_CHECK(this, m_topk > 0, "topk must be positive, got: ", m_topk);
    } else {
        NODE_VALIDATION_CHECK(this,
                              m_seqlen == -1 && m_topk == -1,
                              "DraftBlockMask: the runtime seqlen/topk forms (5/6/7 inputs) require the seqlen and "
                              "topk attributes to be -1, got seqlen=",
                              m_seqlen,
                              ", topk=",
                              m_topk);
        input_check(this, seqlen_idx, "seqlen", {0, 1});
        const auto& st = get_input_element_type(seqlen_idx);
        NODE_VALIDATION_CHECK(this,
                              st.is_dynamic() || st == element::i32 || st == element::i64,
                              "DraftBlockMask expects an i32 or i64 seqlen element type.");
        input_check(this, topk_idx, "topk", {0, 1});
        const auto& t = get_input_element_type(topk_idx);
        NODE_VALIDATION_CHECK(this,
                              t.is_dynamic() || t == element::i32 || t == element::i64,
                              "DraftBlockMask expects an i32 or i64 topk element type.");
    }

    // int8 KV-cache: `k_ring_windows` (the persistent K-cache source) may be `u8` instead of
    // floating-point, for the `has_valid_slots()` form only -- the GPU kernel packs a
    // per-(token, kv_head) affine scale/zero-point pair directly into the tail of each `u8` entry's
    // own (enlarged) last dimension (mirrors BlockSparseAttention's identical compressed-cache
    // convention; see that op's validate_and_infer_types() doc comment). Detected purely from
    // dtype. When compressed, `k_ring_windows` is additionally the RAW (unwindowed) cache tensor
    // `[1, Lk_cache, Hkv, E(+4)]` rather than the externally pre-windowed `[Nk_ring, block_s, D]`
    // view the fp16 path uses -- once scale/zp live inside the tensor, a generic Reshape can no
    // longer safely sit between FlashVSR's RemoteTensor-bound cache Parameter and this op, so the
    // CM kernel does its own window-index arithmetic instead (see draft_block_mask_pool.cm).
    // Compressed-or-not is dtype-driven; which affine quantization GRANULARITY applies (BY_TOKEN vs
    // BY_CHANNEL) is a separate attribute (`m_key_cache_by_channel`/`get_key_cache_by_channel()`),
    // mirroring BlockSparseAttention's identical split.
    const bool compressed = multisource && get_input_element_type(1) == element::u8;
    NODE_VALIDATION_CHECK(this,
                          !compressed || has_valid_slots,
                          "DraftBlockMask: int8 k_ring_windows is only supported together with "
                          "has_valid_slots() (the 7-input form).");

    NODE_VALIDATION_CHECK(this,
                          has_valid_slots || m_num_slots == 0,
                          "DraftBlockMask: num_slots is only meaningful for the 7-input (valid_slots) form and must be "
                          "0 otherwise, got: ",
                          m_num_slots);
    if (has_valid_slots) {
        NODE_VALIDATION_CHECK(this, m_num_slots > 0, "num_slots must be positive, got: ", m_num_slots);
        constexpr size_t valid_slots_idx = 6;
        input_check(this, valid_slots_idx, "valid_slots", {0, 1});
        const auto& t = get_input_element_type(valid_slots_idx);
        NODE_VALIDATION_CHECK(this,
                              t.is_dynamic() || t == element::i32 || t == element::i64,
                              "DraftBlockMask expects an i32 or i64 valid_slots element type.");
        const auto& k_ring_shape = get_input_partial_shape(1);
        if (!compressed) {
            if (k_ring_shape.rank().is_static() && k_ring_shape[0].is_static()) {
                NODE_VALIDATION_CHECK(this,
                                      k_ring_shape[0].get_length() % m_num_slots == 0,
                                      "DraftBlockMask: k_ring_windows block count (",
                                      k_ring_shape[0],
                                      ") must be divisible by num_slots (",
                                      m_num_slots,
                                      ").");
            }
        } else {
            // Raw-cache form: Nk_ring is derived (Lk_cache / block_s, block_s = q_windows' own
            // dim 1), not read directly off k_ring_windows' own shape -- see shape_infer()'s
            // identical derivation.
            const auto& q_shape = get_input_partial_shape(0);
            if (k_ring_shape.rank().is_static() && k_ring_shape.rank().get_length() == 4 &&
                k_ring_shape[1].is_static() && q_shape.rank().is_static() && q_shape[1].is_static()) {
                const int64_t block_s = q_shape[1].get_length();
                NODE_VALIDATION_CHECK(this, block_s > 0, "DraftBlockMask: q_windows block_s must be positive.");
                const int64_t lk_cache = k_ring_shape[1].get_length();
                NODE_VALIDATION_CHECK(this,
                                      lk_cache % block_s == 0,
                                      "DraftBlockMask: k_ring_windows Lk_cache (",
                                      lk_cache,
                                      ") must be divisible by block_s (",
                                      block_s,
                                      ").");
                const int64_t nk_ring = lk_cache / block_s;
                NODE_VALIDATION_CHECK(this,
                                      nk_ring % m_num_slots == 0,
                                      "DraftBlockMask: k_ring_windows derived block count (",
                                      nk_ring,
                                      ") must be divisible by num_slots (",
                                      m_num_slots,
                                      ").");
            }
        }
    }

    const auto& q_type = get_input_element_type(0);
    element::Type merged_type = q_type;
    NODE_VALIDATION_CHECK(this,
                          q_type.is_dynamic() || q_type.is_real(),
                          "DraftBlockMask expects a floating-point q_windows element type.");
    if (!multisource) {
        NODE_VALIDATION_CHECK(this,
                              element::Type::merge(merged_type, q_type, get_input_element_type(1)),
                              "q_windows and k_windows must have the same element type.");
    } else {
        if (!compressed) {
            NODE_VALIDATION_CHECK(this,
                                  element::Type::merge(merged_type, merged_type, get_input_element_type(1)),
                                  "q_windows and k_ring_windows must have the same element type.");
        }
        NODE_VALIDATION_CHECK(this,
                              element::Type::merge(merged_type, merged_type, get_input_element_type(2)),
                              "q_windows and k_cur_windows must have the same element type.");
    }

    // `element::u8` is accepted alongside `element::boolean`: mirrors BlockSparseAttention's own
    // dual-accept precedent -- plugins (e.g. intel_gpu's ConvertPrecision pass) may rewrite `boolean`
    // mask edges to `u8` ahead of this op's own validation, and both types share the same
    // one-byte-per-element 0/1 layout the reference/GPU kernels read as raw bytes.
    const auto& mask_type = get_input_element_type(mask_idx);
    NODE_VALIDATION_CHECK(this,
                          mask_type.is_dynamic() || mask_type == element::boolean || mask_type == element::u8,
                          "DraftBlockMask expects a boolean (or u8) local_mask element type.");

    const auto input_shapes = node_input_partial_shapes(*this);
    const auto output_shapes = shape_infer(this, input_shapes);
    set_output_type(0, element::boolean, output_shapes[0]);
}

bool DraftBlockMask::visit_attributes(AttributeVisitor& visitor) {
    OV_OP_SCOPE(DraftBlockMask_visit_attributes);
    visitor.on_attribute("num_heads", m_num_heads);
    // `seqlen`/`topk` are `-1` sentinels when this op was built via a runtime-`topk` constructor --
    // still visited unconditionally for a stable serialization schema.
    visitor.on_attribute("seqlen", m_seqlen);
    visitor.on_attribute("topk", m_topk);
    visitor.on_attribute("batch_size", m_batch_size);
    // `num_slots` is `0` (meaningless) unless `has_valid_slots()` -- still visited unconditionally
    // for a stable serialization schema, same convention as `seqlen`/`topk`'s `-1` sentinel above.
    visitor.on_attribute("num_slots", m_num_slots);
    visitor.on_attribute("key_cache_by_channel", m_key_cache_by_channel);
    // The source shape and the valid_slots form, so that a node read back from an IR knows which layout its inputs
    // follow (the input count alone is ambiguous, see is_multisource()).
    visitor.on_attribute("multisource", m_multisource);
    visitor.on_attribute("has_valid_slots", m_has_valid_slots);
    return true;
}

std::shared_ptr<ov::Node> DraftBlockMask::clone_with_new_inputs(const ov::OutputVector& new_args) const {
    OV_OP_SCOPE(DraftBlockMask_clone_with_new_inputs);
    check_new_args_count(this, new_args);
    // The form is carried by the attributes; within a form the input count selects the runtime-`seqlen`+`topk` variant.
    if (m_has_valid_slots) {
        return std::make_shared<DraftBlockMask>(new_args.at(0),
                                                new_args.at(1),
                                                new_args.at(2),
                                                new_args.at(3),
                                                new_args.at(4),
                                                new_args.at(5),
                                                new_args.at(6),
                                                m_num_heads,
                                                m_num_slots,
                                                m_batch_size,
                                                m_key_cache_by_channel);
    }
    if (m_multisource) {
        if (new_args.size() == DUAL_RUNTIME_SEQLEN_TOPK) {
            return std::make_shared<DraftBlockMask>(new_args.at(0),
                                                    new_args.at(1),
                                                    new_args.at(2),
                                                    new_args.at(3),
                                                    new_args.at(4),
                                                    new_args.at(5),
                                                    m_num_heads,
                                                    m_batch_size,
                                                    m_key_cache_by_channel);
        }
        return std::make_shared<DraftBlockMask>(new_args.at(0),
                                                new_args.at(1),
                                                new_args.at(2),
                                                new_args.at(3),
                                                m_num_heads,
                                                m_seqlen,
                                                m_topk,
                                                m_batch_size,
                                                m_key_cache_by_channel);
    }
    if (new_args.size() == SINGLE_RUNTIME_SEQLEN_TOPK) {
        return std::make_shared<DraftBlockMask>(new_args.at(0),
                                                new_args.at(1),
                                                new_args.at(2),
                                                new_args.at(3),
                                                new_args.at(4),
                                                m_num_heads,
                                                m_batch_size);
    }
    return std::make_shared<DraftBlockMask>(new_args.at(0),
                                            new_args.at(1),
                                            new_args.at(2),
                                            m_num_heads,
                                            m_seqlen,
                                            m_topk,
                                            m_batch_size);
}



bool DraftBlockMask::has_evaluate() const {
    OV_OP_SCOPE(DraftBlockMask_has_evaluate);
    // No CPU reference for the int8-cache (k_ring_windows is u8, packed with embedded scale/zp, and
    // -- when compressed -- the raw unwindowed cache rather than a [Nk,block_s,D] view) -- mirrors
    // BlockSparseAttention::has_evaluate()'s identical guard.
    if (get_input_size() >= 4 && get_input_element_type(1) == element::u8) {
        return false;
    }
    switch (get_input_element_type(0)) {
    case element::f32:
    case element::f16:
    case element::bf16:
        return true;
    default:
        return false;
    }
}
namespace {
// Dual-source evaluate() support: logically concatenates k_ring_windows+k_cur_windows along the
// window axis into a temporary contiguous buffer, then defers to the single-source reference --
// mirrors BlockSparseAttention::evaluate()'s own dual-source handling and the aboutSHW multisource
// test suite's oracle construction (pool each source independently, concatenate only the small
// pooled result -- here the "concatenation" is of the raw windows themselves since this op does its
// own pooling internally, but the effect for a CPU reference is the same: a correctness oracle, not
// the GPU kernel's actual zero-copy execution path).
template <typename T>
std::vector<T> concat_k_windows(const ov::Tensor& k_ring, const ov::Tensor& k_cur, size_t block_s, size_t D) {
    const size_t Nk_ring = k_ring.get_shape()[0];
    const size_t Nk_cur = k_cur.get_shape()[0];
    std::vector<T> out((Nk_ring + Nk_cur) * block_s * D);
    std::copy_n(k_ring.data<const T>(), Nk_ring * block_s * D, out.data());
    std::copy_n(k_cur.data<const T>(), Nk_cur * block_s * D, out.data() + Nk_ring * block_s * D);
    return out;
}
}  // namespace

bool DraftBlockMask::evaluate(ov::TensorVector& outputs, const ov::TensorVector& inputs) const {
    OV_OP_SCOPE(DraftBlockMask_evaluate);
    const auto input_size = inputs.size();
    OPENVINO_ASSERT((input_size == SINGLE_ATTRIBUTES || input_size == DUAL_ATTRIBUTES ||
                     input_size == SINGLE_RUNTIME_SEQLEN_TOPK || input_size == DUAL_RUNTIME_SEQLEN_TOPK ||
                     input_size == DUAL_VALID_SLOTS) &&
                        outputs.size() == 1,
                    "DraftBlockMask::evaluate: unexpected input count");

    const bool multisource = m_multisource;
    const bool has_valid_slots = m_has_valid_slots;
    const bool has_runtime_seqlen_topk =
        input_size == (multisource ? (has_valid_slots ? DUAL_VALID_SLOTS : DUAL_RUNTIME_SEQLEN_TOPK)
                                   : SINGLE_RUNTIME_SEQLEN_TOPK);
    const size_t mask_idx = multisource ? 3 : 2;
    // `seqlen_idx` / `topk_idx` are indexed unconditionally so that the runtime forms of every input count differ by
    // exactly the same table as validate_and_infer_types(); `seqlen` itself is a compatibility placeholder (see below).
    const size_t seqlen_idx = multisource ? 4 : 3;
    const size_t topk_idx = multisource ? 5 : 4;
    constexpr size_t valid_slots_idx = 6;
    (void)seqlen_idx;  // a compatibility placeholder: the value is derived from Nq / HW, never read

    const auto& q_shape = inputs[0].get_shape();  // [Nq, block_s, D]
    const size_t Nq = q_shape[0];
    const size_t block_s = q_shape[1];
    const size_t D = q_shape[2];
    const size_t Nk = multisource ? (inputs[1].get_shape()[0] + inputs[2].get_shape()[0]) : inputs[1].get_shape()[0];
    const size_t num_heads = static_cast<size_t>(m_num_heads);
    const size_t batch_size = static_cast<size_t>(m_batch_size);

    const auto& mask_shape = inputs[mask_idx].get_shape();  // [HW, HW]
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
    // seqlen is always derived from Nq/HW, matching the GPU CM kernel's behavior. The runtime `seqlen` input is a
    // compatibility placeholder only (it keeps the legacy "extension" IR's port count and order, see
    // docs/ops/draft_block_mask.md): Nq == seqlen * HW is this op's hard invariant, so a caller-supplied value could
    // only ever be validated and then ignored.
    const size_t seqlen = HW == 0 ? 0 : Nq / HW;

    // Reads a rank-{0,1} i32/i64 scalar tensor's single value.
    const auto read_scalar = [](const ov::Tensor& t) -> size_t {
        return t.get_element_type() == element::i32 ? static_cast<size_t>(*t.data<const int32_t>())
                                                    : static_cast<size_t>(*t.data<const int64_t>());
    };
    const size_t topk = has_runtime_seqlen_topk ? read_scalar(inputs[topk_idx]) : static_cast<size_t>(m_topk);

    // `ring_window_count`/`valid_ring_windows`: see draft_block_mask.hpp's `has_valid_slots()` doc
    // comment -- both stay `0` (meaning "no ring masking") unless this op was built via the
    // `valid_slots`-accepting constructor.
    size_t ring_window_count = 0;
    size_t valid_ring_windows = 0;
    if (has_valid_slots) {
        ring_window_count = inputs[1].get_shape()[0];  // Nk_ring
        const size_t num_slots = static_cast<size_t>(m_num_slots);
        const size_t windows_per_slot = num_slots > 0 ? ring_window_count / num_slots : 0;
        const size_t valid_slots = read_scalar(inputs[valid_slots_idx]);
        valid_ring_windows = valid_slots * windows_per_slot;
    }

    outputs[0].set_shape({batch_size, num_heads, Nq, Nk});

    const char* local_mask = inputs[mask_idx].data<const char>();
    char* out = outputs[0].data<char>();

    switch (inputs[0].get_element_type()) {
    case element::f32: {
        using T = element_type_traits<element::f32>::value_type;
        const std::vector<T> k_cat =
            multisource ? concat_k_windows<T>(inputs[1], inputs[2], block_s, D) : std::vector<T>{};
        reference::draft_block_mask<T>(inputs[0].data<const T>(),
                                       multisource ? k_cat.data() : inputs[1].data<const T>(),
                                       local_mask,
                                       out,
                                       Nq,
                                       Nk,
                                       block_s,
                                       D,
                                       num_heads,
                                       HW,
                                       seqlen,
                                       topk,
                                       batch_size,
                                       ring_window_count,
                                       valid_ring_windows);
        return true;
    }
    case element::f16: {
        using T = element_type_traits<element::f16>::value_type;
        const std::vector<T> k_cat =
            multisource ? concat_k_windows<T>(inputs[1], inputs[2], block_s, D) : std::vector<T>{};
        reference::draft_block_mask<T>(inputs[0].data<const T>(),
                                       multisource ? k_cat.data() : inputs[1].data<const T>(),
                                       local_mask,
                                       out,
                                       Nq,
                                       Nk,
                                       block_s,
                                       D,
                                       num_heads,
                                       HW,
                                       seqlen,
                                       topk,
                                       batch_size,
                                       ring_window_count,
                                       valid_ring_windows);
        return true;
    }
    case element::bf16: {
        using T = element_type_traits<element::bf16>::value_type;
        const std::vector<T> k_cat =
            multisource ? concat_k_windows<T>(inputs[1], inputs[2], block_s, D) : std::vector<T>{};
        reference::draft_block_mask<T>(inputs[0].data<const T>(),
                                       multisource ? k_cat.data() : inputs[1].data<const T>(),
                                       local_mask,
                                       out,
                                       Nq,
                                       Nk,
                                       block_s,
                                       D,
                                       num_heads,
                                       HW,
                                       seqlen,
                                       topk,
                                       batch_size,
                                       ring_window_count,
                                       valid_ring_windows);
        return true;
    }
    default:
        return false;
    }
}

}  // namespace ov::op::extension::ve1
