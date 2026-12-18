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

namespace {

// Validates input rank. Dynamic rank always passes. Mirrors BlockSparseAttention's own file-local
// helper of the same name/contract.
void input_check(const ov::Node* node,
                 size_t idx,
                 std::string_view input_name,
                 std::initializer_list<ov::Rank> allowed_ranks) {
    const auto& rank = node->get_input_partial_shape(idx).rank();
    NODE_VALIDATION_CHECK(node,
                          rank.is_dynamic() || ov::util::is_rank_compatible_any_of(rank, allowed_ranks),
                          "Rank of `",
                          input_name,
                          "` input is not compatible with the expected rank, got: ",
                          rank,
                          ".");
}

}  // namespace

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
      m_batch_size(batch_size) {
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
      m_batch_size(batch_size) {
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
      m_key_cache_by_channel(key_cache_by_channel) {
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
      m_key_cache_by_channel(key_cache_by_channel) {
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
      m_key_cache_by_channel(key_cache_by_channel) {
    constructor_validate_and_infer_types();
}

void DraftBlockMask::validate_and_infer_types() {
    OV_OP_SCOPE(DraftBlockMask_validate_and_infer_types);

    const auto& input_size = get_input_size();
    NODE_VALIDATION_CHECK(this,
                          input_size == 3 || input_size == 4 || input_size == 5 || input_size == 6 || input_size == 7,
                          "DraftBlockMask expects 3, 4, 5, 6, or 7 inputs, but it has ",
                          input_size);
    NODE_VALIDATION_CHECK(this, m_num_heads > 0, "num_heads must be positive, got: ", m_num_heads);
    NODE_VALIDATION_CHECK(this, m_batch_size > 0, "batch_size must be positive, got: ", m_batch_size);

    // Dual-source (4/6/7-input) layout: [q_windows, k_ring_windows, k_cur_windows, local_mask
    // (, seqlen, topk(, valid_slots))] -- see the dual-source constructors' doc comments.
    const bool multisource = input_size == 4 || input_size == 6 || input_size == 7;
    const bool has_runtime_seqlen_topk = input_size == 5 || input_size == 6 || input_size == 7;
    const bool has_valid_slots = input_size == 7;
    const size_t mask_idx = multisource ? 3 : 2;

    // Form table (the single source of truth; DraftBlockMaskProvider::validate() enforces the identical table, see
    // docs/ops/draft_block_mask.md). Each input count is exactly one form; the attributes must agree with it:
    //   3/4 inputs (static seqlen/topk)   : seqlen > 0 and topk > 0, num_slots == 0
    //   5/6 inputs (runtime seqlen/topk)  : seqlen == -1 and topk == -1, num_slots == 0
    //   7 inputs (runtime + valid_slots)  : seqlen == -1 and topk == -1, num_slots > 0
    // A mismatch (e.g. 5 inputs with seqlen=4) is an inconsistent IR and is rejected instead of being ignored.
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
        const size_t seqlen_idx = multisource ? 4 : 3;
        const size_t topk_idx = multisource ? 5 : 4;
        input_check(this, seqlen_idx, "seqlen", {0, 1});
        input_check(this, topk_idx, "topk", {0, 1});
        for (const size_t idx : {seqlen_idx, topk_idx}) {
            const auto& t = get_input_element_type(idx);
            NODE_VALIDATION_CHECK(this,
                                  t.is_dynamic() || t == element::i32 || t == element::i64,
                                  "DraftBlockMask expects an i32 or i64 seqlen/topk element type.");
        }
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

    const auto input_shapes = ov::util::get_node_input_partial_shapes(*this);
    const auto output_shapes = shape_infer(this, input_shapes);
    set_output_type(0, element::boolean, output_shapes[0]);
}

bool DraftBlockMask::visit_attributes(AttributeVisitor& visitor) {
    OV_OP_SCOPE(DraftBlockMask_visit_attributes);
    visitor.on_attribute("num_heads", m_num_heads);
    // `seqlen`/`topk` are `-1` sentinels when this op was built via the runtime-input (5-input)
    // constructor -- still visited unconditionally for a stable serialization schema.
    visitor.on_attribute("seqlen", m_seqlen);
    visitor.on_attribute("topk", m_topk);
    visitor.on_attribute("batch_size", m_batch_size);
    // `num_slots` is `0` (meaningless) unless `has_valid_slots()` -- still visited unconditionally
    // for a stable serialization schema, same convention as `seqlen`/`topk`'s `-1` sentinel above.
    visitor.on_attribute("num_slots", m_num_slots);
    visitor.on_attribute("key_cache_by_channel", m_key_cache_by_channel);
    return true;
}

std::shared_ptr<ov::Node> DraftBlockMask::clone_with_new_inputs(const ov::OutputVector& new_args) const {
    OV_OP_SCOPE(DraftBlockMask_clone_with_new_inputs);
    check_new_args_count(this, new_args);
    switch (new_args.size()) {
    case 7:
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
    case 6:
        return std::make_shared<DraftBlockMask>(new_args.at(0),
                                                new_args.at(1),
                                                new_args.at(2),
                                                new_args.at(3),
                                                new_args.at(4),
                                                new_args.at(5),
                                                m_num_heads,
                                                m_batch_size,
                                                m_key_cache_by_channel);
    case 5:
        return std::make_shared<DraftBlockMask>(new_args.at(0),
                                                new_args.at(1),
                                                new_args.at(2),
                                                new_args.at(3),
                                                new_args.at(4),
                                                m_num_heads,
                                                m_batch_size);
    case 4:
        return std::make_shared<DraftBlockMask>(new_args.at(0),
                                                new_args.at(1),
                                                new_args.at(2),
                                                new_args.at(3),
                                                m_num_heads,
                                                m_seqlen,
                                                m_topk,
                                                m_batch_size,
                                                m_key_cache_by_channel);
    default:
        return std::make_shared<DraftBlockMask>(new_args.at(0),
                                                new_args.at(1),
                                                new_args.at(2),
                                                m_num_heads,
                                                m_seqlen,
                                                m_topk,
                                                m_batch_size);
    }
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
    OPENVINO_ASSERT((input_size == 3 || input_size == 4 || input_size == 5 || input_size == 6 || input_size == 7) &&
                    outputs.size() == 1);

    const bool multisource = input_size == 4 || input_size == 6 || input_size == 7;
    const bool has_runtime_seqlen_topk = input_size == 5 || input_size == 6 || input_size == 7;
    const bool has_valid_slots = input_size == 7;
    const size_t mask_idx = multisource ? 3 : 2;
    const size_t topk_idx = multisource ? 5 : 4;
    constexpr size_t valid_slots_idx = 6;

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
    // seqlen is always derived from Nq/HW, matching the GPU CM kernel's behavior -- the runtime
    // seqlen input is accepted for shape-inference purposes only and is never dereferenced here.
    // Nq == seqlen * HW is this op's hard invariant, so trusting a caller-supplied seqlen value as a
    // loop bound instead would risk out-of-bounds access on a mismatch.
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
