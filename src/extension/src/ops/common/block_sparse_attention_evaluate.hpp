// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
#pragma once

#include <algorithm>
#include <vector>

#include "openvino/core/except.hpp"
#include "openvino/core/type/element_type_traits.hpp"
#include "openvino/runtime/tensor.hpp"
#include "ops/reference/block_sparse_attention.hpp"

namespace ov::op::extension::ve1 {

// Host reference execution shared by the read-only attention ops: BlockSparseAttention (5 inputs, single source) and
// DualSourceBlockSparseAttention (7 inputs, dual source). Both carry a mandatory `scale` as the last input.
//
// The dual-source form logically concatenates cache+cur along the sequence axis into a temporary contiguous buffer and
// defers to the single-source reference -- the aboutSHW multisource test suite's own oracle construction
// (`k = torch.cat([k_cache, k_cur], dim=2)`). The real GPU kernel never materializes the concatenation.
template <typename T>
bool evaluate_block_sparse_attention(const ov::TensorVector& inputs,
                                     ov::TensorVector& outputs,
                                     bool multisource,
                                     size_t block_size_q,
                                     size_t block_size_kv,
                                     bool causal) {
    const size_t mask_idx = multisource ? 5 : 3;
    const size_t scale_idx = multisource ? 6 : 4;

    const auto& q_shape = inputs[0].get_shape();  // [B, Lq, Hq, E]
    const size_t B = q_shape[0];
    const size_t Lq = q_shape[1];
    const size_t Hq = q_shape[2];
    const size_t E = q_shape[3];

    const auto& mask_shape = inputs[mask_idx].get_shape();  // [Bm, Hm, num_q_blocks, num_kv_blocks(_total)]
    const size_t Bm = mask_shape[0];
    const size_t Hm = mask_shape[1];
    const float scale = static_cast<float>(*inputs[scale_idx].data<const T>());

    const auto& k_shape = inputs[1].get_shape();  // [B, Lk(_cache), Hkv, E]
    const auto& v_shape = inputs[2].get_shape();  // [B, Lk(_cache), Hkv, Ev]
    const size_t Hkv = k_shape[2];
    const size_t Ev = v_shape[3];
    outputs[0].set_shape({B, Lq, Hq, Ev});

    const auto run = [&](const T* key, const T* value, size_t Lk) {
        reference::block_sparse_attention<T>(inputs[0].data<const T>(),
                                             key,
                                             value,
                                             inputs[mask_idx].data<const char>(),
                                             outputs[0].data<T>(),
                                             B,
                                             Lq,
                                             Lk,
                                             Hq,
                                             Hkv,
                                             E,
                                             Ev,
                                             Bm,
                                             Hm,
                                             block_size_q,
                                             block_size_kv,
                                             scale,
                                             causal);
    };

    if (!multisource) {
        run(inputs[1].data<const T>(), inputs[2].data<const T>(), k_shape[1]);
        return true;
    }

    const size_t Lk_cache = k_shape[1];
    const size_t Lk_cur = inputs[3].get_shape()[1];  // key_cur [B, Lk_cur, Hkv, E]
    const size_t Lk = Lk_cache + Lk_cur;
    std::vector<T> key_cat(B * Lk * Hkv * E);
    std::vector<T> value_cat(B * Lk * Hkv * Ev);
    const T* key_cache = inputs[1].data<const T>();
    const T* value_cache = inputs[2].data<const T>();
    const T* key_cur = inputs[3].data<const T>();
    const T* value_cur = inputs[4].data<const T>();
    for (size_t b = 0; b < B; ++b) {
        std::copy_n(key_cache + b * Lk_cache * Hkv * E, Lk_cache * Hkv * E, key_cat.data() + b * Lk * Hkv * E);
        std::copy_n(key_cur + b * Lk_cur * Hkv * E, Lk_cur * Hkv * E, key_cat.data() + (b * Lk + Lk_cache) * Hkv * E);
        std::copy_n(value_cache + b * Lk_cache * Hkv * Ev,
                    Lk_cache * Hkv * Ev,
                    value_cat.data() + b * Lk * Hkv * Ev);
        std::copy_n(value_cur + b * Lk_cur * Hkv * Ev,
                    Lk_cur * Hkv * Ev,
                    value_cat.data() + (b * Lk + Lk_cache) * Hkv * Ev);
    }
    run(key_cat.data(), value_cat.data(), Lk);
    return true;
}

// Element-type dispatch of the host reference; false when the element type has no reference.
inline bool evaluate_block_sparse_attention(const ov::TensorVector& inputs,
                                            ov::TensorVector& outputs,
                                            bool multisource,
                                            size_t block_size_q,
                                            size_t block_size_kv,
                                            bool causal) {
    switch (inputs[0].get_element_type()) {
    case element::f32:
        return evaluate_block_sparse_attention<element_type_traits<element::f32>::value_type>(inputs,
                                                                                              outputs,
                                                                                              multisource,
                                                                                              block_size_q,
                                                                                              block_size_kv,
                                                                                              causal);
    case element::f16:
        return evaluate_block_sparse_attention<element_type_traits<element::f16>::value_type>(inputs,
                                                                                              outputs,
                                                                                              multisource,
                                                                                              block_size_q,
                                                                                              block_size_kv,
                                                                                              causal);
    case element::bf16:
        return evaluate_block_sparse_attention<element_type_traits<element::bf16>::value_type>(inputs,
                                                                                               outputs,
                                                                                               multisource,
                                                                                               block_size_q,
                                                                                               block_size_kv,
                                                                                               causal);
    default:
        return false;
    }
}

}  // namespace ov::op::extension::ve1
