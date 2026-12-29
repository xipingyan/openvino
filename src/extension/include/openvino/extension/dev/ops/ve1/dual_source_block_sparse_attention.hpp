// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
#pragma once

#include "openvino/extension/dev/visibility.hpp"
#include "openvino/op/op.hpp"

namespace ov::op::extension::ve1 {

/// \note DualSourceBlockSparseAttention op class is under development and subject to change
///
/// \brief Block-sparse attention over two read-only key/value sources ("cache" + "cur"), as used by FlashVSR's
///        streaming path when no cache write-back is needed.
///
/// Computes as if query attended to `concat(key_cache, key_cur)` / `concat(value_cache, value_cur)` along the
/// sequence axis -- the sources are never physically concatenated (see
/// `src/gpu/ve1/kernels/ocl/block_sparse_attention_prefill_multisource.cl`). Same semantics, layouts and block mask
/// conventions as `BlockSparseAttention`; this op never writes its inputs and has no compressed-cache mode (the
/// in-place write-back and the int8 cache belong to `BlockSparseAttentionWithCacheWrite`).
///
/// Inputs (fixed arity of 7, in order):
///     0 query        [B, Lq, Hq, E]
///     1 key_cache    [B, Lk_cache, Hkv, E]              -- cache/history read source, `Hq % Hkv == 0`
///     2 value_cache  [B, Lk_cache, Hkv, Ev]
///     3 key_cur      [B, Lk_cur, Hkv, E]                -- cur/this-step source
///     4 value_cur    [B, Lk_cur, Hkv, Ev]
///     5 block_mask   [Bm, Hm, ceil(Lq/block_size_q), ceil(Lk_cache/block_size_kv) + ceil(Lk_cur/block_size_kv)];
///                    cache's key-blocks occupy columns `[0, num_kv_blocks_cache)`, cur's the columns after them
///     6 scale        scalar softmax scale (mandatory)
///
/// `Bm` in {1, B} (1 broadcasts one mask across the batch), `Hm` in {1, Hkv, Hq}.
///
/// \ingroup ov_ops_cpp_api
class OV_RUNTIME_EXTENSION_API DualSourceBlockSparseAttention : public ov::op::Op {
public:
    OPENVINO_OP("DualSourceBlockSparseAttention", "ve1");

    /// \brief Input indices of the fixed layout above.
    enum InputIdx : size_t {
        QUERY = 0,
        KEY_CACHE = 1,
        VALUE_CACHE = 2,
        KEY_CUR = 3,
        VALUE_CUR = 4,
        BLOCK_MASK = 5,
        SCALE = 6,
    };

    /// \brief Number of inputs.
    static constexpr size_t kInputs = 7;

    DualSourceBlockSparseAttention() = default;

    /// \brief Constructs a DualSourceBlockSparseAttention op.
    ///
    /// \param scale          Scalar softmax scale.
    /// \param block_size_q   Query block size, > 0.
    /// \param block_size_kv  Key/value block size, > 0.
    /// \param causal         Token-level causal masking, ANDed with `block_mask`.
    DualSourceBlockSparseAttention(const Output<Node>& query,
                                   const Output<Node>& key_cache,
                                   const Output<Node>& value_cache,
                                   const Output<Node>& key_cur,
                                   const Output<Node>& value_cur,
                                   const Output<Node>& block_mask,
                                   const Output<Node>& scale,
                                   int64_t block_size_q,
                                   int64_t block_size_kv,
                                   bool causal = false);

    void validate_and_infer_types() override;
    bool visit_attributes(AttributeVisitor& visitor) override;
    std::shared_ptr<ov::Node> clone_with_new_inputs(const ov::OutputVector& new_args) const override;

    bool has_evaluate() const override;
    bool evaluate(ov::TensorVector& outputs, const ov::TensorVector& inputs) const override;

    bool get_causal() const {
        return m_causal;
    }
    int64_t get_block_size_q() const {
        return m_block_size_q;
    }
    int64_t get_block_size_kv() const {
        return m_block_size_kv;
    }

private:
    bool m_causal = false;
    int64_t m_block_size_q = 0;
    int64_t m_block_size_kv = 0;
};

}  // namespace ov::op::extension::ve1
