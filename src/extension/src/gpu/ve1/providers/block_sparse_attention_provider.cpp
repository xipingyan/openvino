// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "block_sparse_attention_provider.hpp"

#include <algorithm>
#include <cmath>

#include "binder/gpu_runtime_kernel_extension.hpp"
#include "cm_provider_utils.hpp"
#include "embedded_kernels.hpp"

namespace ov::op::extension::gpu {
namespace {

using namespace ov::intel_gpu::ext;

// Split-KV partition size of block_sparse_attention_decode.cm (its CMFLA_KV_PARTITION_SIZE).
constexpr size_t kKvPartitionSize = 256;
constexpr int64_t kByTokenMetaWidth = 4;
constexpr int64_t kByChannelGroupSize = 16;

enum InternalBuffer : uint32_t { EXP_SUMS = 0, MAX_LOGITS = 1, TMP_OUT = 2 };

// Stage indices (see the class comment in the header).
enum SingleSourceStage : uint32_t { PREFILL = 0, DECODE = 1, DECODE_FINALIZATION = 2 };
enum MultiSourceStage : uint32_t { PREFILL_MS = 0, CACHE_WRITE_K = 1, CACHE_WRITE_V = 2 };

// Operation variant, derived from attributes and the input count only. `write_to_cache` is not a node
// attribute any more (R31-6): it is fixed by the op class that owns the provider -- BlockSparseAttention
// never writes its inputs, BlockSparseAttentionWithCacheWrite always writes key_cache/value_cache.
struct Config {
    bool causal = false;
    bool write_to_cache = false;
    bool key_cache_by_channel = false;
    int64_t block_size_q = 0;
    int64_t block_size_kv = 0;
    bool multisource = false;
    bool has_scale = false;
    uint32_t mask_idx = 0;
    uint32_t scale_idx = 0;
    uint32_t write_idx = 0;
};

template <bool write>
Config get_config(const NodeView& view) {
    Config c;
    c.causal = view.attrs.at("causal").as<bool>();
    // `write` is a compile-time constant of the provider: the write-back form has no attribute to read
    // (and no ambiguity to resolve), the read-only form has no write indices to ignore.
    c.write_to_cache = write;
    c.key_cache_by_channel = view.attrs.at("key_cache_by_channel").as<bool>();
    c.block_size_q = view.attrs.at("block_size_q").as<int64_t>();
    c.block_size_kv = view.attrs.at("block_size_kv").as<int64_t>();
    const size_t n = view.inputs.size();
    c.multisource = n >= 6;
    const size_t effective = c.write_to_cache ? n - 1 : n;
    c.has_scale = c.multisource ? effective == 7 : effective == 5;
    c.mask_idx = c.multisource ? 5 : 3;
    c.scale_idx = c.multisource ? 6 : 4;
    c.write_idx = static_cast<uint32_t>(n - 1);
    return c;
}

// Mirrors resolve_geometry() of the fork's CM implementation: token counts are 0 while dynamic.
struct Geometry {
    size_t B = 0;
    size_t Lq = 0;
    size_t Lk = 0;
    size_t Lk_cache = 0;
    size_t Lk_cur = 0;
    size_t Hq = 0;
    size_t Hkv = 0;
    size_t head_size = 0;
    bool compressed = false;
};

Geometry get_geometry(const NodeView& view, const Config& c) {
    const auto& q = view.inputs.at(0);
    const auto& k = view.inputs.at(1);
    OPENVINO_ASSERT(q.dims.size() == 4 && is_static_dim(q, 0) && is_static_dim(q, 2) && is_static_dim(q, 3),
                    view.provider_id,
                    ": requires a static batch/num_heads/head_size on query");
    OPENVINO_ASSERT(k.dims.size() == 4 && is_static_dim(k, 2),
                    view.provider_id,
                    ": requires a static num_kv_heads on key");
    Geometry g;
    g.B = dim_or_zero(q, 0);
    g.Lq = dim_or_zero(q, 1);
    g.Hq = dim_or_zero(q, 2);
    g.head_size = dim_or_zero(q, 3);
    g.Hkv = dim_or_zero(k, 2);
    if (c.multisource) {
        g.Lk_cache = dim_or_zero(k, 1);
        g.Lk_cur = dim_or_zero(view.inputs.at(3), 1);
        g.compressed = k.type == ov::element::u8;
    } else {
        g.Lk = dim_or_zero(k, 1);
    }
    return g;
}

size_t ceil_div(size_t a, size_t b) {
    return (a + b - 1) / b;
}

// Split-KV partitions of the decode kernel. At least one, so that an empty key/value (Lk == 0) still produces
// the zero output of the reference through the finalization kernel instead of an empty dispatch.
size_t num_kv_partitions(size_t Lk) {
    return std::max<size_t>(ceil_div(Lk, kKvPartitionSize), 1);
}

float read_scale(const RuntimeView& view, const Config& c) {
    return host_float(require_host_input(view, c.scale_idx));
}

std::vector<std::pair<std::string, std::string>> attention_defines(const Geometry& g, const Config& c) {
    const float scale_factor = 1.0f / std::sqrt(static_cast<float>(g.head_size));
    return {{"CMFLA_NUM_HEADS", std::to_string(g.Hq)},
            {"CMFLA_NUM_KV_HEADS", std::to_string(g.Hkv)},
            {"CMFLA_HEAD_SIZE", std::to_string(g.head_size)},
            {"CMFLA_SCALE_FACTOR", jit_float(scale_factor)},
            // The op ABI is always heads-inner [B, L, H, D].
            {"Q_TRANSPOSE_ORDER", "1"},
            {"K_TRANSPOSE_ORDER", "1"},
            {"V_TRANSPOSE_ORDER", "1"},
            {"OUTPUT_TRANSPOSE_ORDER", "1"},
            {"HAS_SCALE_INPUT", c.has_scale ? "1" : "0"}};
}

StageSpec make_stage(std::string name, const char* source) {
    StageSpec s;
    s.name = std::move(name);
    s.language = KernelLanguage::CM;
    s.source = source;
    s.build_options = cm_build_options();
    return s;
}

StageSpec prefill_stage(const Geometry& g, const Config& c) {
    auto s = make_stage("prefill", kernels::block_sparse_attention_prefill_cm);
    s.defines = attention_defines(g, c);
    s.defines.emplace_back("CMFLA_IS_CAUSAL", c.causal ? "1" : "0");
    s.defines.emplace_back("HAS_ATTN_MASK_INPUT", "0");
    s.defines.emplace_back("SPARSE_BLOCK_SIZE", std::to_string(c.block_size_kv));
    uint32_t scalar = 0;
    s.args = {{ArgKind::INPUT, 0}, {ArgKind::INPUT, 1}, {ArgKind::INPUT, 2}};
    if (c.has_scale) {
        s.args.push_back({ArgKind::SCALAR, scalar++});  // scale
    }
    s.args.push_back({ArgKind::OUTPUT, 0});
    s.args.push_back({ArgKind::SCALAR, scalar++});  // q_len
    s.args.push_back({ArgKind::SCALAR, scalar++});  // kv_len
    s.args.push_back({ArgKind::INPUT, c.mask_idx});
    s.args.push_back({ArgKind::SCALAR, scalar++});  // num_q_blocks
    s.args.push_back({ArgKind::SCALAR, scalar++});  // num_k_blocks
    return s;
}

StageSpec decode_stage(const Geometry& g, const Config& c) {
    auto s = make_stage("decode", kernels::block_sparse_attention_decode_cm);
    s.defines = attention_defines(g, c);
    s.defines.emplace_back("HAS_ATTN_MASK_INPUT", "0");
    s.defines.emplace_back("CMFLA_KV_PARTITION_SIZE", std::to_string(kKvPartitionSize));
    // Same block-sparse and causal semantics as the prefill kernel and the op reference.
    s.defines.emplace_back("CMFLA_IS_CAUSAL", c.causal ? "1" : "0");
    s.defines.emplace_back("SPARSE_BLOCK_SIZE", std::to_string(c.block_size_kv));
    uint32_t scalar = 0;
    s.args = {{ArgKind::INPUT, 0}, {ArgKind::INPUT, 1}, {ArgKind::INPUT, 2}};
    if (c.has_scale) {
        s.args.push_back({ArgKind::SCALAR, scalar++});  // scale
    }
    s.args.push_back({ArgKind::INTERNAL, EXP_SUMS});
    s.args.push_back({ArgKind::INTERNAL, MAX_LOGITS});
    s.args.push_back({ArgKind::INTERNAL, TMP_OUT});
    s.args.push_back({ArgKind::SCALAR, scalar++});  // kv_len
    s.args.push_back({ArgKind::INPUT, c.mask_idx});
    s.args.push_back({ArgKind::SCALAR, scalar++});  // num_k_blocks
    return s;
}

StageSpec decode_finalization_stage(const Geometry& g) {
    auto s = make_stage("decode_finalization", kernels::block_sparse_attention_decode_finalization_cm);
    s.defines = {{"CMFLA_HEAD_SIZE", std::to_string(g.head_size)}};
    s.args = {{ArgKind::INTERNAL, EXP_SUMS},
              {ArgKind::INTERNAL, MAX_LOGITS},
              {ArgKind::INTERNAL, TMP_OUT},
              {ArgKind::OUTPUT, 0},
              {ArgKind::SCALAR, 0}};  // num_partitions
    return s;
}

StageSpec prefill_multisource_stage(const Geometry& g, const Config& c) {
    auto s = make_stage("prefill_multisource", kernels::block_sparse_attention_prefill_multisource_cm);
    s.defines = attention_defines(g, c);
    s.defines.emplace_back("SPARSE_BLOCK_SIZE", std::to_string(c.block_size_kv));
    if (g.compressed) {
        s.defines.emplace_back("KV_CACHE_COMPRESSION", c.key_cache_by_channel ? "2" : "1");
    }
    uint32_t scalar = 0;
    s.args = {{ArgKind::INPUT, 0}, {ArgKind::INPUT, 1}, {ArgKind::INPUT, 2}, {ArgKind::INPUT, 3}, {ArgKind::INPUT, 4}};
    if (c.has_scale) {
        s.args.push_back({ArgKind::SCALAR, scalar++});  // scale
    }
    s.args.push_back({ArgKind::OUTPUT, 0});
    s.args.push_back({ArgKind::SCALAR, scalar++});  // q_len
    s.args.push_back({ArgKind::SCALAR, scalar++});  // kv_len_cache
    s.args.push_back({ArgKind::SCALAR, scalar++});  // kv_len_cur
    s.args.push_back({ArgKind::INPUT, c.mask_idx});
    s.args.push_back({ArgKind::SCALAR, scalar++});  // num_q_blocks
    s.args.push_back({ArgKind::SCALAR, scalar++});  // num_k_blocks_cache
    s.args.push_back({ArgKind::SCALAR, scalar++});  // num_k_blocks_cur
    return s;
}

// Logical head size of a (possibly int8 packed) key_cache / value_cache.
int64_t logical_head_size(int64_t physical, bool compressed, bool by_channel) {
    if (by_channel) {
        OPENVINO_ASSERT((physical * kByChannelGroupSize) % (kByChannelGroupSize + kByTokenMetaWidth) == 0,
                        "BlockSparseAttention: key_cache's last dim (",
                        physical,
                        ") is not consistent with a BY_CHANNEL-packed logical head size");
        return physical * kByChannelGroupSize / (kByChannelGroupSize + kByTokenMetaWidth);
    }
    return compressed ? physical - kByTokenMetaWidth : physical;
}

StageSpec cache_write_stage(const NodeView& view, const Config& c, bool is_key) {
    auto s = make_stage(is_key ? "cache_write_k" : "cache_write_v", kernels::block_sparse_attention_cache_write_cm);
    const uint32_t cache_idx = is_key ? 1 : 2;
    const uint32_t updates_idx = is_key ? 3 : 4;
    const auto& cache = view.inputs.at(cache_idx);
    OPENVINO_ASSERT(cache.dims.size() == 4 && is_static_dim(cache, 2) && is_static_dim(cache, 3),
                    view.provider_id,
                    ": cache write requires a static Hkv/E on key_cache/value_cache");
    const bool compressed = cache.type == ov::element::u8;
    const bool by_channel = compressed && is_key && c.key_cache_by_channel;
    const int64_t num_kv_heads = cache.dims[2];
    const int64_t head_size = logical_head_size(cache.dims[3], compressed, by_channel);
    if (!compressed) {
        OPENVINO_ASSERT((num_kv_heads * head_size) % 16 == 0,
                        view.provider_id,
                        ": cache write requires dim (",
                        num_kv_heads * head_size,
                        ") to be a multiple of 16");
    }
    s.defines = {{"NUM_KV_HEADS", std::to_string(num_kv_heads)}, {"HEAD_SIZE", std::to_string(head_size)}};
    if (compressed) {
        s.defines.emplace_back("CACHE_COMPRESSION", by_channel ? "2" : "1");
        if (by_channel) {
            s.defines.emplace_back("GROUP_SIZE", std::to_string(kByChannelGroupSize));
        }
    }
    // key_cache / value_cache are written in place: declared INOUT, so that the GPU plugin enforces the conditions
    // that make the write visible and ordered (a Parameter / ReadValue producer, no conversion, ordered readers).
    s.args = {{ArgKind::INPUT, updates_idx},
              {ArgKind::INPUT, c.write_idx},
              {ArgKind::INOUT, cache_idx},
              {ArgKind::SCALAR, 0},   // tokens_per_group
              {ArgKind::SCALAR, 1},   // n_new
              {ArgKind::SCALAR, 2}};  // lk_cache
    return s;
}

void dispatch_cache_write(const RuntimeView& view, const Config& c, bool is_key, DispatchSpec& out) {
    const uint32_t cache_idx = is_key ? 1 : 2;
    const uint32_t updates_idx = is_key ? 3 : 4;
    const auto& cache = view.inputs.at(cache_idx);
    const size_t total_tok = dim_or_zero(view.inputs.at(updates_idx), 1);
    const size_t n_new = dim_or_zero(view.inputs.at(c.write_idx), 0);
    OPENVINO_ASSERT(n_new > 0 && total_tok % n_new == 0,
                    view.provider_id,
                    ": cache write: updates token count (",
                    total_tok,
                    ") must be an exact multiple of n_new (",
                    n_new,
                    ")");
    const size_t tokens_per_group = total_tok / n_new;
    const bool compressed = cache.type == ov::element::u8;
    const bool by_channel = compressed && is_key && c.key_cache_by_channel;
    const size_t num_kv_heads = dim_or_zero(cache, 2);
    if (by_channel) {
        OPENVINO_ASSERT(tokens_per_group % kByChannelGroupSize == 0,
                        view.provider_id,
                        ": cache write (BY_CHANNEL) requires tokens_per_group (",
                        tokens_per_group,
                        ") to be a multiple of ",
                        kByChannelGroupSize);
        out.gws = {num_kv_heads, tokens_per_group / kByChannelGroupSize, n_new};
    } else if (compressed) {
        out.gws = {num_kv_heads, tokens_per_group, n_new};
    } else {
        out.gws = {num_kv_heads * dim_or_zero(cache, 3) / 16, tokens_per_group, n_new};
    }
    out.lws = {1, 1, 1};
    out.scalars = {Scalar::make_i32(static_cast<int32_t>(tokens_per_group)),
                   Scalar::make_i32(static_cast<int32_t>(n_new)),
                   Scalar::make_i32(static_cast<int32_t>(dim_or_zero(cache, 1)))};
}

bool is_decode(const RuntimeView& view, const Config& c) {
    return !c.multisource && dim_or_zero(view.inputs.at(0), 1) == 1;
}

}  // namespace

// One implementation shared by both providers: `write` is the only difference between them.
template <bool write>
std::string BlockSparseAttentionProviderImpl<write>::provider_id() const {
    return write ? "BlockSparseAttentionWithCacheWrite@ve1" : "BlockSparseAttention@ve1";
}

template <bool write>
std::string BlockSparseAttentionProviderImpl<write>::content_hash() const {
    // Provider logic (every source of the library) and kernel sources: a change invalidates cached models that
    // contain the operation.
    return std::string(kernels::sources_hash) + ":" + kernels::block_sparse_attention_prefill_cm_hash + ";" +
           kernels::block_sparse_attention_prefill_multisource_cm_hash + ";" +
           kernels::block_sparse_attention_decode_cm_hash + ";" +
           kernels::block_sparse_attention_decode_finalization_cm_hash + ";" +
           kernels::block_sparse_attention_cache_write_cm_hash;
}

template <bool write>
bool BlockSparseAttentionProviderImpl<write>::validate(const NodeView& view) const {
    const size_t n = view.inputs.size();
    if (n < 4 || n > 8 || view.outputs.size() != 1 || !cm_device_supported(view.device)) {
        return false;
    }
    const auto c = get_config<write>(view);
    // Fixed arity per op class (R31-6): BlockSparseAttention takes 4/5 (single source) or 6/7 (dual
    // source) inputs, BlockSparseAttentionWithCacheWrite 7/8 (dual source plus the trailing
    // write_indices). The op that builds the node already rejects anything else; this covers a node
    // imported from an IR.
    if (write ? (n != 7 && n != 8) : n > 7) {
        return false;
    }
    const auto& q = view.inputs[0];
    const auto& k = view.inputs[1];
    const auto& v = view.inputs[2];
    const auto& mask = view.inputs[c.mask_idx];
    if (q.dims.size() != 4 || k.dims.size() != 4 || v.dims.size() != 4 || mask.dims.size() != 4) {
        return false;
    }
    if (!is_static_dim(q, 0) || !is_static_dim(q, 2) || !is_static_dim(q, 3) || !is_static_dim(k, 2)) {
        return false;
    }
    const bool compressed = c.multisource && k.type == ov::element::u8;
    if (compressed && !c.write_to_cache) {
        return false;
    }
    // The dual-source kernel has no causal mask (FlashVSR never needs it): reject instead of ignoring it.
    if (c.multisource && c.causal) {
        return false;
    }
    if (q.type != ov::element::f16) {
        return false;
    }
    if (compressed ? v.type != ov::element::u8 : (k.type != ov::element::f16 || v.type != ov::element::f16)) {
        return false;
    }
    if (mask.type != ov::element::u8 && mask.type != ov::element::i8 && mask.type != ov::element::boolean) {
        return false;
    }
    if (c.multisource && (view.inputs[3].type != ov::element::f16 || view.inputs[4].type != ov::element::f16)) {
        return false;
    }
    if (c.write_to_cache) {
        const auto& wi = view.inputs[c.write_idx];
        if (!c.multisource || (wi.type != ov::element::i32 && wi.type != ov::element::i64)) {
            return false;
        }
        if (!compressed && is_static_dim(k, 3) && (k.dims[2] * k.dims[3]) % 16 != 0) {
            return false;
        }
    }
    // A single SPARSE_BLOCK_SIZE (128 or 256) is shared by the Q and KV block granularity.
    if (c.block_size_q != c.block_size_kv || (c.block_size_q != 128 && c.block_size_q != 256)) {
        return false;
    }
    // GPU-only limit: the kernels index block_mask as a dense [B, Hq, ...] tensor. The operation and its reference
    // also accept a broadcast mask (Bm in {1, B}, Hm in {1, Hkv, Hq}), so such a node is valid in the model but
    // unsupported on this device: it is reported as unsupported (query_model) and compilation throws, like the
    // other device limits above (f16 only, block size 128/256). BlockSparseAttentionGpu.BroadcastBlockMaskIsRejected
    // pins this; the mask of DraftBlockMask, the producer FlashVSR uses, is always dense.
    if ((is_static_dim(mask, 0) && mask.dims[0] != q.dims[0]) ||
        (is_static_dim(mask, 1) && mask.dims[1] != q.dims[2])) {
        return false;
    }
    // A single CMFLA_HEAD_SIZE is used for Q/K/V and the output.
    if (is_static_dim(v, 3) && q.dims[3] != v.dims[3] - (compressed ? kByTokenMetaWidth : 0)) {
        return false;
    }
    // The decode kernel reads head_size in chunks of 16 without a boundary guard.
    if (!c.multisource && q.dims[3] % 16 != 0) {
        return false;
    }
    return true;
}

template <bool write>
std::vector<TensorDesc> BlockSparseAttentionProviderImpl<write>::infer_outputs(const NodeView& view) const {
    const auto c = get_config<write>(view);
    const auto& q = view.inputs.at(0);
    const auto& v = view.inputs.at(2);
    const bool compressed = c.multisource && view.inputs.at(1).type == ov::element::u8;
    int64_t ev = v.dims.size() == 4 ? v.dims[3] : -1;
    if (compressed && ev >= 0) {
        ev -= kByTokenMetaWidth;
    }
    TensorDesc out;
    out.type = q.type;
    out.dims = {q.dims.at(0), q.dims.at(1), q.dims.at(2), ev};
    return {out};
}

template <bool write>
std::vector<uint32_t> BlockSparseAttentionProviderImpl<write>::host_read_inputs(const NodeView& view) const {
    const auto c = get_config<write>(view);
    if (c.has_scale) {
        return {c.scale_idx};
    }
    return {};
}

template <bool write>
std::vector<uint32_t> BlockSparseAttentionProviderImpl<write>::inout_inputs(const NodeView& view) const {
    if constexpr (write) {
        // key_cache / value_cache: the inputs of cache_write_stage() declared ArgKind::INOUT.
        const auto c = get_config<write>(view);
        return c.multisource ? std::vector<uint32_t>{1, 2} : std::vector<uint32_t>{};
    }
    return {};
}

template <bool write>
std::vector<StageSpec> BlockSparseAttentionProviderImpl<write>::make_stages(const NodeView& view) const {
    const auto c = get_config<write>(view);
    const auto g = get_geometry(view, c);
    if (c.multisource) {
        std::vector<StageSpec> stages{prefill_multisource_stage(g, c)};
        if (c.write_to_cache) {
            stages.push_back(cache_write_stage(view, c, true));
            stages.push_back(cache_write_stage(view, c, false));
        }
        return stages;
    }
    return {prefill_stage(g, c), decode_stage(g, c), decode_finalization_stage(g)};
}

template <bool write>
std::vector<BufferSpec> BlockSparseAttentionProviderImpl<write>::internal_buffers(const RuntimeView& view) const {
    const auto c = get_config<write>(view);
    if (!is_decode(view, c)) {
        return {};
    }
    const auto g = get_geometry(view, c);
    const size_t bh = g.B * g.Hq;
    const size_t num_partitions = num_kv_partitions(g.Lk);
    return {BufferSpec{bh * num_partitions, ov::element::f32},
            BufferSpec{bh * num_partitions, ov::element::f32},
            BufferSpec{bh * num_partitions * g.head_size, ov::element::f16}};
}

template <bool write>
std::vector<uint32_t> BlockSparseAttentionProviderImpl<write>::execution_order(const RuntimeView& view, size_t n_stages) const {
    const auto c = get_config<write>(view);
    if (c.multisource) {
        std::vector<uint32_t> order(n_stages);
        for (uint32_t i = 0; i < n_stages; i++) {
            order[i] = i;  // attention first, then the in-place cache write-back
        }
        return order;
    }
    if (is_decode(view, c)) {
        return {DECODE, DECODE_FINALIZATION};
    }
    return {PREFILL};
}

template <bool write>
void BlockSparseAttentionProviderImpl<write>::dispatch(uint32_t stage_idx, const RuntimeView& view, DispatchSpec& out) const {
    const auto c = get_config<write>(view);
    const auto g = get_geometry(view, c);
    const size_t q_step = cm_q_step(view.device);
    constexpr size_t wg_size = 16;
    out.scalars.clear();

    if (c.multisource) {
        if (stage_idx == CACHE_WRITE_K || stage_idx == CACHE_WRITE_V) {
            dispatch_cache_write(view, c, stage_idx == CACHE_WRITE_K, out);
            return;
        }
        OPENVINO_ASSERT(stage_idx == PREFILL_MS, view.provider_id, ": unexpected stage ", stage_idx);
        const size_t wg_count = ceil_div(g.Lq, wg_size * q_step);
        out.gws = {1, g.B * g.Hq, wg_count * wg_size};
        out.lws = {1, 1, wg_size};
        if (c.has_scale) {
            out.scalars.push_back(Scalar::make_f32(read_scale(view, c)));
        }
        out.scalars.push_back(Scalar::make_i32(static_cast<int32_t>(g.Lq)));
        out.scalars.push_back(Scalar::make_i32(static_cast<int32_t>(g.Lk_cache)));
        out.scalars.push_back(Scalar::make_i32(static_cast<int32_t>(g.Lk_cur)));
        out.scalars.push_back(Scalar::make_i32(static_cast<int32_t>(ceil_div(g.Lq, c.block_size_q))));
        out.scalars.push_back(Scalar::make_i32(static_cast<int32_t>(ceil_div(g.Lk_cache, c.block_size_kv))));
        out.scalars.push_back(Scalar::make_i32(static_cast<int32_t>(ceil_div(g.Lk_cur, c.block_size_kv))));
        return;
    }

    const size_t num_partitions = num_kv_partitions(g.Lk);
    switch (stage_idx) {
    case PREFILL: {
        const size_t wg_count = ceil_div(g.Lq, wg_size * q_step);
        out.gws = {1, g.B * g.Hq, wg_count * wg_size};
        out.lws = {1, 1, wg_size};
        if (c.has_scale) {
            out.scalars.push_back(Scalar::make_f32(read_scale(view, c)));
        }
        out.scalars.push_back(Scalar::make_i32(static_cast<int32_t>(g.Lq)));
        out.scalars.push_back(Scalar::make_i32(static_cast<int32_t>(g.Lk)));
        out.scalars.push_back(Scalar::make_i32(static_cast<int32_t>(ceil_div(g.Lq, c.block_size_q))));
        out.scalars.push_back(Scalar::make_i32(static_cast<int32_t>(ceil_div(g.Lk, c.block_size_kv))));
        return;
    }
    case DECODE:
        out.gws = {1, g.B * g.Hq, num_partitions};
        out.lws = {1, 1, 1};
        if (c.has_scale) {
            out.scalars.push_back(Scalar::make_f32(read_scale(view, c)));
        }
        out.scalars.push_back(Scalar::make_i32(static_cast<int32_t>(g.Lk)));
        out.scalars.push_back(Scalar::make_i32(static_cast<int32_t>(ceil_div(g.Lk, c.block_size_kv))));
        return;
    case DECODE_FINALIZATION:
        out.gws = {1, g.B * g.Hq, 1};
        out.lws = {1, 1, 1};
        out.scalars.push_back(Scalar::make_i32(static_cast<int32_t>(num_partitions)));
        return;
    default:
        OPENVINO_THROW(view.provider_id, ": unexpected stage ", stage_idx);
    }
}

template class BlockSparseAttentionProviderImpl<false>;  // BlockSparseAttention
template class BlockSparseAttentionProviderImpl<true>;   // BlockSparseAttentionWithCacheWrite

}  // namespace ov::op::extension::gpu
