// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "block_sparse_attention_provider.hpp"

#include <algorithm>
#include <cmath>

#include "binder/gpu_runtime_kernel_extension.hpp"
#include "cm_provider_utils.hpp"
#include "embedded_kernels.hpp"
#include "ops/common/kv_cache_packing.hpp"

namespace ov::op::extension::gpu {
namespace {

using namespace ov::intel_gpu::ext;

// Split-KV partition size of block_sparse_attention_decode.cm (its CMFLA_KV_PARTITION_SIZE).
constexpr size_t kKvPartitionSize = 256;

enum InternalBuffer : uint32_t { EXP_SUMS = 0, MAX_LOGITS = 1, TMP_OUT = 2 };

// Stage indices (see the class comment in the header).
enum SingleSourceStage : uint32_t { DECODE = 0, DECODE_FINALIZATION = 1, PREFILL = 2 };
enum MultiSourceStage : uint32_t { PREFILL_MS = 0, CACHE_WRITE_K = 1, CACHE_WRITE_V = 2 };

// Operation layout, fixed by the op class that owns the provider (the variant), never inferred from the input count:
//   SINGLE_SOURCE: [query, key, value, block_mask, scale]
//   DUAL_SOURCE:   [query, key_cache, value_cache, key_cur, value_cur, block_mask, scale]
//   CACHE_WRITE:   [query, key_cache, value_cache, key_cur, value_cur, block_mask, scale, write_indices]
// `scale` is always present. Only the write-back op carries `key_cache_by_channel` (read-only ops have no compressed
// cache).
constexpr size_t expected_inputs(BsaVariant variant) {
    return variant == BsaVariant::SINGLE_SOURCE ? 5 : (variant == BsaVariant::DUAL_SOURCE ? 7 : 8);
}

struct Config {
    bool causal = false;
    bool write_to_cache = false;
    bool key_cache_by_channel = false;
    int64_t block_size_q = 0;
    int64_t block_size_kv = 0;
    bool multisource = false;
    uint32_t mask_idx = 0;
    uint32_t scale_idx = 0;
    uint32_t write_idx = 0;
};

template <BsaVariant variant>
Config get_config(const NodeView& view) {
    Config c;
    c.causal = view.attrs.at("causal").as<bool>();
    c.write_to_cache = variant == BsaVariant::CACHE_WRITE;
    if (c.write_to_cache) {
        c.key_cache_by_channel = view.attrs.at("key_cache_by_channel").as<bool>();
    }
    c.block_size_q = view.attrs.at("block_size_q").as<int64_t>();
    c.block_size_kv = view.attrs.at("block_size_kv").as<int64_t>();
    c.multisource = variant != BsaVariant::SINGLE_SOURCE;
    c.mask_idx = c.multisource ? 5 : 3;
    c.scale_idx = c.multisource ? 6 : 4;
    c.write_idx = 7;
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
    size_t mask_batch = 0;  // block_mask Bm: 1 (broadcast across B) or B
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
    g.mask_batch = dim_or_zero(view.inputs.at(c.mask_idx), 0);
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

std::vector<std::pair<std::string, std::string>> attention_defines(const Geometry& g) {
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
            // `scale` is a mandatory input of every op; the kernels read it as a runtime argument.
            {"HAS_SCALE_INPUT", "1"},
            // block_mask batch dimension: 1 broadcasts the mask across B (the kernels index it with b_mask).
            {"MASK_BATCH", std::to_string(g.mask_batch)}};
}

// The OCL kernels take the arguments of their CM counterparts in the same order: only the source, the language and
// the dispatch geometry differ.
StageSpec make_stage(std::string name, KernelImpl impl, const char* cm_source, const char* ocl_source) {
    StageSpec s;
    s.name = std::move(name);
    if (impl == KernelImpl::CM) {
        s.language = KernelLanguage::CM;
        s.source = cm_source;
        s.build_options = cm_build_options();
    } else {
        s.language = KernelLanguage::OCL;
        s.source = ocl_source;
        s.defines.emplace_back("USE_XMX", impl == KernelImpl::OCL_XMX ? "1" : "0");
    }
    return s;
}

void append(std::vector<std::pair<std::string, std::string>>& dst,
            const std::vector<std::pair<std::string, std::string>>& src) {
    dst.insert(dst.end(), src.begin(), src.end());
}

// The XMX prefill kernels keep Q and the output accumulators of 16 queries in registers.
void set_prefill_ocl_options(StageSpec& s, KernelImpl impl) {
    if (impl == KernelImpl::OCL_XMX) {
        s.build_options = "-cl-intel-256-GRF-per-thread";
    }
}

// Work-group of the OCL prefill kernels: 256 queries (BSA_WG), one query per work item.
constexpr size_t kOclPrefillWg = 256;

// Prefill geometry. CM: one thread of q_step queries per local id, 16 threads per work-group. OCL: one query per work
// item, kOclPrefillWg queries per work-group (subgroups of kOclSimd queries).
void dispatch_prefill(KernelImpl impl, size_t q_step, const Geometry& g, DispatchSpec& out) {
    if (impl == KernelImpl::CM) {
        constexpr size_t wg_size = 16;
        out.gws = {1, g.B * g.Hq, ceil_div(g.Lq, wg_size * q_step) * wg_size};
        out.lws = {1, 1, wg_size};
        return;
    }
    // Dim 1 = query block, dim 2 = (batch, head): consecutive work-groups attend to the same K/V.
    out.gws = {1, std::max<size_t>(ceil_div(g.Lq, kOclPrefillWg), 1), g.B * g.Hq * kOclPrefillWg};
    out.lws = {1, 1, kOclPrefillWg};
}

// Largest power of two <= cap that divides n (n > 0).
size_t pow2_divisor(size_t n, size_t cap) {
    size_t l = 1;
    while (l * 2 <= cap && n % (l * 2) == 0) {
        l *= 2;
    }
    return l;
}

StageSpec prefill_stage(const Geometry& g, const Config& c, KernelImpl impl) {
    auto s = make_stage("prefill",
                        impl,
                        kernels::block_sparse_attention_prefill_cm,
                        kernels::block_sparse_attention_prefill_cl);
    set_prefill_ocl_options(s, impl);
    append(s.defines, attention_defines(g));
    s.defines.emplace_back("CMFLA_IS_CAUSAL", c.causal ? "1" : "0");
    s.defines.emplace_back("HAS_ATTN_MASK_INPUT", "0");
    s.defines.emplace_back("SPARSE_BLOCK_SIZE", std::to_string(c.block_size_kv));
    uint32_t scalar = 0;
    s.args = {{ArgKind::INPUT, 0}, {ArgKind::INPUT, 1}, {ArgKind::INPUT, 2}};
    s.args.push_back({ArgKind::SCALAR, scalar++});  // scale
    s.args.push_back({ArgKind::OUTPUT, 0});
    s.args.push_back({ArgKind::SCALAR, scalar++});  // q_len
    s.args.push_back({ArgKind::SCALAR, scalar++});  // kv_len
    s.args.push_back({ArgKind::INPUT, c.mask_idx});
    s.args.push_back({ArgKind::SCALAR, scalar++});  // num_q_blocks
    s.args.push_back({ArgKind::SCALAR, scalar++});  // num_k_blocks
    return s;
}

StageSpec decode_stage(const Geometry& g, const Config& c, KernelImpl impl) {
    auto s =
        make_stage("decode", impl, kernels::block_sparse_attention_decode_cm, kernels::block_sparse_attention_decode_cl);
    append(s.defines, attention_defines(g));
    s.defines.emplace_back("HAS_ATTN_MASK_INPUT", "0");
    s.defines.emplace_back("CMFLA_KV_PARTITION_SIZE", std::to_string(kKvPartitionSize));
    // Same block-sparse and causal semantics as the prefill kernel and the op reference.
    s.defines.emplace_back("CMFLA_IS_CAUSAL", c.causal ? "1" : "0");
    s.defines.emplace_back("SPARSE_BLOCK_SIZE", std::to_string(c.block_size_kv));
    uint32_t scalar = 0;
    s.args = {{ArgKind::INPUT, 0}, {ArgKind::INPUT, 1}, {ArgKind::INPUT, 2}};
    s.args.push_back({ArgKind::SCALAR, scalar++});  // scale
    s.args.push_back({ArgKind::INTERNAL, EXP_SUMS});
    s.args.push_back({ArgKind::INTERNAL, MAX_LOGITS});
    s.args.push_back({ArgKind::INTERNAL, TMP_OUT});
    s.args.push_back({ArgKind::SCALAR, scalar++});  // kv_len
    s.args.push_back({ArgKind::INPUT, c.mask_idx});
    s.args.push_back({ArgKind::SCALAR, scalar++});  // num_k_blocks
    return s;
}

StageSpec decode_finalization_stage(const Geometry& g, KernelImpl impl) {
    auto s = make_stage("decode_finalization",
                        impl,
                        kernels::block_sparse_attention_decode_finalization_cm,
                        kernels::block_sparse_attention_decode_finalization_cl);
    s.defines.emplace_back("CMFLA_HEAD_SIZE", std::to_string(g.head_size));
    s.args = {{ArgKind::INTERNAL, EXP_SUMS},
              {ArgKind::INTERNAL, MAX_LOGITS},
              {ArgKind::INTERNAL, TMP_OUT},
              {ArgKind::OUTPUT, 0},
              {ArgKind::SCALAR, 0}};  // num_partitions
    return s;
}

StageSpec prefill_multisource_stage(const Geometry& g, const Config& c, KernelImpl impl) {
    auto s = make_stage("prefill_multisource",
                        impl,
                        kernels::block_sparse_attention_prefill_multisource_cm,
                        kernels::block_sparse_attention_prefill_multisource_cl);
    set_prefill_ocl_options(s, impl);
    append(s.defines, attention_defines(g));
    s.defines.emplace_back("SPARSE_BLOCK_SIZE", std::to_string(c.block_size_kv));
    if (g.compressed) {
        s.defines.emplace_back("KV_CACHE_COMPRESSION", c.key_cache_by_channel ? "2" : "1");
    }
    uint32_t scalar = 0;
    s.args = {{ArgKind::INPUT, 0}, {ArgKind::INPUT, 1}, {ArgKind::INPUT, 2}, {ArgKind::INPUT, 3}, {ArgKind::INPUT, 4}};
    s.args.push_back({ArgKind::SCALAR, scalar++});  // scale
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

StageSpec cache_write_stage(const NodeView& view, const Config& c, bool is_key, KernelImpl impl) {
    auto s = make_stage(is_key ? "cache_write_k" : "cache_write_v",
                        impl,
                        kernels::block_sparse_attention_cache_write_cm,
                        kernels::block_sparse_attention_cache_write_cl);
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
    s.defines.emplace_back("NUM_KV_HEADS", std::to_string(num_kv_heads));
    s.defines.emplace_back("HEAD_SIZE", std::to_string(head_size));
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

void dispatch_cache_write(const RuntimeView& view, const Config& c, bool is_key, KernelImpl impl, DispatchSpec& out) {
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
    const size_t head_size = logical_head_size(dim_or_zero(cache, 3), compressed, by_channel);
    if (by_channel) {
        OPENVINO_ASSERT(tokens_per_group % kByChannelGroupSize == 0,
                        view.provider_id,
                        ": cache write (BY_CHANNEL) requires tokens_per_group (",
                        tokens_per_group,
                        ") to be a multiple of ",
                        kByChannelGroupSize);
    }
    out.lws = {1, 1, 1};
    if (impl == KernelImpl::CM) {
        if (by_channel) {
            out.gws = {num_kv_heads, tokens_per_group / kByChannelGroupSize, n_new};
        } else if (compressed) {
            out.gws = {num_kv_heads, tokens_per_group, n_new};
        } else {
            out.gws = {num_kv_heads * head_size / 16, tokens_per_group, n_new};
        }
    } else if (by_channel) {
        // One work item per (kv_head, channel) of a 16 token group.
        out.gws = {num_kv_heads * head_size, tokens_per_group / kByChannelGroupSize, n_new};
        out.lws = {pow2_divisor(out.gws[0], 64), 1, 1};
    } else if (compressed) {
        // One subgroup per (kv_head, token) row.
        out.gws = {num_kv_heads * kOclSimd, tokens_per_group, n_new};
        out.lws = {kOclSimd, 1, 1};
    } else {
        // One work item per 8 halves.
        out.gws = {num_kv_heads * head_size / 8, tokens_per_group, n_new};
        out.lws = {pow2_divisor(out.gws[0], 64), 1, 1};
    }
    out.scalars = {Scalar::make_i32(static_cast<int32_t>(tokens_per_group)),
                   Scalar::make_i32(static_cast<int32_t>(n_new)),
                   Scalar::make_i32(static_cast<int32_t>(dim_or_zero(cache, 1)))};
}

// Single source only: the dual-source and write-back variants are always prefill-shaped (one multisource attention
// stage, optionally followed by the in-place cache writes).
bool is_decode(const RuntimeView& view, const Config& c) {
    return !c.multisource && dim_or_zero(view.inputs.at(0), 1) == 1;
}

// Lq (input 0, dim 1) and Lk (input 1, dim 1) are only readable when they are static. validate() requires a static
// batch / num_heads / head_size but accepts dynamic extents, so both cases reach make_stages().
bool is_static_lq(const NodeView& view) {
    return is_static_dim(view.inputs.at(0), 1);
}

bool lq_is_one(const NodeView& view) {
    return is_static_lq(view) && view.inputs.at(0).dims[1] == 1;
}

// Single source: the op runs one prefill call or a split-KV decode of one query token. The stage list follows the
// static Lq, so that a prefill node never compiles the two decode kernels (and never allocates their scratch) and a
// decode node never compiles the prefill kernel:
//   static Lq > 1   {prefill}
//   static Lq == 1  {decode, decode_finalization}
//   dynamic Lq      {decode, decode_finalization, prefill}, selected at execution time by execution_order()
// The last form is the one whose stage list has to cover both run-time paths: the plugin builds the stage list once
// per node and caches it, while execution_order() is re-evaluated on every execution, so the decode stages of a
// dynamic node cannot be dropped whatever the rest of the geometry is.
//
// Position i of the list is exactly stage index i, and the order in every list is that of SingleSourceStage, so an
// index is never out of bounds of the list it is used with and never names a different kernel in another form:
//   0 DECODE, 1 DECODE_FINALIZATION, 2 PREFILL.
// A static prefill list has size 1 (index 0 = prefill), a static decode list size 2 (0 = decode, 1 = finalization) and
// a dynamic list size 3. stage_idx selects the kernel by position in the list, and dispatch() resolves index 0 by the
// run-time extent (decode for Lq == 1, prefill otherwise), which is the only place where the same index means two
// kernels — and that is exactly the dynamic list, where index 2 is the prefill fallback.
std::vector<StageSpec> single_source_stages(const Geometry& g, const Config& c, const NodeView& view) {
    const auto impl = select_kernel_impl(view.device);
    if (lq_is_one(view)) {
        return {decode_stage(g, c, impl), decode_finalization_stage(g, impl)};
    }
    if (!is_static_lq(view)) {
        return {decode_stage(g, c, impl), decode_finalization_stage(g, impl), prefill_stage(g, c, impl)};
    }
    return {prefill_stage(g, c, impl)};
}

}  // namespace

// One implementation shared by the providers: the variant (source form, write-back) is the only difference.
template <BsaVariant variant>
std::string BlockSparseAttentionProviderImpl<variant>::provider_id() const {
    switch (variant) {
    case BsaVariant::SINGLE_SOURCE:
        return "BlockSparseAttention@ve1";
    case BsaVariant::DUAL_SOURCE:
        return "DualSourceBlockSparseAttention@ve1";
    default:
        return "BlockSparseAttentionWithCacheWrite@ve1";
    }
}

template <BsaVariant variant>
std::string BlockSparseAttentionProviderImpl<variant>::content_hash() const {
    // Provider logic (every source of the library) and kernel sources: a change invalidates cached models that
    // contain the operation.
    return std::string(kernels::sources_hash) + ":" + kernels::block_sparse_attention_prefill_cm_hash + ";" +
           kernels::block_sparse_attention_prefill_multisource_cm_hash + ";" +
           kernels::block_sparse_attention_decode_cm_hash + ";" +
           kernels::block_sparse_attention_decode_finalization_cm_hash + ";" +
           kernels::block_sparse_attention_cache_write_cm_hash + ";" + kernels::block_sparse_attention_prefill_cl_hash +
           ";" + kernels::block_sparse_attention_prefill_multisource_cl_hash + ";" +
           kernels::block_sparse_attention_decode_cl_hash + ";" +
           kernels::block_sparse_attention_decode_finalization_cl_hash + ";" +
           kernels::block_sparse_attention_cache_write_cl_hash + kernel_impl_hash_tag();
}

template <BsaVariant variant>
bool BlockSparseAttentionProviderImpl<variant>::validate(const NodeView& view) const {
    // Fixed arity per op class: BlockSparseAttention 5 inputs, DualSourceBlockSparseAttention 7,
    // BlockSparseAttentionWithCacheWrite 8. The op that builds the node already rejects anything else; this covers a
    // node imported from an IR.
    if (view.inputs.size() != expected_inputs(variant) || view.outputs.size() != 1 ||
        !kernel_device_supported(view.device)) {
        return false;
    }
    const auto c = get_config<variant>(view);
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
        if (wi.type != ov::element::i32 && wi.type != ov::element::i64) {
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
    // GPU-only limit: the kernels index block_mask as [Bm, Hq, ...] with Bm in {1, B} (Bm == 1 is broadcast across the
    // batch, which is what DraftBlockMask produces). A head-broadcast mask (Hm in {1, Hkv}) is valid for the operation
    // and its reference but unsupported on this device: it is reported as unsupported (query_model) and compilation
    // throws, like the other device limits above (f16 only, block size 128/256).
    // BlockSparseAttentionGpu.BroadcastBlockMaskIsRejected pins the head case.
    if (!is_static_dim(mask, 0) || !is_static_dim(mask, 1) ||
        (mask.dims[0] != 1 && mask.dims[0] != q.dims[0]) || mask.dims[1] != q.dims[2]) {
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
    // The OCL kernels read head_size in chunks of 16 for every variant.
    if (select_kernel_impl(view.device) != KernelImpl::CM && q.dims[3] % 16 != 0) {
        return false;
    }
    return true;
}

template <BsaVariant variant>
std::vector<TensorDesc> BlockSparseAttentionProviderImpl<variant>::infer_outputs(const NodeView& view) const {
    const auto c = get_config<variant>(view);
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

template <BsaVariant variant>
std::vector<uint32_t> BlockSparseAttentionProviderImpl<variant>::host_read_inputs(const NodeView& view) const {
    return {get_config<variant>(view).scale_idx};
}

template <BsaVariant variant>
std::vector<uint32_t> BlockSparseAttentionProviderImpl<variant>::inout_inputs(const NodeView& /*view*/) const {
    if constexpr (variant == BsaVariant::CACHE_WRITE) {
        // key_cache / value_cache: the inputs of cache_write_stage() declared ArgKind::INOUT.
        return {1, 2};
    }
    return {};
}

template <BsaVariant variant>
std::vector<StageSpec> BlockSparseAttentionProviderImpl<variant>::make_stages(const NodeView& view) const {
    const auto c = get_config<variant>(view);
    const auto g = get_geometry(view, c);
    if (c.multisource) {
        const auto impl = select_kernel_impl(view.device);
        std::vector<StageSpec> stages{prefill_multisource_stage(g, c, impl)};
        if (c.write_to_cache) {
            stages.push_back(cache_write_stage(view, c, true, impl));
            stages.push_back(cache_write_stage(view, c, false, impl));
        }
        return stages;
    }
    return single_source_stages(g, c, view);
}

template <BsaVariant variant>
std::vector<BufferSpec> BlockSparseAttentionProviderImpl<variant>::internal_buffers(const RuntimeView& view) const {
    const auto c = get_config<variant>(view);
    if (!is_decode(view, c)) {
        return {};
    }
    // The scratch belongs to decode_stage() / decode_finalization_stage(). A RuntimeView always carries a concrete Lq,
    // so !is_decode() already covers both static and run-time Lq > 1: only a decode execution allocates the scratch.
    const auto g = get_geometry(view, c);
    const size_t bh = g.B * g.Hq;
    const size_t num_partitions = num_kv_partitions(g.Lk);
    return {BufferSpec{bh * num_partitions, ov::element::f32},
            BufferSpec{bh * num_partitions, ov::element::f32},
            BufferSpec{bh * num_partitions * g.head_size, ov::element::f16}};
}

template <BsaVariant variant>
std::vector<uint32_t> BlockSparseAttentionProviderImpl<variant>::execution_order(const RuntimeView& view,
                                                                                 size_t n_stages) const {
    const auto c = get_config<variant>(view);
    if (c.multisource) {
        std::vector<uint32_t> order(n_stages);
        for (uint32_t i = 0; i < n_stages; i++) {
            order[i] = i;  // attention first, then the in-place cache write-back
        }
        return order;
    }
    if (n_stages == 1) {
        // A single stage is the static prefill form: index 0 of a size-1 list is the prefill kernel.
        return {DECODE};
    }
    if (n_stages == 2) {
        // The static decode form: decode, then its finalization.
        return {DECODE, DECODE_FINALIZATION};
    }
    // Dynamic Lq: one implementation carries all three stages and the runtime extent selects the path.
    if (is_decode(view, c)) {
        return {DECODE, DECODE_FINALIZATION};
    }
    return {PREFILL};
}

template <BsaVariant variant>
void BlockSparseAttentionProviderImpl<variant>::dispatch(uint32_t stage_idx,
                                                         const RuntimeView& view,
                                                         DispatchSpec& out) const {
    const auto c = get_config<variant>(view);
    const auto g = get_geometry(view, c);
    const auto impl = select_kernel_impl(view.device);
    const size_t q_step = cm_q_step(view.device);
    const bool ocl = impl != KernelImpl::CM;
    out.scalars.clear();

    if (c.multisource) {
        if (stage_idx == CACHE_WRITE_K || stage_idx == CACHE_WRITE_V) {
            dispatch_cache_write(view, c, stage_idx == CACHE_WRITE_K, impl, out);
            return;
        }
        OPENVINO_ASSERT(stage_idx == PREFILL_MS, view.provider_id, ": unexpected stage ", stage_idx);
        dispatch_prefill(impl, q_step, g, out);
        out.scalars.push_back(Scalar::make_f32(read_scale(view, c)));
        out.scalars.push_back(Scalar::make_i32(static_cast<int32_t>(g.Lq)));
        out.scalars.push_back(Scalar::make_i32(static_cast<int32_t>(g.Lk_cache)));
        out.scalars.push_back(Scalar::make_i32(static_cast<int32_t>(g.Lk_cur)));
        out.scalars.push_back(Scalar::make_i32(static_cast<int32_t>(ceil_div(g.Lq, c.block_size_q))));
        out.scalars.push_back(Scalar::make_i32(static_cast<int32_t>(ceil_div(g.Lk_cache, c.block_size_kv))));
        out.scalars.push_back(Scalar::make_i32(static_cast<int32_t>(ceil_div(g.Lk_cur, c.block_size_kv))));
        return;
    }

    const size_t num_partitions = num_kv_partitions(g.Lk);

    // stage_idx is the position in the stage list make_stages() returned for this node (SingleSourceStage order).
    if (stage_idx == PREFILL) {
        dispatch_prefill(impl, q_step, g, out);
        out.scalars.push_back(Scalar::make_f32(read_scale(view, c)));
        out.scalars.push_back(Scalar::make_i32(static_cast<int32_t>(g.Lq)));
        out.scalars.push_back(Scalar::make_i32(static_cast<int32_t>(g.Lk)));
        out.scalars.push_back(Scalar::make_i32(static_cast<int32_t>(ceil_div(g.Lq, c.block_size_q))));
        out.scalars.push_back(Scalar::make_i32(static_cast<int32_t>(ceil_div(g.Lk, c.block_size_kv))));
        return;
    }
    if (stage_idx == DECODE_FINALIZATION) {
        // OCL: one subgroup per (batch, head), lanes over head_size.
        out.gws = {ocl ? kOclSimd : 1, g.B * g.Hq, 1};
        out.lws = {ocl ? kOclSimd : 1, 1, 1};
        out.scalars.push_back(Scalar::make_i32(static_cast<int32_t>(num_partitions)));
        return;
    }
    if (stage_idx == DECODE) {
        if (!is_decode(view, c)) {
            // Index 0 is the only position whose kernel depends on the run-time extent: it is decode in the size-2
            // static list and in a dynamic list, and prefill in the size-1 static prefill list.
            dispatch_prefill(impl, q_step, g, out);
            out.scalars.push_back(Scalar::make_f32(read_scale(view, c)));
            out.scalars.push_back(Scalar::make_i32(static_cast<int32_t>(g.Lq)));
            out.scalars.push_back(Scalar::make_i32(static_cast<int32_t>(g.Lk)));
            out.scalars.push_back(Scalar::make_i32(static_cast<int32_t>(ceil_div(g.Lq, c.block_size_q))));
            out.scalars.push_back(Scalar::make_i32(static_cast<int32_t>(ceil_div(g.Lk, c.block_size_kv))));
            return;
        }
        // OCL: one subgroup per (batch, head, partition).
        out.gws = {ocl ? kOclSimd : 1, g.B * g.Hq, num_partitions};
        out.lws = {ocl ? kOclSimd : 1, 1, 1};
        out.scalars.push_back(Scalar::make_f32(read_scale(view, c)));
        out.scalars.push_back(Scalar::make_i32(static_cast<int32_t>(g.Lk)));
        out.scalars.push_back(Scalar::make_i32(static_cast<int32_t>(ceil_div(g.Lk, c.block_size_kv))));
        return;
    }
    OPENVINO_THROW(view.provider_id, ": unexpected stage ", stage_idx);
}

template class BlockSparseAttentionProviderImpl<BsaVariant::SINGLE_SOURCE>;  // BlockSparseAttention
template class BlockSparseAttentionProviderImpl<BsaVariant::DUAL_SOURCE>;    // DualSourceBlockSparseAttention
template class BlockSparseAttentionProviderImpl<BsaVariant::CACHE_WRITE>;    // BlockSparseAttentionWithCacheWrite

}  // namespace ov::op::extension::gpu
