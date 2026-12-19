// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "draft_block_mask_provider.hpp"

#include <cmath>

#include "cm_provider_utils.hpp"
#include "embedded_kernels.hpp"

namespace ov::op::extension::gpu {
namespace {

using namespace ov::intel_gpu::ext;

// Work items finding the top-k threshold of one (head, temporal group); TOPK_LOCAL_SIZE of the kernel.
constexpr size_t kTopkLocalSize = 32;

enum InternalBuffer : uint32_t { POOLED_Q = 0, POOLED_K = 1, RAW_SCORES = 2, PROBS = 3 };
enum class PoolSource { QUERY, KEY_CACHE, KEY_CUR };

struct Config {
    int64_t num_heads = 0;
    int64_t seqlen = 0;
    int64_t topk = 0;
    int64_t batch_size = 1;
    int64_t num_slots = 0;
    bool key_cache_by_channel = false;
    bool multisource = false;
    bool runtime_seqlen_topk = false;
    bool has_valid_slots = false;
    uint32_t mask_idx = 0;
    uint32_t seqlen_idx = 3;
    uint32_t topk_idx = 0;
    uint32_t valid_slots_idx = 6;
};

Config get_config(const NodeView& view) {
    Config c;
    c.num_heads = view.attrs.at("num_heads").as<int64_t>();
    c.seqlen = view.attrs.at("seqlen").as<int64_t>();
    c.topk = view.attrs.at("topk").as<int64_t>();
    c.batch_size = view.attrs.at("batch_size").as<int64_t>();
    c.num_slots = view.attrs.at("num_slots").as<int64_t>();
    c.key_cache_by_channel = view.attrs.at("key_cache_by_channel").as<bool>();
    // The source shape and the valid_slots form are attributes. The runtime forms carry `seqlen` (a compatibility
    // placeholder in front of `topk`, see docs/ops/draft_block_mask.md) + `topk`.
    const auto read_bool = [&view](const char* name) {
        const auto it = view.attrs.find(name);
        return it != view.attrs.end() && it->second.as<bool>();
    };
    c.multisource = read_bool("multisource");
    c.has_valid_slots = read_bool("has_valid_slots");
    const size_t n = view.inputs.size();
    const size_t runtime_form = c.multisource ? (c.has_valid_slots ? 7u : 6u) : 5u;
    c.runtime_seqlen_topk = n == runtime_form;
    c.mask_idx = c.multisource ? 3 : 2;
    c.seqlen_idx = c.multisource ? 4 : 3;
    c.topk_idx = c.multisource ? 5 : 4;
    c.valid_slots_idx = 6;
    return c;
}

// Mirrors resolve_geometry() of the fork's CM implementation: values are 0 while dynamic.
struct Geometry {
    size_t num_heads = 0;
    size_t batch_size = 1;
    size_t Nq = 0;
    size_t Nk = 0;
    size_t Nk_cache = 0;
    size_t Nk_cur = 0;
    size_t block_s = 0;
    size_t head_dim = 0;
    size_t seqlen = 0;
    size_t hw_q = 0;  // spatial windows of a query temporal group (local_mask rows)
    size_t hw_k = 0;  // local_mask columns
    size_t windows_per_slot = 0;
    bool k_compressed = false;
};

Geometry get_geometry(const NodeView& view, const Config& c) {
    const auto& q = view.inputs.at(0);
    const auto& k = view.inputs.at(1);
    const auto& mask = view.inputs.at(c.mask_idx);
    OPENVINO_ASSERT(c.num_heads > 0, view.provider_id, ": num_heads must be positive");
    OPENVINO_ASSERT(q.dims.size() == 3 && is_static_dim(q, 1) && is_static_dim(q, 2),
                    view.provider_id,
                    ": requires a static block_s/D on q_windows");
    OPENVINO_ASSERT((k.dims.size() == 3 || k.dims.size() == 4) && is_static_dim(k, 2),
                    view.provider_id,
                    ": requires a static dim 2 on k_windows");
    OPENVINO_ASSERT(mask.dims.size() == 2, view.provider_id, ": local_mask must be rank 2");
    Geometry g;
    g.num_heads = static_cast<size_t>(c.num_heads);
    g.batch_size = static_cast<size_t>(c.batch_size);
    g.Nq = dim_or_zero(q, 0);
    g.block_s = dim_or_zero(q, 1);
    const size_t D = dim_or_zero(q, 2);
    OPENVINO_ASSERT(D % g.num_heads == 0, view.provider_id, ": D must be divisible by num_heads");
    g.head_dim = D / g.num_heads;
    g.k_compressed = c.multisource && k.type == ov::element::u8;
    if (!c.multisource) {
        g.Nk = dim_or_zero(k, 0);
    } else {
        // Raw int8 cache [1, Lk_cache, Hkv, E(+meta)]: windows are derived as Lk_cache / block_s.
        g.Nk_cache = k.dims.size() == 4 ? (g.block_s > 0 ? dim_or_zero(k, 1) / g.block_s : 0) : dim_or_zero(k, 0);
        g.Nk_cur = dim_or_zero(view.inputs.at(2), 0);
        g.Nk = g.Nk_cache + g.Nk_cur;
    }
    if (c.has_valid_slots) {
        OPENVINO_ASSERT(c.num_slots > 0, view.provider_id, ": num_slots must be positive");
        g.windows_per_slot = g.Nk_cache / static_cast<size_t>(c.num_slots);
    }
    const size_t mask_hw_q = dim_or_zero(mask, 0);
    const size_t mask_hw_k = dim_or_zero(mask, 1);
    OPENVINO_ASSERT(mask_hw_q == 0 || mask_hw_k == 0 || mask_hw_q == mask_hw_k,
                    view.provider_id,
                    ": local_mask must be square");
    if (mask_hw_q > 0 && g.Nq > 0) {
        g.hw_q = mask_hw_q;
        g.seqlen = g.Nq / mask_hw_q;
    } else if (!c.runtime_seqlen_topk && c.seqlen > 0) {
        g.seqlen = static_cast<size_t>(c.seqlen);
        g.hw_q = g.Nq > 0 ? g.Nq / g.seqlen : 0;
    }
    g.hw_k = mask_hw_k > 0 ? mask_hw_k : (g.seqlen > 0 && g.Nk > 0 ? g.Nk / g.seqlen : 0);
    return g;
}

int32_t valid_k_windows_cache(const RuntimeView& view, const Config& c, const Geometry& g) {
    const auto valid_slots = host_int(require_host_input(view, c.valid_slots_idx));
    return static_cast<int32_t>(valid_slots) * static_cast<int32_t>(g.windows_per_slot);
}

StageSpec make_stage(std::string name, const char* source) {
    StageSpec s;
    s.name = std::move(name);
    s.language = KernelLanguage::CM;
    s.source = source;
    s.build_options = cm_build_options();
    return s;
}

StageSpec pool_stage(const NodeView& view, const Config& c, const Geometry& g, PoolSource src) {
    static const char* names[] = {"pool_q", "pool_k", "pool_k_cur"};
    auto s = make_stage(names[static_cast<int>(src)], kernels::draft_block_mask_pool_cm);
    s.defines = {{"NUM_HEADS", std::to_string(g.num_heads)},
                 {"HEAD_DIM", std::to_string(g.head_dim)},
                 {"WINDOW_TOKENS", std::to_string(g.block_s)},
                 {"HAS_OUT_ROW_OFFSET", src == PoolSource::KEY_CUR ? "1" : "0"}};
    const bool compressed_src = src == PoolSource::KEY_CACHE && view.inputs.at(1).type == ov::element::u8;
    if (compressed_src) {
        s.defines.emplace_back("K_CACHE_COMPRESSION", c.key_cache_by_channel ? "2" : "1");
    }
    const uint32_t input_idx = src == PoolSource::QUERY ? 0 : (src == PoolSource::KEY_CACHE ? 1 : 2);
    const uint32_t buffer_idx = src == PoolSource::QUERY ? POOLED_Q : POOLED_K;
    s.args = {{ArgKind::INPUT, input_idx}, {ArgKind::INTERNAL, buffer_idx}};
    if (src == PoolSource::KEY_CUR || compressed_src) {
        s.args.push_back({ArgKind::SCALAR, 0});  // out_row_offset (KEY_CUR) or lk_cache_raw (compressed cache)
    }
    return s;
}

StageSpec score_softmax_stage(const Config& c, const Geometry& g) {
    auto s = make_stage("score_softmax", kernels::draft_block_mask_score_softmax_cm);
    s.defines = {{"NUM_HEADS", std::to_string(g.num_heads)},
                 {"HEAD_DIM", std::to_string(g.head_dim)},
                 {"HAS_CACHE_VALID_MASK", c.has_valid_slots ? "1" : "0"}};
    if (c.has_valid_slots) {
        s.defines.emplace_back("NUM_K_WINDOWS_CACHE", std::to_string(g.Nk_cache));
    }
    s.args = {{ArgKind::INTERNAL, POOLED_Q},
              {ArgKind::INTERNAL, POOLED_K},
              {ArgKind::INPUT, c.mask_idx},
              {ArgKind::INTERNAL, RAW_SCORES},
              {ArgKind::INTERNAL, PROBS},
              {ArgKind::SCALAR, 0},   // num_q_windows
              {ArgKind::SCALAR, 1},   // num_k_windows
              {ArgKind::SCALAR, 2},   // spatial_windows (HWq)
              {ArgKind::SCALAR, 3},   // spatial_windows_k (HWk)
              {ArgKind::SCALAR, 4}};  // scale
    if (c.has_valid_slots) {
        s.args.push_back({ArgKind::SCALAR, 5});  // valid_k_windows_cache
    }
    return s;
}

StageSpec topk_stage(const Geometry& g) {
    auto s = make_stage("topk_mask", kernels::draft_block_mask_topk_mask_cm);
    s.defines = {{"NUM_HEADS", std::to_string(g.num_heads)}, {"TOPK_LOCAL_SIZE", std::to_string(kTopkLocalSize)}};
    s.args = {{ArgKind::INTERNAL, PROBS},
              {ArgKind::OUTPUT, 0},
              {ArgKind::SCALAR, 0},   // num_q_windows
              {ArgKind::SCALAR, 1},   // num_k_windows
              {ArgKind::SCALAR, 2},   // spatial_windows
              {ArgKind::SCALAR, 3},   // topk
              {ArgKind::SCALAR, 4}};  // batch_size
    return s;
}

// Stage index helpers: [pool_q, pool_k, (pool_k_cur), score_softmax, topk_mask].
uint32_t score_stage_idx(const Config& c) {
    return c.multisource ? 3 : 2;
}
uint32_t topk_stage_idx(const Config& c) {
    return score_stage_idx(c) + 1;
}

bool is_int(const ov::element::Type& t) {
    return t == ov::element::i32 || t == ov::element::i64;
}

}  // namespace

std::string DraftBlockMaskProvider::provider_id() const {
    return "DraftBlockMask@ve1";
}

std::string DraftBlockMaskProvider::content_hash() const {
    // Provider logic (every source of the library) and kernel sources: a change invalidates cached models that
    // contain the operation.
    return std::string(kernels::sources_hash) + ":" + kernels::draft_block_mask_pool_cm_hash + ";" +
           kernels::draft_block_mask_score_softmax_cm_hash + ";" + kernels::draft_block_mask_topk_mask_cm_hash;
}

bool DraftBlockMaskProvider::validate(const NodeView& view) const {
    const size_t n = view.inputs.size();
    if (n < 3 || n > 7 || view.outputs.size() != 1 || !cm_device_supported(view.device)) {
        return false;
    }
    const auto c = get_config(view);
    if (c.has_valid_slots && !c.multisource) {
        return false;
    }
    // The input count must be one of the two the form allows for: the attribute form (no runtime `seqlen`/`topk`) or
    // the runtime-`seqlen`+`topk` form. Anything else is an inconsistent IR, not a form to interpret.
    const size_t attributes_form = c.multisource ? 4u : 3u;
    const size_t runtime_form = c.multisource ? (c.has_valid_slots ? 7u : 6u) : 5u;
    if (n != attributes_form && n != runtime_form) {
        return false;
    }
    // Same form table as DraftBlockMask::validate_and_infer_types(): the attribute forms need seqlen > 0 and topk > 0,
    // the runtime-`topk` forms need seqlen == -1 and topk == -1, and num_slots > 0 only for the valid_slots form. An
    // inconsistent IR is reported as unsupported instead of having its attributes silently ignored.
    if (c.runtime_seqlen_topk ? (c.seqlen != -1 || c.topk != -1) : (c.seqlen <= 0 || c.topk <= 0)) {
        return false;
    }
    if (!c.has_valid_slots && c.num_slots != 0) {
        return false;
    }
    const auto& q = view.inputs[0];
    const auto& k = view.inputs[1];
    const auto& mask = view.inputs[c.mask_idx];
    if (c.num_heads <= 0 || q.dims.size() != 3 || !is_static_dim(q, 1) || !is_static_dim(q, 2) ||
        q.dims[2] % c.num_heads != 0 || mask.dims.size() != 2) {
        return false;
    }
    const bool compressed = c.multisource && k.type == ov::element::u8;
    if (compressed && (!c.has_valid_slots || k.dims.size() != 4)) {
        return false;
    }
    if (!compressed && (k.type != ov::element::f16 || k.dims.size() != 3)) {
        return false;
    }
    if (!is_static_dim(k, 2) || q.type != ov::element::f16) {
        return false;
    }
    if (mask.type != ov::element::u8 && mask.type != ov::element::i8 && mask.type != ov::element::boolean) {
        return false;
    }
    if (c.multisource && view.inputs[2].type != ov::element::f16) {
        return false;
    }
    if (c.runtime_seqlen_topk && (!is_int(view.inputs[c.seqlen_idx].type) || !is_int(view.inputs[c.topk_idx].type))) {
        return false;
    }
    if (c.has_valid_slots && (!is_int(view.inputs[c.valid_slots_idx].type) || c.num_slots <= 0)) {
        return false;
    }
    return true;
}

std::vector<TensorDesc> DraftBlockMaskProvider::infer_outputs(const NodeView& view) const {
    const auto c = get_config(view);
    const auto& q = view.inputs.at(0);
    const auto& k = view.inputs.at(1);
    int64_t nk = -1;
    if (!c.multisource) {
        nk = k.dims.size() == 3 ? k.dims[0] : -1;
    } else {
        int64_t nk_ring = -1;
        if (k.dims.size() == 4) {
            if (k.dims[1] >= 0 && q.dims.size() == 3 && q.dims[1] > 0) {
                nk_ring = k.dims[1] / q.dims[1];
            }
        } else if (!k.dims.empty()) {
            nk_ring = k.dims[0];
        }
        const auto& cur = view.inputs.at(2);
        const int64_t nk_cur = cur.dims.empty() ? -1 : cur.dims[0];
        nk = nk_ring >= 0 && nk_cur >= 0 ? nk_ring + nk_cur : -1;
    }
    TensorDesc out;
    out.type = ov::element::u8;  // boolean mask, one byte per element
    out.dims = {c.batch_size, c.num_heads, q.dims.empty() ? -1 : q.dims[0], nk};
    return {out};
}

std::vector<uint32_t> DraftBlockMaskProvider::host_read_inputs(const NodeView& view) const {
    // valid_slots selects the stage order (execution_order() skips pool_k when there is no valid history), so it
    // must be read on the host. topk is only a scalar consumed by the kernel; it is listed here because it shares
    // the same single host read of the inputs. `seqlen` is never read: it is a compatibility placeholder whose value
    // is derived from Nq / HW (see docs/ops/draft_block_mask.md).
    const auto c = get_config(view);
    std::vector<uint32_t> idx;
    if (c.runtime_seqlen_topk) {
        idx.push_back(c.topk_idx);
    }
    if (c.has_valid_slots) {
        idx.push_back(c.valid_slots_idx);
    }
    return idx;
}

std::vector<StageSpec> DraftBlockMaskProvider::make_stages(const NodeView& view) const {
    const auto c = get_config(view);
    const auto g = get_geometry(view, c);
    std::vector<StageSpec> stages{pool_stage(view, c, g, PoolSource::QUERY),
                                  pool_stage(view, c, g, PoolSource::KEY_CACHE)};
    if (c.multisource) {
        stages.push_back(pool_stage(view, c, g, PoolSource::KEY_CUR));
    }
    stages.push_back(score_softmax_stage(c, g));
    stages.push_back(topk_stage(g));
    return stages;
}

std::vector<BufferSpec> DraftBlockMaskProvider::internal_buffers(const RuntimeView& view) const {
    const auto c = get_config(view);
    const auto g = get_geometry(view, c);
    return {BufferSpec{g.Nq * g.num_heads * g.head_dim, ov::element::f16},
            BufferSpec{g.Nk * g.num_heads * g.head_dim, ov::element::f16},
            BufferSpec{g.num_heads * g.Nq * g.Nk, ov::element::f32},
            BufferSpec{g.num_heads * g.Nq * g.Nk, ov::element::f32}};
}

std::vector<uint32_t> DraftBlockMaskProvider::execution_order(const RuntimeView& view, size_t n_stages) const {
    const auto c = get_config(view);
    std::vector<uint32_t> order;
    // With no valid history every pooled cache window is masked by score_softmax: skip pooling the cache.
    const bool skip_pool_k = c.has_valid_slots && valid_k_windows_cache(view, c, get_geometry(view, c)) == 0;
    for (uint32_t i = 0; i < n_stages; i++) {
        if (!(skip_pool_k && i == 1)) {
            order.push_back(i);
        }
    }
    return order;
}

void DraftBlockMaskProvider::dispatch(uint32_t stage_idx, const RuntimeView& view, DispatchSpec& out) const {
    const auto c = get_config(view);
    const auto g = get_geometry(view, c);
    const bool k_raw_compressed = view.inputs.at(1).type == ov::element::u8;
    out.scalars.clear();
    out.lws = {1, 1, 1};

    if (stage_idx == 0 || stage_idx == 1 || (c.multisource && stage_idx == 2)) {
        size_t n = 0;
        if (stage_idx == 0) {
            n = g.Nq;
        } else if (stage_idx == 1) {
            n = c.multisource ? g.Nk_cache : g.Nk;
            if (c.multisource && k_raw_compressed) {
                out.scalars.push_back(Scalar::make_i32(static_cast<int32_t>(g.Nk_cache * g.block_s)));  // lk_cache_raw
            }
        } else {
            n = g.Nk_cur;
            out.scalars.push_back(Scalar::make_i32(static_cast<int32_t>(g.Nk_cache)));  // out_row_offset
        }
        out.gws = {n, g.num_heads, 1};
        return;
    }
    if (stage_idx == score_stage_idx(c)) {
        out.gws = {g.Nq, g.num_heads, 1};
        out.scalars = {Scalar::make_i32(static_cast<int32_t>(g.Nq)),
                       Scalar::make_i32(static_cast<int32_t>(g.Nk)),
                       Scalar::make_i32(static_cast<int32_t>(g.hw_q)),
                       Scalar::make_i32(static_cast<int32_t>(g.hw_k)),
                       Scalar::make_f32(1.0f / std::sqrt(static_cast<float>(g.head_dim)))};
        if (c.has_valid_slots) {
            out.scalars.push_back(Scalar::make_i32(valid_k_windows_cache(view, c, g)));
        }
        return;
    }
    OPENVINO_ASSERT(stage_idx == topk_stage_idx(c), view.provider_id, ": unexpected stage ", stage_idx);
    const int64_t topk = c.runtime_seqlen_topk ? host_int(require_host_input(view, c.topk_idx)) : c.topk;
    out.gws = {g.num_heads, g.seqlen, kTopkLocalSize};
    out.lws = {1, 1, kTopkLocalSize};
    out.scalars = {Scalar::make_i32(static_cast<int32_t>(g.Nq)),
                   Scalar::make_i32(static_cast<int32_t>(g.Nk)),
                   Scalar::make_i32(static_cast<int32_t>(g.hw_q)),
                   Scalar::make_i32(static_cast<int32_t>(topk)),
                   Scalar::make_i32(static_cast<int32_t>(g.batch_size))};
}

}  // namespace ov::op::extension::gpu
