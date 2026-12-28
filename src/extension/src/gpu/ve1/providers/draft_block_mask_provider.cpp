// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "draft_block_mask_provider.hpp"

#include <cmath>

#include "cm_provider_utils.hpp"
#include "embedded_kernels.hpp"
#include "openvino/extension/dev/ops/ve1/draft_block_mask.hpp"

namespace ov::op::extension::gpu {
namespace {

using namespace ov::intel_gpu::ext;

// Work items finding the top-k threshold of one (head, temporal group); TOPK_LOCAL_SIZE of the kernel.
constexpr size_t kTopkLocalSize = 32;

enum InternalBuffer : uint32_t { POOLED_Q = 0, POOLED_K = 1, RAW_SCORES = 2, PROBS = 3 };
enum class PoolSource { QUERY, KEY_CACHE, KEY_CUR };

// Stage indices: [pool_q, pool_k, pool_k_cur, score_softmax, topk_mask].
enum Stage : uint32_t { POOL_Q = 0, POOL_K = 1, POOL_K_CUR = 2, SCORE_SOFTMAX = 3, TOPK_MASK = 4 };

// The fixed input layout of ve1::DraftBlockMask: [q, k_ring, k_cur, local_mask, topk, valid_slots].
using Input = ve1::DraftBlockMask;
constexpr uint32_t kQ = Input::Q_WINDOWS;
constexpr uint32_t kKRing = Input::K_RING;
constexpr uint32_t kKCur = Input::K_CUR;
constexpr uint32_t kLocalMask = Input::LOCAL_MASK;
constexpr uint32_t kTopk = Input::TOPK;
constexpr uint32_t kValidSlots = Input::VALID_SLOTS;

struct Config {
    int64_t num_heads = 0;
    int64_t num_slots = 0;
    bool compressed = false;  // k_ring is the raw rank-4 u8 int8 cache
    bool by_channel = false;  // BY_CHANNEL (else BY_TOKEN) quantization of the compressed k_ring
    bool valid_layout = false;
};

Config get_config(const NodeView& view) {
    Config c;
    c.num_heads = view.attrs.at("num_heads").as<int64_t>();
    c.num_slots = view.attrs.at("num_slots").as<int64_t>();
    const auto layout = view.attrs.at("k_ring_layout").as<std::string>();
    c.compressed = layout != ve1::DraftBlockMask::kLayoutUncompressed;
    c.by_channel = layout == ve1::DraftBlockMask::kLayoutU8ByChannel;
    c.valid_layout = layout == ve1::DraftBlockMask::kLayoutUncompressed ||
                     layout == ve1::DraftBlockMask::kLayoutU8ByToken || c.by_channel;
    return c;
}

// Mirrors resolve_geometry() of the fork's CM implementation: values are 0 while dynamic.
struct Geometry {
    size_t num_heads = 0;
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
};

Geometry get_geometry(const NodeView& view, const Config& c) {
    const auto& q = view.inputs.at(kQ);
    const auto& k = view.inputs.at(kKRing);
    const auto& mask = view.inputs.at(kLocalMask);
    OPENVINO_ASSERT(c.num_heads > 0 && c.num_slots > 0, view.provider_id, ": num_heads and num_slots must be positive");
    OPENVINO_ASSERT(q.dims.size() == 3 && is_static_dim(q, 1) && is_static_dim(q, 2),
                    view.provider_id,
                    ": requires a static block_s/D on q_windows");
    OPENVINO_ASSERT((k.dims.size() == 3 || k.dims.size() == 4) && is_static_dim(k, 2),
                    view.provider_id,
                    ": requires a static dim 2 on k_ring_windows");
    OPENVINO_ASSERT(mask.dims.size() == 2, view.provider_id, ": local_mask must be rank 2");
    Geometry g;
    g.num_heads = static_cast<size_t>(c.num_heads);
    g.Nq = dim_or_zero(q, 0);
    g.block_s = dim_or_zero(q, 1);
    const size_t D = dim_or_zero(q, 2);
    OPENVINO_ASSERT(D % g.num_heads == 0, view.provider_id, ": D must be divisible by num_heads");
    g.head_dim = D / g.num_heads;
    // Raw int8 cache [1, Lk_cache, Hkv, E(+meta)]: windows are derived as Lk_cache / block_s.
    g.Nk_cache = k.dims.size() == 4 ? (g.block_s > 0 ? dim_or_zero(k, 1) / g.block_s : 0) : dim_or_zero(k, 0);
    g.Nk_cur = dim_or_zero(view.inputs.at(kKCur), 0);
    g.Nk = g.Nk_cache + g.Nk_cur;
    g.windows_per_slot = g.Nk_cache / static_cast<size_t>(c.num_slots);
    const size_t mask_hw_q = dim_or_zero(mask, 0);
    const size_t mask_hw_k = dim_or_zero(mask, 1);
    OPENVINO_ASSERT(mask_hw_q == 0 || mask_hw_k == 0 || mask_hw_q == mask_hw_k,
                    view.provider_id,
                    ": local_mask must be square");
    if (mask_hw_q > 0 && g.Nq > 0) {
        g.hw_q = mask_hw_q;
        g.seqlen = g.Nq / mask_hw_q;
    }
    g.hw_k = mask_hw_k > 0 ? mask_hw_k : (g.seqlen > 0 && g.Nk > 0 ? g.Nk / g.seqlen : 0);
    return g;
}

// Ring windows holding real history. `valid_slots` is a runtime value: a negative one would wrap around as an unsigned
// window count and one beyond num_slots would claim ring windows that do not exist, so both are rejected here, the
// single place every stage (dispatch(), execution_order()) reads it through.
int32_t valid_k_windows_cache(const RuntimeView& view, const Config& c, const Geometry& g) {
    const auto valid_slots = host_int(require_host_input(view, kValidSlots));
    OPENVINO_ASSERT(valid_slots >= 0 && valid_slots <= c.num_slots,
                    view.provider_id,
                    ": valid_slots (",
                    valid_slots,
                    ") must be in [0, num_slots=",
                    c.num_slots,
                    "]");
    return static_cast<int32_t>(valid_slots) * static_cast<int32_t>(g.windows_per_slot);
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
    }
    return s;
}

StageSpec pool_stage(const Config& c, const Geometry& g, PoolSource src, KernelImpl impl) {
    static const char* names[] = {"pool_q", "pool_k", "pool_k_cur"};
    auto s = make_stage(names[static_cast<int>(src)],
                        impl,
                        kernels::draft_block_mask_pool_cm,
                        kernels::draft_block_mask_pool_cl);
    s.defines = {{"NUM_HEADS", std::to_string(g.num_heads)},
                 {"HEAD_DIM", std::to_string(g.head_dim)},
                 {"WINDOW_TOKENS", std::to_string(g.block_s)},
                 {"HAS_OUT_ROW_OFFSET", src == PoolSource::KEY_CUR ? "1" : "0"}};
    const bool compressed_src = src == PoolSource::KEY_CACHE && c.compressed;
    if (compressed_src) {
        s.defines.emplace_back("K_CACHE_COMPRESSION", c.by_channel ? "2" : "1");
    }
    const uint32_t input_idx = src == PoolSource::QUERY ? kQ : (src == PoolSource::KEY_CACHE ? kKRing : kKCur);
    const uint32_t buffer_idx = src == PoolSource::QUERY ? POOLED_Q : POOLED_K;
    s.args = {{ArgKind::INPUT, input_idx}, {ArgKind::INTERNAL, buffer_idx}};
    if (src == PoolSource::KEY_CUR || compressed_src) {
        s.args.push_back({ArgKind::SCALAR, 0});  // out_row_offset (KEY_CUR) or lk_cache_raw (compressed cache)
    }
    return s;
}

StageSpec score_softmax_stage(const Geometry& g, KernelImpl impl) {
    auto s = make_stage("score_softmax",
                        impl,
                        kernels::draft_block_mask_score_softmax_cm,
                        kernels::draft_block_mask_score_softmax_cl);
    s.defines = {{"NUM_HEADS", std::to_string(g.num_heads)},
                 {"HEAD_DIM", std::to_string(g.head_dim)},
                 {"HAS_CACHE_VALID_MASK", "1"},
                 {"NUM_K_WINDOWS_CACHE", std::to_string(g.Nk_cache)}};
    s.args = {{ArgKind::INTERNAL, POOLED_Q},
              {ArgKind::INTERNAL, POOLED_K},
              {ArgKind::INPUT, kLocalMask},
              {ArgKind::INTERNAL, RAW_SCORES},
              {ArgKind::INTERNAL, PROBS},
              {ArgKind::SCALAR, 0},   // num_q_windows
              {ArgKind::SCALAR, 1},   // num_k_windows
              {ArgKind::SCALAR, 2},   // spatial_windows (HWq)
              {ArgKind::SCALAR, 3},   // spatial_windows_k (HWk)
              {ArgKind::SCALAR, 4},   // scale
              {ArgKind::SCALAR, 5}};  // valid_k_windows_cache
    return s;
}

StageSpec topk_stage(const Geometry& g, KernelImpl impl) {
    auto s =
        make_stage("topk_mask", impl, kernels::draft_block_mask_topk_mask_cm, kernels::draft_block_mask_topk_mask_cl);
    s.defines = {{"NUM_HEADS", std::to_string(g.num_heads)}, {"TOPK_LOCAL_SIZE", std::to_string(kTopkLocalSize)}};
    s.args = {{ArgKind::INTERNAL, PROBS},
              {ArgKind::OUTPUT, 0},
              {ArgKind::SCALAR, 0},   // num_q_windows
              {ArgKind::SCALAR, 1},   // num_k_windows
              {ArgKind::SCALAR, 2},   // spatial_windows
              {ArgKind::SCALAR, 3}};  // topk
    return s;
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
           kernels::draft_block_mask_score_softmax_cm_hash + ";" + kernels::draft_block_mask_topk_mask_cm_hash + ";" +
           kernels::draft_block_mask_pool_cl_hash + ";" + kernels::draft_block_mask_score_softmax_cl_hash + ";" +
           kernels::draft_block_mask_topk_mask_cl_hash + kernel_impl_hash_tag();
}

bool DraftBlockMaskProvider::validate(const NodeView& view) const {
    // Fixed arity: [q, k_ring, k_cur, local_mask, topk, valid_slots].
    if (view.inputs.size() != Input::kInputs || view.outputs.size() != 1 || !kernel_device_supported(view.device)) {
        return false;
    }
    const auto c = get_config(view);
    if (!c.valid_layout || c.num_slots <= 0) {
        return false;
    }
    const auto& q = view.inputs[kQ];
    const auto& k = view.inputs[kKRing];
    const auto& mask = view.inputs[kLocalMask];
    if (c.num_heads <= 0 || q.dims.size() != 3 || !is_static_dim(q, 1) || !is_static_dim(q, 2) ||
        q.dims[2] % c.num_heads != 0 || mask.dims.size() != 2) {
        return false;
    }
    // The k_ring layout is explicit: the raw int8 cache is rank 4 u8 (u8 is the only legal type of a rank-4
    // k_ring), the uncompressed ring a rank-3 f16 view.
    if (c.compressed ? (k.type != ov::element::u8 || k.dims.size() != 4)
                     : (k.type != ov::element::f16 || k.dims.size() != 3)) {
        return false;
    }
    if (!is_static_dim(k, 2) || q.type != ov::element::f16) {
        return false;
    }
    if (mask.type != ov::element::u8 && mask.type != ov::element::i8 && mask.type != ov::element::boolean) {
        return false;
    }
    if (view.inputs[kKCur].type != ov::element::f16) {
        return false;
    }
    if (!is_int(view.inputs[kTopk].type) || !is_int(view.inputs[kValidSlots].type)) {
        return false;
    }
    return true;
}

std::vector<TensorDesc> DraftBlockMaskProvider::infer_outputs(const NodeView& view) const {
    const auto& q = view.inputs.at(kQ);
    const auto& k = view.inputs.at(kKRing);
    int64_t nk_ring = -1;
    if (k.dims.size() == 4) {
        if (k.dims[1] >= 0 && q.dims.size() == 3 && q.dims[1] > 0) {
            nk_ring = k.dims[1] / q.dims[1];
        }
    } else if (!k.dims.empty()) {
        nk_ring = k.dims[0];
    }
    const auto& cur = view.inputs.at(kKCur);
    const int64_t nk_cur = cur.dims.empty() ? -1 : cur.dims[0];
    const int64_t nk = nk_ring >= 0 && nk_cur >= 0 ? nk_ring + nk_cur : -1;
    TensorDesc out;
    out.type = ov::element::u8;  // boolean mask, one byte per element
    // One batch slice: the mask is batch-independent, the attention ops broadcast a mask of batch 1.
    out.dims = {1, get_config(view).num_heads, q.dims.empty() ? -1 : q.dims[0], nk};
    return {out};
}

std::vector<uint32_t> DraftBlockMaskProvider::host_read_inputs(const NodeView& /*view*/) const {
    // valid_slots selects the stage order (execution_order() skips pool_k when there is no valid history), so it
    // must be read on the host. topk is only a scalar consumed by the kernel; it is listed here because it shares
    // the same single host read of the inputs.
    return {kTopk, kValidSlots};
}

std::vector<StageSpec> DraftBlockMaskProvider::make_stages(const NodeView& view) const {
    const auto c = get_config(view);
    const auto g = get_geometry(view, c);
    const auto impl = select_kernel_impl(view.device);
    return {pool_stage(c, g, PoolSource::QUERY, impl),
            pool_stage(c, g, PoolSource::KEY_CACHE, impl),
            pool_stage(c, g, PoolSource::KEY_CUR, impl),
            score_softmax_stage(g, impl),
            topk_stage(g, impl)};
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
    const bool skip_pool_k = valid_k_windows_cache(view, c, get_geometry(view, c)) == 0;
    for (uint32_t i = 0; i < n_stages; i++) {
        if (!(skip_pool_k && i == POOL_K)) {
            order.push_back(i);
        }
    }
    return order;
}

void DraftBlockMaskProvider::dispatch(uint32_t stage_idx, const RuntimeView& view, DispatchSpec& out) const {
    const auto c = get_config(view);
    const auto g = get_geometry(view, c);
    // OCL: one subgroup (lws kOclSimd along dim 0) per CM thread of the pool / score_softmax stages.
    const size_t simd = select_kernel_impl(view.device) == KernelImpl::CM ? 1 : kOclSimd;
    out.scalars.clear();
    out.lws = {simd, 1, 1};

    switch (stage_idx) {
    case POOL_Q:
        out.gws = {g.Nq * simd, g.num_heads, 1};
        return;
    case POOL_K:
        out.gws = {g.Nk_cache * simd, g.num_heads, 1};
        if (c.compressed) {
            out.scalars.push_back(Scalar::make_i32(static_cast<int32_t>(g.Nk_cache * g.block_s)));  // lk_cache_raw
        }
        return;
    case POOL_K_CUR:
        out.gws = {g.Nk_cur * simd, g.num_heads, 1};
        out.scalars.push_back(Scalar::make_i32(static_cast<int32_t>(g.Nk_cache)));  // out_row_offset
        return;
    case SCORE_SOFTMAX:
        out.gws = {g.Nq * simd, g.num_heads, 1};
        out.scalars = {Scalar::make_i32(static_cast<int32_t>(g.Nq)),
                       Scalar::make_i32(static_cast<int32_t>(g.Nk)),
                       Scalar::make_i32(static_cast<int32_t>(g.hw_q)),
                       Scalar::make_i32(static_cast<int32_t>(g.hw_k)),
                       Scalar::make_f32(1.0f / std::sqrt(static_cast<float>(g.head_dim))),
                       Scalar::make_i32(valid_k_windows_cache(view, c, g))};
        return;
    case TOPK_MASK: {
        const int64_t topk = host_int(require_host_input(view, kTopk));
        out.gws = {g.num_heads, g.seqlen, kTopkLocalSize};
        out.lws = {1, 1, kTopkLocalSize};
        out.scalars = {Scalar::make_i32(static_cast<int32_t>(g.Nq)),
                       Scalar::make_i32(static_cast<int32_t>(g.Nk)),
                       Scalar::make_i32(static_cast<int32_t>(g.hw_q)),
                       Scalar::make_i32(static_cast<int32_t>(topk))};
        return;
    }
    default:
        OPENVINO_THROW(view.provider_id, ": unexpected stage ", stage_idx);
    }
}

}  // namespace ov::op::extension::gpu
