// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "draft_block_mask_provider.hpp"

#include <algorithm>
#include <numeric>
#include <cmath>

#include "embedded_kernels.hpp"
#include "openvino/extension/dev/ops/ve1/draft_block_mask.hpp"
#include "ops/common/draft_block_mask_resolve.hpp"
#include "provider_utils.hpp"

namespace ov::op::extension::gpu {
namespace {

using namespace ov::intel_gpu::ext;
using namespace ov::op::extension::ve1;

// Work items finding the top-k threshold of one (head, temporal group); TOPK_LOCAL_SIZE of the kernel.
constexpr size_t kTopkLocalSize = 32;

enum InternalBuffer : uint32_t { POOLED_Q = 0, POOLED_K = 1, RAW_SCORES = 2, PROBS = 3 };

// Smallest element count of an internal buffer (see internal_buffers()).
inline size_t kBufferFloor(size_t n) {
    return std::max<size_t>(n, 1);
}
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
// LEGACY WORKAROUND: input 6 of a node upgraded from a 7-port legacy IR (the ignored `seqlen`) is never an argument of
// any stage: every ArgKind::INPUT index below stays in [0, Input::kInputs).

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

// Define-required shape elements must be static: a stage built for a node with a dynamic dimension is reused for every
// later shape, so the static_dim() reads below turn a -1 into a build-time failure instead of a silent 0.
// Values are 0 while dynamic.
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
    OPENVINO_ASSERT(q.rank() == 3 && is_static_dim(q, 1) && is_static_dim(q, 2),
                    view.provider_id,
                    ": requires a static block_s/D on q_windows");
    OPENVINO_ASSERT((k.rank() == 3 || k.rank() == 4) && is_static_dim(k, 2),
                    view.provider_id,
                    ": requires a static dim 2 on k_ring_windows");
    OPENVINO_ASSERT(mask.rank() == 2, view.provider_id, ": local_mask must be rank 2");
    Geometry g;
    g.num_heads = static_cast<size_t>(c.num_heads);
    g.Nq = dim_or_zero(q, 0);
    // validate() requires a static block_s / D: both are JIT defines and internal-buffer sizes, never dispatch scalars.
    g.block_s = static_cast<size_t>(q.static_dim(1));
    const size_t D = static_cast<size_t>(q.static_dim(2));
    OPENVINO_ASSERT(D % g.num_heads == 0, view.provider_id, ": D must be divisible by num_heads");
    g.head_dim = D / g.num_heads;
    // Raw int8 cache [1, Lk_cache, Hkv, E(+meta)]: windows are derived as Lk_cache / block_s.
    g.Nk_cache = k.rank() == 4 ? (g.block_s > 0 ? dim_or_zero(k, 1) / g.block_s : 0) : dim_or_zero(k, 0);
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

StageSpec make_stage(std::string name, const char* source) {
    StageSpec s;
    s.name = std::move(name);
    s.language = KernelLanguage::OCL;
    s.source = source;
    return s;
}

// Defines of the stages that read valid_slots from device memory: the slot count is a static attribute, the element width
// selects how the tensor is read. The ring length travels as a dispatch scalar, never as a define.
std::vector<std::pair<std::string, std::string>> valid_slots_defines(const NodeView& view, const Config& c) {
    return {{"NUM_SLOTS", std::to_string(c.num_slots)},
            {"VALID_SLOTS_I64", view.inputs.at(kValidSlots).type == ov::element::i64 ? "1" : "0"}};
}

StageSpec pool_stage(const NodeView& view, const Config& c, const Geometry& g, PoolSource src) {
    static const char* names[] = {"pool_q", "pool_k", "pool_k_cur"};
    auto s = make_stage(names[static_cast<int>(src)], kernels::draft_block_mask_pool_cl);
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
    if (src == PoolSource::KEY_CACHE) {
        // The cache stage writes a defined row for the ring windows that hold no history yet, so that their pooled
        // vectors never depend on the content of a buffer the caller has not written.
        s.defines.emplace_back("HAS_VALID_SLOTS", "1");
        const auto valid_defines = valid_slots_defines(view, c);
        s.defines.insert(s.defines.end(), valid_defines.begin(), valid_defines.end());
        s.args.push_back({ArgKind::INPUT, kValidSlots});
        s.args.push_back({ArgKind::SCALAR, 1});  // num_k_windows_cache (slot 1: pool_k has no other scalar)
    }
    return s;
}

StageSpec score_softmax_stage(const NodeView& view, const Config& c, const Geometry& g) {
    auto s = make_stage("score_softmax", kernels::draft_block_mask_score_softmax_cl);
    s.defines = {{"NUM_HEADS", std::to_string(g.num_heads)},
                 {"HEAD_DIM", std::to_string(g.head_dim)},
                 {"HAS_CACHE_VALID_MASK", "1"}};
    const auto valid_defines = valid_slots_defines(view, c);
    s.defines.insert(s.defines.end(), valid_defines.begin(), valid_defines.end());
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
              {ArgKind::INPUT, kValidSlots},
              {ArgKind::SCALAR, 5}};  // num_k_windows_cache
    return s;
}

StageSpec topk_stage(const Geometry& g) {
    auto s = make_stage("topk_mask", kernels::draft_block_mask_topk_mask_cl);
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

// The geometry rules the operation's shape inference applies (ops/common/draft_block_mask_resolve.hpp), read from a
// node view. `why` receives the first broken rule.
bool resolve_view(const NodeView& view, DraftBlockMaskGeometry& g, std::string& why) {
    DraftBlockMaskInputs in;
    in.rank = [&](size_t i) {
        return static_cast<int64_t>(view.inputs.at(i).rank());
    };
    in.dim = [&](size_t i, size_t d) {
        return static_or_dynamic(view.inputs.at(i), d);
    };
    in.type = [&](size_t i) {
        return view.inputs.at(i).type;
    };
    return resolve_draft_block_mask(view.attrs.at("k_ring_layout").as<std::string>(),
                                    in,
                                    g,
                                    [&](const std::string& reason) {
                                        why = reason;
                                    });
}

}  // namespace

std::string DraftBlockMaskProvider::content_hash() const {
    // Provider logic (every source of the library) and kernel sources: a change invalidates cached models that
    // contain the operation.
    return std::string(kernels::sources_hash) + ":" + kernels::draft_block_mask_pool_cl_hash + ";" +
           kernels::draft_block_mask_score_softmax_cl_hash + ";" + kernels::draft_block_mask_topk_mask_cl_hash;
}

bool DraftBlockMaskProvider::validate(const NodeView& view) const {
    // Fixed arity: [q, k_ring, k_cur, local_mask, topk, valid_slots].
    // LEGACY WORKAROUND: a node upgraded from a 7-port legacy IR also has the ignored `seqlen` input (kLegacyInputs); no
    // stage binds it.
    if ((view.inputs.size() != Input::kInputs && view.inputs.size() != Input::kLegacyInputs) ||
        view.outputs.size() != 1 || !ocl_device_supported(view.device)) {
        return false;
    }
    const auto c = get_config(view);
    if (!c.valid_layout || c.num_slots <= 0) {
        return false;
    }
    const auto& q = view.inputs[kQ];
    const auto& k = view.inputs[kKRing];
    const auto& mask = view.inputs[kLocalMask];
    if (c.num_heads <= 0 || q.rank() != 3 || !is_static_dim(q, 1) || !is_static_dim(q, 2) ||
        q.static_dim(2) % c.num_heads != 0 || mask.rank() != 2) {
        return false;
    }
    // The k_ring layout is explicit: the raw int8 cache is rank 4 u8 (u8 is the only legal type of a rank-4
    // k_ring), the uncompressed ring a rank-3 f16 view.
    if (c.compressed ? (k.type != ov::element::u8 || k.rank() != 4)
                     : (k.type != ov::element::f16 || k.rank() != 3)) {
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
    // Extent rules that depend on a dynamic dimension are left to shape inference and the run-time dispatch.
    DraftBlockMaskGeometry g;
    std::string why;
    return resolve_view(view, g, why) && (g.data_type.is_dynamic() || g.data_type.is_real());
}

std::vector<TensorDesc> DraftBlockMaskProvider::infer_outputs(const NodeView& view) const {
    const auto& q = view.inputs.at(kQ);
    DraftBlockMaskGeometry g;
    std::string why;
    if (!resolve_view(view, g, why)) {
        OPENVINO_THROW(view.provider_id, ": the node view does not resolve to a DraftBlockMask geometry: ", why);
    }
    // One batch slice: the mask is batch-independent, the attention ops broadcast a mask of batch 1.
    const int64_t nk = g.nk.is_static() ? g.nk.get_length() : -1;
    TensorDesc out{ov::element::u8,  // boolean mask, one byte per element
                   {1, get_config(view).num_heads, static_or_dynamic(q, 0), nk}};
    return {out};
}

std::vector<uint32_t> DraftBlockMaskProvider::host_read_inputs(const NodeView& /*view*/) const {
    // topk is a kernel scalar. valid_slots is consumed on the device (no host synchronization).
    return {kTopk};
}

std::vector<StageSpec> DraftBlockMaskProvider::make_stages(const NodeView& view) const {
    const auto c = get_config(view);
    const auto g = get_geometry(view, c);
    // An empty ring does not remove a stage here: that would renumber the stages of a compiled model, whose kernel
    // bindings are positional. It is a run-time skip instead (execution_order()).
    return {pool_stage(view, c, g, PoolSource::QUERY),
            pool_stage(view, c, g, PoolSource::KEY_CACHE),
            pool_stage(view, c, g, PoolSource::KEY_CUR),
            score_softmax_stage(view, c, g),
            topk_stage(g)};
}

std::vector<uint32_t> DraftBlockMaskProvider::execution_order(const RuntimeView& view, size_t n_stages) const {
    // An empty ring (Nk_ring known to be 0) has no window for the ring pooling stage to write, and the first window of
    // its output slot belongs to the cur source: without this, that launch (a zero-sized work group) runs first and
    // appends its rows at out_row_offset 0, colliding with pool_k_cur's first row.
    std::vector<uint32_t> order;
    order.reserve(n_stages);
    const auto c = get_config(view);
    const auto& k = view.inputs.at(kKRing);
    const bool empty_ring = c.compressed ? is_static_dim(k, 1) && k.static_dim(1) == 0
                                         : is_static_dim(k, 0) && k.static_dim(0) == 0;
    for (size_t i = 0; i < n_stages; i++) {
        if (!(empty_ring && i == POOL_K)) {
            order.push_back(static_cast<uint32_t>(i));
        }
    }
    return order;
}

std::vector<BufferSpec> DraftBlockMaskProvider::internal_buffers(const RuntimeView& view) const {
    const auto c = get_config(view);
    const auto g = get_geometry(view, c);
    // Never empty: the internal buffers are bound to the kernel arguments of every stage of the product, and a
    // zero-element buffer cannot be bound (CL_INVALID_ARG_VALUE), even when no stage reads it (an empty ring leaves
    // nothing for the K pooling stages to write).
    return {BufferSpec{kBufferFloor(g.Nq * g.num_heads * g.head_dim), ov::element::f16},
            BufferSpec{kBufferFloor(g.Nk * g.num_heads * g.head_dim), ov::element::f16},
            BufferSpec{kBufferFloor(g.num_heads * g.Nq * g.Nk), ov::element::f32},
            BufferSpec{kBufferFloor(g.num_heads * g.Nq * g.Nk), ov::element::f32}};
}

void DraftBlockMaskProvider::dispatch(uint32_t stage_idx, const RuntimeView& view, DispatchSpec& out) const {
    const auto c = get_config(view);
    const auto g = get_geometry(view, c);
    out.scalars.clear();
    // One subgroup (kOclSimd along dim 0) per (window, head) of the pool / score_softmax stages.
    out.lws = {kOclSimd, 1, 1};

    switch (stage_idx) {
    case POOL_Q:
        out.gws = {g.Nq * kOclSimd, g.num_heads, 1};
        return;
    case POOL_K:
        // The ring length is read by the kernel at run time: the ring dimension may be dynamic on the graph, and the
        // stages of a dynamic node are built once and reused for every later shape.
        OPENVINO_ASSERT(g.Nk_cache % static_cast<size_t>(c.num_slots) == 0,
                        view.provider_id,
                        ": ring windows (",
                        g.Nk_cache,
                        ") must be a multiple of num_slots");
        out.gws = {g.Nk_cache * kOclSimd, g.num_heads, 1};
        // Slot 0 stays the out_row_offset / lk_cache_raw slot of the other sources of this kernel; the ring length is
        // the extra slot 1.
        out.scalars.push_back(c.compressed ? Scalar::make_i32(static_cast<int32_t>(g.Nk_cache * g.block_s))  // lk_cache_raw
                                           : Scalar::make_i32(0));
        out.scalars.push_back(Scalar::make_i32(static_cast<int32_t>(g.Nk_cache)));  // slot 1: num_k_windows_cache
        return;
    case POOL_K_CUR:
        out.gws = {g.Nk_cur * kOclSimd, g.num_heads, 1};
        out.scalars.push_back(Scalar::make_i32(static_cast<int32_t>(g.Nk_cache)));  // out_row_offset
        return;
    case SCORE_SOFTMAX:
        out.gws = {g.Nq * kOclSimd, g.num_heads, 1};
        out.scalars = {Scalar::make_i32(static_cast<int32_t>(g.Nq)),
                       Scalar::make_i32(static_cast<int32_t>(g.Nk)),
                       Scalar::make_i32(static_cast<int32_t>(g.hw_q)),
                       Scalar::make_i32(static_cast<int32_t>(g.hw_k)),
                       Scalar::make_f32(1.0f / std::sqrt(static_cast<float>(g.head_dim))),
                       Scalar::make_i32(static_cast<int32_t>(g.Nk_cache))};  // slot 5: num_k_windows_cache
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
