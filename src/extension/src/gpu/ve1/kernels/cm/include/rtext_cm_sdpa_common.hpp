// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// UPSTREAM-FORK-BEGIN
// Forked from src/plugins/intel_gpu/src/graph/impls/cm/include/cm_sdpa_common.hpp
// at 1abe3a481f (2026-10-20, #38655, the last upstream commit that touched the file when it was copied).
// Why a fork: extension kernel sources are self-contained and the extension is built as a separate shared
// object against a released OpenVINO, so the plugin-private header cannot be included (R8).
//
// Local changes (everything outside this block):
//   - includes rtext_cm_attention_common.hpp (the fork of cm_attention_common.hpp), rtext_cm_int8_kv_decode.hpp and
//     rtext_bsa_sdpa_kernels.hpp (the extension-owned kernels, see below);
//   - sdpa_kernel_lsc is rewritten: it gains the sparse_block_size, KVElemT (half or the int8 affine-quantized
//     cache with in-kernel decode) and k_by_channel template parameters, and processes CMFLA_KV_BLK kv sub-tiles
//     per online-softmax update;
//   - sdpa_kernel_lsc_prefetch gains the has_attn_mask and sparse_block_size template parameters and the sparse
//     block mask / additive attn_mask handling; sdpa_kernel (non-LSC path) gets small additions;
//   - sdpa_kernel_lsc calls sdpa_accumulate_kv_source_slm, which lives in rtext_bsa_sdpa_kernels.hpp together with
//     sdpa_accumulate_kv_source_prefetch, sdpa_kernel_lsc_prefetch_2src and sdpa_kernel_lsc_2src_slm (two KV sources:
//     cache and current chunk). Those have no upstream counterpart and are not part of this file.
// The remaining changes rewrite the main kernels, so an upstream change is not mechanically mergeable; the marker
// only tells that upstream moved.
// This file is exempt from clang-format: it keeps the upstream formatting (160 columns) so that the fork stays
// diffable against upstream.
// clang-format off
//
// tools/check_cm_header_drift.py verifies this marker (ctest ov_ext_cm_header_drift). The diff stat is computed
// on the file without this block. After an edit or a re-sync, update the list above and the marker below.
// UPSTREAM-FORK: src/plugins/intel_gpu/src/graph/impls/cm/include/cm_sdpa_common.hpp 1abe3a481f local-diff=+231/-101
// UPSTREAM-FORK-END

#include "rtext_cm_attention_common.hpp"
#include "rtext_cm_int8_kv_decode.hpp"
#include "rtext_bsa_sdpa_kernels.hpp"

// online_softmax_update_tree and transpose_St_to_P_half are defined in cm_attention_common.hpp

#ifdef CM_HAS_LSC_UNTYPED_2D
// sdpa_kernel_lsc: flash-attention body shared by the plain fp16 KV-cache path (KVElemT=half,
// the default) and the int8-packed KV-cache path (KVElemT=uchar, affine uint8 quantization -- see
// cm_int8_kv_decode.hpp and KV_CACHE_COMPRESSION in cm_sdpa_opt_prefill.cm). Mirrors
// opencl/tests/pageatten/cm_pa_xe2.hpp's pa_lsc_u8/load_slm_KV_active: int8 affine dequant
// ((raw-zp)*scale, no gather/LUT) staged into SLM once per work-group instead of once per
// work-item -- load_slm_KV decodes each (kv_pos, head_size column range) byte range to half
// EXACTLY ONCE per work-group when KVElemT=uchar -- half the work-group's lanes decode+stage K,
// the other half decode+stage V -- and every lane then reads the already-decoded half data back
// out of SLM via the unmodified (type-agnostic) ugemm_KQ/ugemm_PV0/ugemm_PV1 helpers below: by the
// time those run, SLM already holds plain half regardless of K/V's original on-the-wire dtype, so
// no change is needed there. When KVElemT=half, load_slm_KV instead loads K/V directly as half
// (no decode), i.e. byte-for-byte the original sdpa_kernel_lsc behavior.
//
// K is quantized BY_CHANNEL (k_by_channel=true, one scale/zp pair per 16-token sub-block per
// head_size channel) or BY_TOKEN (k_by_channel=false, one pair per token), selected by the
// caller's KV_CACHE_COMPRESSION; V is always BY_TOKEN regardless of mode -- matches pageatten's own
// K/V asymmetry exactly (see kv_cache_quant_utils.py's quant_per_channel_parts/
// quant_per_token_parts, which int8_kv_ref.py thinly wraps as this kernel's host-side oracle). For
// the dual-source (cache+cur) multisource path, BOTH modes read scale/zp as an interleaved
// (scale, zp) half-pair packed into the SAME single key_cache/value_cache buffer, immediately after
// the quantized data region (see block_sparse_attention_prefill_multisource.cm's doc comment) --
// k_scale_base/v_scale_base always point at this (batch, kv_head)'s own region-B sub-range;
// k_zp_base/v_zp_base are therefore redundant (always *_scale_base+2) for the multisource path.
// Only the single-source sdpa_kernel_lsc (dead code, see block_sparse_attention_prefill.cm) still
// uses the older, genuinely-separate-flat-buffer layout for BY_CHANNEL's k_scale_base/k_zp_base.
//
// Causal-only, no dense attn_mask (this is still a focused perf experiment on the decode-once
// hypothesis for the quantized-KV case, not a feature-parity requirement with
// sdpa_kernel_lsc_prefetch's fuller causal+attn_mask+sparse_block_mask surface).
//
// sparse_block_size (default 1, dense): when >1, KV chunks the mask says to skip have their ENTIRE
// load_slm_KV+barrier-pipeline stage skipped outright (no decode, no DPAS), mirroring
// sdpa_kernel_lsc_prefetch's / cm_pa_xe2.hpp's pa_lsc_u8's OPTIMIZED_SPARSE_PIPELINE block-granular
// skip. The barrier-synchronized LOAD/skip decision is always made at 256-token (wg_seq_len)
// granularity -- the coarsest unit every lane in a work-group can safely agree on in one shot --
// regardless of sparse_block_size:
//
//   * sparse_block_size == 256 (== wg_seq_len): q_block = q_start/256 is IDENTICAL for every lane
//     in a work-group by construction (every lane's q_start falls inside the same 256-wide range),
//     so sparse_mask_base already points every lane at the SAME mask row -- the skip decision is
//     read-identical across the whole work-group with no merging needed, and skip-LOAD and
//     skip-COMPUTE collapse into the one decision. sparse_mask_wg_lo_base/sparse_mask_wg_hi_base
//     are unused in this case.
//
//   * sparse_block_size == 128 (half a work-group's span): two DIFFERENT lanes in the SAME
//     work-group can map to two DIFFERENT q_blocks (q_block = q_start/128 differs between
//     wg_local_id < 8 and >= 8), so sparse_mask_base -- this lane's OWN row -- is NOT
//     work-group-uniform, and using it directly for the barrier-pipelined skip-LOAD decision would
//     let lanes disagree on whether to run a given chunk's barriers at all: the exact
//     lockstep-violation deadlock class that hung this kernel's causal-only predecessor at
//     multi-work-group shapes (see kv_stop_wg's own doc comment in cm_sdpa_opt_prefill.cm). Instead
//     this case uses a DIFFERENT, already work-group-uniform pair of rows for the skip-LOAD
//     decision -- sparse_mask_wg_lo_base/sparse_mask_wg_hi_base, the two q_blocks (q_block=2*wg_id
//     and 2*wg_id+1) this work-group's 256-token span actually covers, computed by the caller from
//     wg_id (not q_start, hence identical for every lane) -- and skips a 256-token chunk's LOAD
//     only when NEITHER of those two rows wants ANY of its two 128-token halves (an OR over 2 rows
//     x 2 sub-blocks = 4 bits). A chunk that's active for only ONE of the two q_blocks therefore
//     still gets loaded for the WHOLE work-group (wasted bandwidth for the half that didn't need
//     it, but still correct and still a net win whenever anything is skippable), and each lane then
//     separately applies skip-COMPUTE at its own finer 128-token granularity using its OWN
//     sparse_mask_base (purely numeric -- masking this lane's own St contribution to -3.4e38 -- so
//     no barrier/control-flow divergence risk, unlike the load decision). This two-level mask
//     split mirrors cm_pa_xe2.hpp's pa_lsc_u8 sparse_mask_base (skip-COMPUTE) /
//     wg_sparse_mask_base (skip-LOAD) distinction in its legacy (non-OPTIMIZED_SPARSE_PIPELINE)
//     path, specialized here to the fixed 2x relationship between sparse_block_size=128 and
//     wg_seq_len=256 this kernel's dispatch convention (wg_local_size=16, q_step=16) always has.
template <bool use_causal_mask,
          int num_heads,
          int num_kv_heads,
          int head_size,
          int is_qkv_fused = 0,
          int sparse_block_size = 1,
          typename KVElemT = half,
          bool k_by_channel = false>
void sdpa_kernel_lsc(uint slm_K,
                     uint slm_V,
                     int wg_local_id,
                     int local_size,
                     int q_start,
                     int kv_stop,
                     int q_len,
                     int kv_len,
                     uint q_pitch_bytes,
                     uint k_pitch_bytes,
                     uint v_pitch_bytes,
                     svmptr_t q_base [[type("svmptr_t")]],
                     svmptr_t k_base [[type("svmptr_t")]],
                     svmptr_t v_base [[type("svmptr_t")]],
                     svmptr_t o_base [[type("svmptr_t")]],
                     // Output row pitch in bytes, defaulting to the original hardcoded
                     // num_heads*head_size*sizeof(half) (heads-inner-per-token layout) so existing
                     // KVElemT=half callers see identical behavior. Pass a runtime value instead
                     // for cm_sdpa_opt_prefill.cm's OUTPUT_TRANSPOSE_ORDER callers, regardless of
                     // whether that's the identity (heads-outer) or swapped (heads-inner) layout --
                     // mirrors sdpa_kernel_lsc_prefetch's own o_pitch_bytes param.
                     uint o_pitch_bytes = num_heads * head_size * sizeof(half),
                     // Int8 dequant scale/zero-point SVM pointers, only read when KVElemT=uchar --
                     // see cm_int8_kv_decode.hpp. k_scale_base/k_zp_base are laid out
                     // [kv_len/16, head_size] when k_by_channel, else [kv_len]; v_scale_base/
                     // v_zp_base are always [kv_len] (V is always BY_TOKEN).
                     svmptr_t k_scale_base [[type("svmptr_t")]] = 0,
                     svmptr_t k_zp_base [[type("svmptr_t")]] = 0,
                     svmptr_t v_scale_base [[type("svmptr_t")]] = 0,
                     svmptr_t v_zp_base [[type("svmptr_t")]] = 0,
                     // XAttention/block-sparsity mask row for THIS WORK-ITEM's own q_block
                     // (only read when sparse_block_size>1). Already offset by the caller to
                     // this (batch,q_head,q_block) row, same convention as
                     // sdpa_kernel_lsc_prefetch's sparse_mask_base. Used for skip-COMPUTE at
                     // sparse_block_size==128 (see sparse_block_size's doc comment above); at
                     // sparse_block_size==256 it's already work-group-uniform and doubles as
                     // the skip-LOAD row too (sparse_mask_wg_lo/hi_base below are unused then).
                     svmptr_t sparse_mask_base [[type("svmptr_t")]] = 0,
                     // The two q_block rows (q_block=2*wg_id and 2*wg_id+1) this WORK-GROUP's
                     // 256-token span covers -- only meaningful (and only ever non-null) when
                     // sparse_block_size==128; computed by the caller from wg_id so every lane
                     // sees the same two pointers. Used ONLY for the work-group-uniform
                     // skip-LOAD decision -- see sparse_block_size's doc comment above. hi may
                     // be 0 if this work-group's span only has one valid q_block left (q_len
                     // not a multiple of 256).
                     svmptr_t sparse_mask_wg_lo_base [[type("svmptr_t")]] = 0,
                     svmptr_t sparse_mask_wg_hi_base [[type("svmptr_t")]] = 0) {
    static_assert(std::is_same<KVElemT, half>::value || std::is_same<KVElemT, uchar>::value,
                  "KVElemT must be half (plain fp16 KV-cache) or uchar (int8-packed KV-cache, "
                  "affine-decoded once per work-group in load_slm_KV)");
    constexpr bool int8_kv = std::is_same<KVElemT, uchar>::value;

    uint o_pitch = o_pitch_bytes;
    // round up head_size to multiple of 16
    // block_2d_desc will automatically handle the tailing block
    constexpr int padded_head_size = (head_size + 16 - 1) / 16 * 16;
    vector<float, q_step> cur_max;
    vector<float, q_step> cur_sum;

    cur_max = -3e38f;
    cur_sum = 0;
    constexpr int num_P_tiles = REG_N / REG_M;
    matrix<half, padded_head_size / REG_K, REG_K * REG_N> rQ;
    matrix<float, padded_head_size / REG_N * num_P_tiles, REG_M * REG_N> rO;
    rO = 0.0f;  // Zero the accumulator: the first softmax block scales rO by max_comp==0, and 0*NaN==NaN if the GRF holds stale NaN/Inf bits.

    auto q_tokens_left = q_len;
    static_assert(q_step == REG_N);
    static_assert(kv_step == REG_K);

    if (q_tokens_left < 0)
        q_tokens_left = 0;
    if (q_tokens_left > q_step)
        q_tokens_left = q_step;

    if (q_tokens_left > 0) {
        lsc::block_2d_desc<uint, 1, REG_N, REG_K / 2> b2dQ(reinterpret_cast<uint*>(q_base),
                                                           q_tokens_left - 1,
                                                           head_size * sizeof(half) - 1,
                                                           q_pitch_bytes - 1,
                                                           0,
                                                           0);
#    pragma unroll
        for (int k = 0, ri = 0; k < padded_head_size / 2; k += REG_K / 2, ri++) {
            cm_load<lsc::Transpose>(rQ[ri].format<uint>(), b2dQ.set_block_x(k));
            rQ[ri].format<half>() = cm_mul<half>(rQ[ri].format<half>(), (half)q_prescale);
        }
    }

    int causal_left = q_start;
    bool first_write = true;

    sdpa_accumulate_kv_source_slm<use_causal_mask, head_size, sparse_block_size, KVElemT, k_by_channel>(slm_K,
                                                                                                        slm_V,
                                                                                                        wg_local_id,
                                                                                                        local_size,
                                                                                                        kv_stop,
                                                                                                        k_pitch_bytes,
                                                                                                        v_pitch_bytes,
                                                                                                        k_base,
                                                                                                        v_base,
                                                                                                        k_scale_base,
                                                                                                        k_zp_base,
                                                                                                        v_scale_base,
                                                                                                        v_zp_base,
                                                                                                        sparse_mask_base,
                                                                                                        sparse_mask_wg_lo_base,
                                                                                                        sparse_mask_wg_hi_base,
                                                                                                        rQ,
                                                                                                        cur_max,
                                                                                                        cur_sum,
                                                                                                        rO,
                                                                                                        causal_left,
                                                                                                        first_write);
    if (q_tokens_left == 0)
        return;

    //# save cur_O/cur_sum.transpose(0, 1)
    matrix<half, num_P_tiles * REG_M, REG_N> cur_O_f16;
    // Guard the all-masked-row case (every KV block skipped by a sparse block mask, or an
    // otherwise-empty attended range): cur_sum stays exactly 0, and an unguarded cm_inv(0) -> +Inf
    // combines with the (also-zero) rO accumulator into 0*Inf == NaN. Match the CPU reference
    // (ov::reference::block_sparse_attention's `sum > 0.0f ? 1.0f/sum : 0.0f`) by forcing the
    // reciprocal to 0 wherever the sum was 0, so an empty row's output is 0 instead of NaN.
    vector<unsigned short, q_step> cur_sum_is_zero = (cur_sum == 0.0f);
    cur_sum = cm_inv(cur_sum);
    cur_sum.merge(0.0f, cur_sum_is_zero);

    lsc::block_2d_desc<half, 1, REG_M, REG_N> b2dO(o_base, q_tokens_left - 1, head_size * sizeof(half) - 1, o_pitch - 1, 0, 0);

#    pragma unroll
    for (int k = 0, ri = 0; k < padded_head_size; k += REG_N, ri += num_P_tiles) {
#    pragma unroll
        for (int p = 0; p < num_P_tiles; p++) {
            auto cO = rO[ri + p].format<float, REG_M, REG_N>();
#    pragma unroll
            for (int r = 0; r < cO.n_rows(); r++) {
                cur_O_f16[r + p * REG_M] = cm_mul<float>(cO.row(r), cur_sum[r + p * REG_M]);
            }
        }
        b2dO.set_block_x(k);
        cm_store(b2dO.set_block_y(0), cur_O_f16.format<half, num_P_tiles, REG_M * REG_N>().row(0));
        cm_store(b2dO.set_block_y(REG_M), cur_O_f16.format<half, num_P_tiles, REG_M * REG_N>().row(1));
    }
}

template <bool use_causal_mask,
          int num_heads,
          int num_kv_heads,
          int head_size,
          int is_qkv_fused,
          int wg_local_size,
          bool has_attn_mask = false,
          int sparse_block_size = 1>
void sdpa_kernel_lsc_prefetch(int wg_local_id,
                              int q_start,
                              int kv_stop,
                              int q_len,
                              int kv_len,
                              uint q_pitch_bytes,
                              uint k_pitch_bytes,
                              uint v_pitch_bytes,
                              svmptr_t q_base [[type("svmptr_t")]],
                              svmptr_t k_base [[type("svmptr_t")]],
                              svmptr_t v_base [[type("svmptr_t")]],
                              svmptr_t o_base [[type("svmptr_t")]],
                              // Defaults to today's heads-inner-per-token layout (unchanged behavior for
                              // existing callers, e.g. cm_sdpa_vlen.cm). Pass head_size*sizeof(half) instead
                              // for a heads-outer ([B,H,S,D]) output layout, mirroring how
                              // k_pitch_bytes/v_pitch_bytes already let callers pick a layout.
                              uint o_pitch_bytes = num_heads * head_size * sizeof(half),
                              // Runtime Q pre-scale, defaulting to the compile-time q_prescale (==
                              // scale_factor*log2e or scale_factor, per CMFLA_Q_SCALED_BY_LOG2) so existing
                              // callers see identical behavior. Pass a value derived from a runtime `scale`
                              // input instead to override CMFLA_SCALE_FACTOR.
                              float q_prescale_rt = q_prescale,
                              // Optional additive attn_mask [Sq,Sk] (only read when has_attn_mask=true);
                              // mask values are added to the raw St score pre-scaled by q_prescale_rt,
                              // matching how Q itself is pre-scaled (sdpa_opt.cl's load_attn_mask semantics).
                              svmptr_t mask_base [[type("svmptr_t")]] = 0,
                              uint mask_pitch_bytes = 0,
                              // XAttention/block-sparsity mask (only read when sparse_block_size>1): one
                              // bool per sparse_block_size-sized KV chunk for this (batch,head,q_block) row,
                              // 1=keep/0=skip. Already offset by the caller to point at this work-item's row
                              // -- see cm_sdpa_opt_prefill.cm / block_sparse_attention_prefill.cm.
                              svmptr_t sparse_mask_base [[type("svmptr_t")]] = 0) {
    uint o_pitch = o_pitch_bytes;
    // round up head_size to multiple of 16
    // block_2d_desc will automatically handle the tailing block
    constexpr int padded_head_size = (head_size + 16 - 1) / 16 * 16;

    vector<float, q_step> cur_max;
    vector<float, q_step> cur_sum;

    cur_max = -3e38f;
    cur_sum = 0;
    constexpr int num_P_tiles = REG_N / REG_M;
    matrix<half, padded_head_size / REG_K, REG_K * REG_N> rQ;
    matrix<float, padded_head_size / REG_N * num_P_tiles, REG_M * REG_N> rO;
    rO = 0.0f;

    auto q_tokens_left = q_len;  // - q_start;
    static_assert(q_step == REG_N);
    static_assert(kv_step == REG_K);

    if (q_tokens_left < 0)
        q_tokens_left = 0;
    if (q_tokens_left > q_step)
        q_tokens_left = q_step;

    if (q_tokens_left > 0) {
        lsc::block_2d_desc<uint, 1, REG_N, REG_K / 2> b2dQ(reinterpret_cast<uint*>(q_base),
                                                           q_tokens_left - 1,
                                                           head_size * sizeof(half) - 1,
                                                           q_pitch_bytes - 1,
                                                           0,
                                                           0);
#    pragma unroll
        for (int k = 0, ri = 0; k < padded_head_size / 2; k += REG_K / 2, ri++) {
            cm_load<lsc::Transpose>(rQ[ri].format<uint>(), b2dQ.set_block_x(k));
            rQ[ri].format<half>() = cm_mul<half>(rQ[ri].format<half>(), (half)q_prescale_rt);
        }
    }

    lsc::block_2d_desc<half, 1, kv_step, REG_K> b2dK(k_base, kv_stop - 1, head_size * sizeof(half) - 1, k_pitch_bytes - 1, 0, 0);
    lsc::block_2d_desc<half, 1, REG_K, REG_N> b2dV(v_base, kv_stop - 1, head_size * sizeof(half) - 1, v_pitch_bytes - 1, 0, 0);
    // Mask surface is [Sq,Sk] (q rows outer, kv cols inner) -- same row range (q_tokens_left,
    // starting at this tile's q_start via the caller's pointer offset) as b2dQ above, so a plain
    // (non-transpose) load followed by an on-chip Transpose2DMatrix gives the [kv,q] layout St
    // needs, without requiring an LSC hardware-transpose descriptor for the mask.
    lsc::block_2d_desc<half, 1, q_step, kv_step> b2dMask(mask_base, q_tokens_left - 1, kv_len * sizeof(half) - 1, mask_pitch_bytes - 1, 0, 0);

    static_assert(wg_local_size == 16);
    lsc::block_2d_desc<half, 1, kv_step / wg_local_size, REG_K> prefetch_K(k_base, kv_stop - 1, head_size * sizeof(half) - 1, k_pitch_bytes - 1, 0, 0);
    lsc::block_2d_desc<half, 1, REG_K / wg_local_size, REG_N> prefetch_V(v_base, kv_stop - 1, head_size * sizeof(half) - 1, v_pitch_bytes - 1, 0, 0);

    int causal_left = q_start;

    // KV-blocking factor: number of kv tiles (each kv_step rows) processed per online-
    // softmax update. The per-iteration rO rescale (REG_M*num_rO_tiles muls) and the
    // softmax bookkeeping amortize over KV_BLK tiles, cutting the ALU-bound consume cost.
    // The K@Q^T and the St->P transpose are still per sub-tile (they don't amortize).
    constexpr int KV_BLK = CMFLA_KV_BLK;
    constexpr int num_K = kv_step / REG_M;
    constexpr int BLK_ROWS = KV_BLK * kv_step;

    // Warm up first K and V tiles before the loop so kv_pos=0 finds them in cache.
    prefetch_K.set_block_y(wg_local_id);
    prefetch_V.set_block_y(wg_local_id);
    cm_prefetch<CacheHint::Cached, CacheHint::Cached>(prefetch_K.set_block_x(0));
    cm_prefetch<CacheHint::Cached, CacheHint::Cached>(prefetch_V.set_block_x(0));
#    pragma unroll
    for (int ri = 1; ri < padded_head_size / REG_K; ri++) {
        cm_prefetch<CacheHint::Cached, CacheHint::Cached>(prefetch_K.set_block_x(ri * REG_K));
        cm_prefetch<CacheHint::Cached, CacheHint::Cached>(prefetch_V.set_block_x(ri * REG_N));
    }

    for (int kv_base = 0; kv_base < kv_stop; kv_base += BLK_ROWS) {
        // ---- block-sparsity: skip this whole KV_BLK chunk (no load, no DPAS) when its
        // sparse_block_size-sized bucket is masked out. causal_left still has to be decremented by
        // the chunk's nominal length so later (non-skipped) chunks see the right causal offset --
        // mirrors cm_pa_xe2.hpp's skip_compute bookkeeping exactly.
        if constexpr (sparse_block_size > 1) {
            constexpr int sb_shift = (sparse_block_size == 128) ? 7 : (sparse_block_size == 256) ? 8 : -1;
            static_assert(sb_shift > 0, "sparse_block_size must be 128 or 256");
            static_assert(sparse_block_size % BLK_ROWS == 0,
                          "sparse_block_size must be a multiple of KV_BLK*kv_step so a chunk never straddles a sparse block");
            if (sparse_mask_base && !((const bool*)sparse_mask_base)[(uint)kv_base >> sb_shift]) {
                if constexpr (use_causal_mask)
                    causal_left -= BLK_ROWS;
                continue;
            }
        }
        //# St = K @ Q^T for KV_BLK stacked sub-tiles -> [KV_BLK*kv_step, q_step]
        matrix<float, BLK_ROWS, q_step> St;
        auto St2 = St.format<float, KV_BLK * num_K, REG_M * REG_N>();
#    pragma unroll
        for (int b = 0; b < KV_BLK; b++) {
            int kv_pos = kv_base + b * kv_step;
            matrix<half, num_K, REG_M * REG_K> Kmat;
            // Prefetch K of the matching tile one block ahead and V of this tile, so V
            // is warm by the PV phase and the next block's K is warm by its K phase.
            prefetch_K.set_block_y(wg_local_id + kv_pos + BLK_ROWS);
            prefetch_V.set_block_y(wg_local_id + kv_pos);
            cm_prefetch<CacheHint::Cached, CacheHint::Cached>(prefetch_K.set_block_x(0));
            cm_prefetch<CacheHint::Cached, CacheHint::Cached>(prefetch_V.set_block_x(0));

            b2dK.set_block_y(kv_pos);
            cm_load<lsc::Normal>(Kmat.format<half>(), b2dK.set_block_x(0));
#    pragma unroll
            for (int k = 0; k < num_K; k++)
                St2.row(b * num_K + k) =
                    cm_dpas<CM_PRECISION_HF, CM_PRECISION_HF, SystolicDepth, RepeatCount, float>(0, rQ[0].format<int32_t>(), Kmat[k].format<int32_t>());

#    pragma unroll
            for (int ri = 1; ri < padded_head_size / REG_K; ri++) {
                cm_prefetch<CacheHint::Cached, CacheHint::Cached>(prefetch_K.set_block_x(ri * REG_K));
                cm_prefetch<CacheHint::Cached, CacheHint::Cached>(prefetch_V.set_block_x(ri * REG_N));
                cm_load<lsc::Normal>(Kmat.format<half>(), b2dK.set_block_x(ri * REG_K));
#    pragma unroll
                for (int k = 0; k < num_K; k++) {
                    St2.row(b * num_K + k) = cm_dpas<CM_PRECISION_HF, CM_PRECISION_HF, SystolicDepth, RepeatCount, float>(St2.row(b * num_K + k),
                                                                                                                          rQ[ri].format<int32_t>(),
                                                                                                                          Kmat[k].format<int32_t>());
                }
            }
        }

        // ---- optional additive attn_mask, added in the same [kv,q] domain St lives in ----
        if constexpr (has_attn_mask) {
#    pragma unroll
            for (int b = 0; b < KV_BLK; b++) {
                int kv_pos = kv_base + b * kv_step;
                matrix<half, q_step, kv_step> Mraw;
                cm_load<lsc::Normal>(Mraw.format<half>(), b2dMask.set_block_x(kv_pos));
                matrix<half, kv_step, q_step> Mt;
                Transpose2DMatrix(Mraw.select<q_step, 1, kv_step, 1>(0, 0), Mt);
                auto Stb = St.select<kv_step, 1, q_step, 1>(b * kv_step, 0);
#    pragma unroll
                for (int r = 0; r < kv_step; r++) {
                    vector<float, q_step> mrow = Mt.row(r);
                    Stb.row(r) = cm_add<float>(Stb.row(r), cm_mul<float>(mrow, q_prescale_rt));
                }
            }
        }

        // ---- mask per sub-tile (causal or kv-tail) ----
        if constexpr (use_causal_mask) {
#    pragma unroll
            for (int b = 0; b < KV_BLK; b++) {
                auto Stb = St.select<kv_step, 1, q_step, 1>(b * kv_step, 0);
                int cl = causal_left - b * kv_step;
                if (cl == 0) {
                    apply_causal_mask<1>(Stb);
                } else if (cl < 0) {
                    Stb = -3.4e38f;
                }
            }
            causal_left -= BLK_ROWS;
        } else {
            int kv_tokens = kv_stop - kv_base;
            // LSC ensures no overflow-access, but mask off k-tail attn-score is still required
            for (int p = kv_tokens; p < BLK_ROWS; p++)
                St[p] = -3.4e38f;
        }

        // ---- one online-softmax update over the whole block ----
        auto max_comp = cm_online_softmax_update(St, cur_max, cur_sum);

        // ---- rescale rO (skip first iter only when KV blocking amortizes the branch) ----
        // The kv_base=0 rescale is mathematically redundant for every head size: max_comp=0
        // and rO is still zero.  The skip, however, adds a runtime kv_base branch to every
        // outer KV block.  Enable it only for KV_BLK>=2, where fewer outer iterations make
        // the branch cost small enough to be profitable; KV_BLK=1 paths such as Omni HD=72
        // keep the straight-line rescale because forcing the branch measured as a regression.
        if constexpr (KV_BLK >= 2) {
            if (kv_base > 0) {
#    pragma unroll
                for (int t = 0; t < padded_head_size / REG_N * num_P_tiles; t++) {
                    auto cO = rO[t].format<float, REG_M, REG_N>();
#    pragma unroll
                    for (int r = 0; r < REG_M; r++)
                        cO.row(r) = cm_mul<float>(cO.row(r), max_comp[r + (t % num_P_tiles) * REG_M]);
                }
            }
        } else {
#    pragma unroll
            for (int t = 0; t < padded_head_size / REG_N * num_P_tiles; t++) {
                auto cO = rO[t].format<float, REG_M, REG_N>();
#    pragma unroll
                for (int r = 0; r < REG_M; r++)
                    cO.row(r) = cm_mul<float>(cO.row(r), max_comp[r + (t % num_P_tiles) * REG_M]);
            }
        }

        // ---- transpose each sub-tile and accumulate P@V into rO ----
        constexpr int num_Vchunks = padded_head_size / REG_N;
#    pragma unroll
        for (int b = 0; b < KV_BLK; b++) {
            matrix<half, REG_N, REG_K> P;
            transpose_St_to_P_half(St.select<kv_step, 1, q_step, 1>(b * kv_step, 0), P);
            auto P2 = P.format<half, num_P_tiles, REG_M * REG_K>();
            b2dV.set_block_y(kv_base + b * kv_step);
#    pragma unroll
            for (int ci = 0, ri = 0; ci < num_Vchunks; ci++, ri += num_P_tiles) {
                matrix<half, REG_K / 2, REG_N * 2> Vmat;
                cm_load<lsc::VNNI>(Vmat.format<half>(), b2dV.set_block_x(ci * REG_N));
#    pragma unroll
                for (int p = 0; p < num_P_tiles; p++) {
                    rO[ri + p] = cm_dpas<CM_PRECISION_HF, CM_PRECISION_HF, SystolicDepth, RepeatCount>(rO[ri + p].format<float>(),
                                                                                                       Vmat.format<int32_t>(),
                                                                                                       P2.row(p).format<int32_t>());
                }
            }
        }
    }
    if (q_tokens_left == 0)
        return;

    //# save cur_O/cur_sum.transpose(0, 1)
    matrix<half, num_P_tiles * REG_M, REG_N> cur_O_f16;
    // Guard the all-masked-row case (every KV block skipped by a sparse block mask, or an
    // otherwise-empty attended range): cur_sum stays exactly 0, and an unguarded cm_inv(0) -> +Inf
    // combines with the (also-zero) rO accumulator into 0*Inf == NaN. Match the CPU reference
    // (ov::reference::block_sparse_attention's `sum > 0.0f ? 1.0f/sum : 0.0f`) by forcing the
    // reciprocal to 0 wherever the sum was 0, so an empty row's output is 0 instead of NaN.
    vector<unsigned short, q_step> cur_sum_is_zero = (cur_sum == 0.0f);
    cur_sum = cm_inv(cur_sum);
    cur_sum.merge(0.0f, cur_sum_is_zero);

    lsc::block_2d_desc<half, 1, REG_M, REG_N> b2dO(o_base, q_tokens_left - 1, head_size * sizeof(half) - 1, o_pitch - 1, 0, 0);

#    pragma unroll
    for (int k = 0, ri = 0; k < padded_head_size; k += REG_N, ri += num_P_tiles) {
#    pragma unroll
        for (int p = 0; p < num_P_tiles; p++) {
            auto cO = rO[ri + p].format<float, REG_M, REG_N>();
#    pragma unroll
            for (int r = 0; r < cO.n_rows(); r++) {
                cur_O_f16[r + p * REG_M] = cm_mul<float>(cO.row(r), cur_sum[r + p * REG_M]);
            }
        }
        b2dO.set_block_x(k);
        cm_store(b2dO.set_block_y(0), cur_O_f16.format<half, num_P_tiles, REG_M * REG_N>().row(0));
        cm_store(b2dO.set_block_y(REG_M), cur_O_f16.format<half, num_P_tiles, REG_M * REG_N>().row(1));
    }
}

#else  // CM_HAS_LSC_UNTYPED_2D

template <bool use_causal_mask, int num_heads, int num_kv_heads, int head_size, int is_qkv_fused = 0>
void sdpa_kernel(uint slm_K,
                 uint slm_V,
                 int wg_local_id,
                 int local_size,
                 int q_start,
                 int kv_stop,
                 int q_len,
                 int kv_len,
                 SurfaceIndex query [[type("buffer_t")]],
                 SurfaceIndex key [[type("buffer_t")]],
                 SurfaceIndex value [[type("buffer_t")]],
                 SurfaceIndex output [[type("buffer_t")]],
                 uint q_pitch_bytes,
                 uint k_pitch_bytes,
                 uint v_pitch_bytes,
                 uint q_off,
                 uint k_off,
                 uint v_off,
                 uint o_off) {
    constexpr int padded_head_size = (head_size + 16 - 1) / 16 * 16;
    constexpr uint o_pitch = (num_heads * head_size * sizeof(half));

    vector<float, q_step> cur_max;
    vector<float, q_step> cur_sum;

    cur_max = -3e38f;
    cur_sum = 0;

    matrix<half, padded_head_size / REG_K, REG_K * REG_N> rQ;
    auto q_tokens_left = q_len;
    static_assert(q_step == REG_N);
    static_assert(kv_step == REG_K);
    static_assert((head_size % 8) == 0);

    if (q_tokens_left < 0)
        q_tokens_left = 0;
    if (q_tokens_left > q_step)
        q_tokens_left = q_step;

    if (q_tokens_left > 0) {
        // load as many as possible given one address
        if constexpr (head_size == 128 || head_size == 64) {
            matrix<uint, q_step, head_size / 2> QmatI32;
            cm_load_2d(QmatI32, query, q_off, q_pitch_bytes);
#    pragma unroll
            for (int k = 0, ri = 0; k < head_size / 2; k += REG_K / 2, ri++) {
                Transpose2DMatrix(QmatI32.select<q_step, 1, REG_K / 2, 1>(0, k), rQ[ri].format<uint, REG_K / 2, q_step>());
                rQ[ri].format<half>() = cm_mul<half>(rQ[ri].format<half>(), (half)q_prescale);
            }
        } else {
            constexpr int num_full_blocks = head_size / REG_K;
            int i = 0;
#    pragma unroll
            for (; i < num_full_blocks; i++) {
                matrix<uint, q_step, REG_K / 2> QmatI32;
                int k = i * REG_K;
                cm_load_2d(QmatI32, query, q_off + k * sizeof(uint) / 2, q_pitch_bytes);
                Transpose2DMatrix(QmatI32, rQ[i].format<uint, REG_K / 2, q_step>());
                rQ[i].format<half>() = cm_mul<half>(rQ[i].format<half>(), (half)q_prescale);
            }

            // if with tail, load with head_size_tail
            // following code will be optimized out when head_size_tail = 0
            if constexpr (head_size % REG_K > 0) {
                int k = num_full_blocks * REG_K;
                matrix<uint, q_step, REG_K / 2> QmatI32;
                cm_load_2d_with_tail<q_step, REG_K / 2, (head_size % REG_K) / 2>(QmatI32, query, q_off + k * sizeof(half), q_pitch_bytes);
                Transpose2DMatrix(QmatI32, rQ[num_full_blocks].format<uint, REG_K / 2, q_step>());
                rQ[num_full_blocks].format<half>() = cm_mul<half>(rQ[num_full_blocks].format<half>(), (half)q_prescale);
            }
        }
    }

    constexpr int num_P_tiles = REG_N / REG_M;
    matrix<float, padded_head_size / REG_N * num_P_tiles, REG_M * REG_N> rO;
    rO = 0.0f;  // Zero the accumulator: the first softmax block scales rO by max_comp==0, and 0*NaN==NaN if the GRF holds stale NaN/Inf bits.
    int causal_left = q_start;

    constexpr uint slm_buff_size = kv_step * padded_head_size * sizeof(half);
    int slm_buff_id_write = 0;
    int slm_buff_id_read = 0;

    auto load_slm_KV = [&](int kv_pos) {
        int kv_tokens = kv_stop - kv_pos;
        if (kv_tokens <= 0)
            return;
        // Calculate valid rows for this block (used to zero out garbage data)
        int kv_valid_rows = (kv_tokens >= kv_step) ? kv_step : kv_tokens;
        uint slm_offset = (slm_buff_id_write & 3) * slm_buff_size;
        slm_buff_id_write++;

        // non-tail branch is faster
        if (wg_local_id < local_size / 2) {
            matrix<half, 2 * REG_M, REG_K> temp;
            // head_size is split into blocks of <half, REG_K>
            constexpr int num_full_blocks = head_size / REG_K;
            int i = wg_local_id;
            for (; i < num_full_blocks; i += local_size / 2) {
                int k = i * REG_K;
                cm_load_2d(temp, key, k_off + k * sizeof(half), k_pitch_bytes);
                // Zero out unused K rows to prevent NaN from garbage data in KV cache
                // (Similar approach as PA kernel: cm_pa_common.hpp)
                for (int r = kv_valid_rows; r < kv_step; r++)
                    temp.row(r) = 0;
                cm_slm_block_write(slm_K, slm_offset + k * 2 * REG_M * sizeof(half), temp.format<half>());
            }
            // if with tail, load with head_size % REG_K
            // following code will be optimized out when head_size_tail = 0
            if constexpr (head_size % REG_K > 0) {
                int k = num_full_blocks * REG_K;
                cm_load_2d_with_tail<2 * REG_M, REG_K, head_size % REG_K>(temp, key, k_off + k * sizeof(half), k_pitch_bytes);
                // Zero out unused K rows
                for (int r = kv_valid_rows; r < kv_step; r++)
                    temp.row(r) = 0;
                cm_slm_block_write(slm_K, slm_offset + k * 2 * REG_M * sizeof(half), temp.format<half>());
            }
        } else {
            // read 16x16 XMX-B matrix (1x REG_N in Xe2, 2x REG_N in Xe1)
            constexpr int VK_STEP = 16;
            static_assert((VK_STEP % REG_N) == 0);
            matrix<half, REG_K, VK_STEP> temp2;
            matrix<half, REG_K / 2, REG_N * 2> temp_vnni;

            // head_size is split into blocks of <half, VK_STEP>
            constexpr int num_full_blocks = head_size / VK_STEP;
            int i = wg_local_id - local_size / 2;
            for (; i < num_full_blocks; i += local_size / 2) {
                int k = i * VK_STEP;
                cm_load_2d(temp2, value, v_off + k * sizeof(half), v_pitch_bytes);
                // Zero out unused V rows to prevent NaN from garbage data in KV cache
                // (Similar approach as PA kernel: cm_pa_common.hpp)
                for (int r = kv_valid_rows; r < kv_step; r++)
                    temp2.row(r) = 0;
#    pragma unroll
                for (int p = 0; p < VK_STEP / REG_N; p++) {
                    temp_vnni.select<REG_K / 2, 1, REG_N, 2>(0, 0) = temp2.select<REG_K / 2, 2, REG_N, 1>(0, p * REG_N);
                    temp_vnni.select<REG_K / 2, 1, REG_N, 2>(0, 1) = temp2.select<REG_K / 2, 2, REG_N, 1>(1, p * REG_N);

                    cm_slm_block_write(slm_V, slm_offset + (k + p * REG_N) * REG_K * sizeof(half), temp_vnni.format<half>());
                }
            }
            // if with tail, load with head_size_tail
            // following code will be optimized out when head_size_tail = 0
            if constexpr (head_size % VK_STEP > 0) {
                int k = num_full_blocks * VK_STEP;
                cm_load_2d_with_tail<REG_K, VK_STEP, head_size % VK_STEP>(temp2, value, v_off + k * sizeof(half), v_pitch_bytes);
                // Zero out unused V rows
                for (int r = kv_valid_rows; r < kv_step; r++)
                    temp2.row(r) = 0;
#    pragma unroll
                for (int p = 0; p < VK_STEP / REG_N; p++) {
                    temp_vnni.select<REG_K / 2, 1, REG_N, 2>(0, 0) = temp2.select<REG_K / 2, 2, REG_N, 1>(0, p * REG_N);
                    temp_vnni.select<REG_K / 2, 1, REG_N, 2>(0, 1) = temp2.select<REG_K / 2, 2, REG_N, 1>(1, p * REG_N);

                    cm_slm_block_write(slm_V, slm_offset + (k + p * REG_N) * REG_K * sizeof(half), temp_vnni.format<half>());
                }
            }
        }
        k_off += kv_step * k_pitch_bytes;
        v_off += kv_step * v_pitch_bytes;
    };

    load_slm_KV(0);
    load_slm_KV(kv_step);

    cm_slm_fence(CM_LOCAL_BARRIER);
    cm_sbarrier(1);

    for (int kv_pos = 0; kv_pos < kv_stop; kv_pos += kv_step, slm_buff_id_read++) {
        //
        //  load0->0, signal1,
        //  [load1->1, wait2, signal2, read0]
        //  [load2->2, wait3, signal3, read1]
        //  [load3->3, wait4, signal4, read2]
        //  [load4->0, wait5, signal5, read3]
        //
        //  after wait4, all workers have reached signal3, so:
        //     - all workers have finished load2 & read0.
        //     - we can start to load 4 into SLM slot 0 (i & 3) safely
        //     - we can start to read 2 ((i-2) & 3) safely
        //
        cm_fence(CM_LOCAL_BARRIER);
        cm_sbarrier(0);

        load_slm_KV(kv_pos + 2 * kv_step);

        if (kv_pos + kv_step < kv_stop)
            cm_sbarrier(1);

        uint slm_offset = (slm_buff_id_read & 3) * slm_buff_size;

        //# St = k @ Qt
        matrix<float, kv_step, q_step> St = ugemm_KQ(slm_K, rQ, slm_offset);

        if constexpr (use_causal_mask) {
            if (causal_left < kv_step) {
                vector<float, q_step> cmask = 0.0f;
                int p = causal_left + 1;
                int v = 0;
                for (; p < 0; p++) {
                    cmask[v] = -3.4e38f;
                    if (v < q_step - 1)
                        v++;
                }
                for (; p < kv_step; p++) {
                    cmask[v] = -3.4e38f;
                    St[p] = cm_add<float>(St[p], cmask);
                    if (v < q_step - 1)
                        v++;
                }
            }
            causal_left -= kv_step;
        }

        // mask off k-tails
        int kv_tokens = kv_stop - kv_pos;
        for (int p = kv_tokens; p < kv_step; p++)
            St[p] = -3.4e38f;

        auto max_comp = cm_online_softmax_update(St, cur_max, cur_sum);

        matrix<half, REG_N, REG_K> P;
        Transpose2DMatrix(St, P);

        if (kv_pos == 0)
            ugemm_PV0(slm_V, P, rO, slm_offset);
        else
            ugemm_PV1(slm_V, P, max_comp, rO, slm_offset);
    }

    if (q_tokens_left > 0) {
        //# save cur_O/cur_sum.transpose(0, 1)
        matrix<half, num_P_tiles * REG_M, REG_N> cur_O_f16;
        // Guard the all-masked-row case (every KV block skipped by a sparse block mask, or an
        // otherwise-empty attended range): cur_sum stays exactly 0, and an unguarded cm_inv(0) ->
        // +Inf combines with the (also-zero) rO accumulator into 0*Inf == NaN. Match the CPU
        // reference (ov::reference::block_sparse_attention's `sum > 0.0f ? 1.0f/sum : 0.0f`) by
        // forcing the reciprocal to 0 wherever the sum was 0, so an empty row's output is 0
        // instead of NaN.
        vector<unsigned short, q_step> cur_sum_is_zero = (cur_sum == 0.0f);
        cur_sum = cm_inv(cur_sum);
        cur_sum.merge(0.0f, cur_sum_is_zero);

#    pragma unroll
        for (int k = 0, ri = 0; k < head_size; k += REG_N, ri += num_P_tiles) {
#    pragma unroll
            for (int p = 0; p < num_P_tiles; p++) {
                auto cO = rO[ri + p].format<float, REG_M, REG_N>();
#    pragma unroll
                for (int r = 0; r < cO.n_rows(); r++) {
                    cur_O_f16[r + p * REG_M] = cm_mul<float>(cO.row(r), cur_sum[r + p * REG_M]);
                }
            }
            cm_store_2d(cur_O_f16, output, o_off + k * sizeof(half), o_pitch);
        }
    }
}

#endif  // !CM_HAS_LSC_UNTYPED_2D