// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// Dual-source (cache + current) BlockSparseAttention prefill. Attending to the cache then to the current K/V with
// one set of online-softmax accumulators equals one pass over concat(cache, current). No causal mask.
//
// KV_CACHE_COMPRESSION (0 NONE, 1 BY_TOKEN, 2 BY_CHANNEL for K; V is BY_TOKEN): key_cache / value_cache hold region A
// [B][Lk_cache][Hkv][HS] u8 followed by region B, the (scale, zp) half pairs: [Hkv][Lk_cache] per token, or for a
// BY_CHANNEL K [Hkv][Lk_cache/16][HS]. The current K/V are always f16.
#include "include/rtext_ocl_bsa_prefill.hpp"

#ifndef KV_CACHE_COMPRESSION
#    define KV_CACHE_COMPRESSION 0
#endif
#ifndef MASK_BATCH
#    define MASK_BATCH 0
#endif

#if KV_CACHE_COMPRESSION
#    define CACHE_T uchar
#else
#    define CACHE_T half
#endif

#if USE_XMX
// f16 sources are read straight from global memory (no SLM, no barrier); only an int8 cache is staged.
#    define BSA_SLM_SOURCES (KV_CACHE_COMPRESSION ? 1 : 0)
#else
#    define BSA_SLM_SOURCES 2
#endif

__attribute__((intel_reqd_sub_group_size(BSA_SIMD))) __attribute__((reqd_work_group_size(1, 1, BSA_WG))) __kernel void
KERNEL_NAME(const __global half* query,
            const __global CACHE_T* key_cache,
            const __global CACHE_T* value_cache,
            const __global half* key_cur,
            const __global half* value_cur,
            float scale,
            __global half* output,
            int q_len,
            int kv_len_cache,
            int kv_len_cur,
            const __global uchar* sparse_block_mask,
            int num_q_blocks,
            int num_k_blocks_cache,
            int num_k_blocks_cur) {
#if BSA_SLM_SOURCES
    __local half slm_k[2][BSA_TILE];
    __local half slm_v[2][BSA_TILE];
#endif
#if USE_XMX
    __local half slm_p[BSA_NSG][BSA_P_TILE];
    __local half* pt = slm_p[get_sub_group_id()];
#else
    __local half* pt = 0;
#endif

    const int num_heads = CMFLA_NUM_HEADS;
    const int num_kv_heads = CMFLA_NUM_KV_HEADS;
    // Work-groups of the same (batch, head) are consecutive (dim 1 = query block): they share K/V in the caches.
    const uint bh = get_group_id(2);
    const uint b = bh / num_heads;
    const uint h = bh % num_heads;
    const uint hkv = h / (num_heads / num_kv_heads);
    const uint b_mask = MASK_BATCH == 1 ? 0 : b;

    const int q_wg0 = get_group_id(1) * BSA_WG;
    const int q = q_wg0 + get_local_id(2);
    const int q_sg0 = q - (int)get_sub_group_local_id();
    const int q_valid = q < q_len;

    bsa_q_t qv[HS / 16];
    bsa_load_q(query + (((size_t)b * q_len + q) * num_heads + h) * HS, q_valid, scale * BSA_LOG2E, qv);
    float8 o[BSA_O_TILES];
    __attribute__((opencl_unroll_hint)) for (int j = 0; j < BSA_O_TILES; j++) {
        o[j] = (float8)(0.0f);
    }
    float m = BSA_MAX_INIT;
    float l = 0.0f;

    const uint pitch = num_kv_heads * HS;
    const int num_k_blocks = num_k_blocks_cache + num_k_blocks_cur;
    const bsa_mask mk = bsa_make_mask(sparse_block_mask + (size_t)(b_mask * num_heads + h) * num_q_blocks * num_k_blocks,
                                      num_k_blocks,
                                      num_q_blocks,
                                      q_wg0,
                                      q_sg0);

    const __global CACHE_T* kc = key_cache + ((size_t)b * kv_len_cache * num_kv_heads + hkv) * HS;
    const __global CACHE_T* vc = value_cache + ((size_t)b * kv_len_cache * num_kv_heads + hkv) * HS;
#if KV_CACHE_COMPRESSION
    // Region B follows region A of the batch. The batch strides must match block_sparse_attention_cache_write.cl:
    // V is BY_TOKEN (HS + 4 bytes per token), a BY_CHANNEL K spans HS + HS / 4.
#    if KV_CACHE_COMPRESSION == 2
    const size_t batch_bytes_k = (size_t)kv_len_cache * num_kv_heads * (HS + HS / 4);
#    else
    const size_t batch_bytes_k = (size_t)kv_len_cache * num_kv_heads * (HS + 4);
#    endif
    const size_t batch_bytes_v = (size_t)kv_len_cache * num_kv_heads * (HS + 4);
    const __global uchar* region_b_k = (const __global uchar*)key_cache + b * batch_bytes_k + (size_t)kv_len_cache * pitch;
    const __global uchar* region_b_v =
        (const __global uchar*)value_cache + b * batch_bytes_v + (size_t)kv_len_cache * pitch;
    kc = key_cache + b * batch_bytes_k + hkv * HS;
    vc = value_cache + b * batch_bytes_v + hkv * HS;
#    if KV_CACHE_COMPRESSION == 2
    const __global half* k_meta = (const __global half*)(region_b_k + (size_t)hkv * (kv_len_cache / 16) * HS * 4);
#    else
    const __global half* k_meta = (const __global half*)(region_b_k + (size_t)hkv * kv_len_cache * 4);
#    endif
    const __global half* v_meta = (const __global half*)(region_b_v + (size_t)hkv * kv_len_cache * 4);
#endif
    const __global half* kcur = key_cur + ((size_t)b * kv_len_cur * num_kv_heads + hkv) * HS;
    const __global half* vcur = value_cur + ((size_t)b * kv_len_cur * num_kv_heads + hkv) * HS;

#if BSA_SLM_SOURCES
    // SLM sources in order (cache, current), chunks of the KV blocks a query block of the work-group needs:
    // (src, pos) is the next chunk to load, (c_src, c_pos) the chunk staged in slm[buf].
    int src = 0;
    int pos = 0;
    int buf = 0;
    int have = 0;
    int c_src = 0, c_pos = 0;
#    if KV_CACHE_COMPRESSION && defined(BSA_U8_TWO_PHASE)
    bsa_u8_raw raw;
#    endif
    while (1) {
        int found = 0;
        while (src < BSA_SLM_SOURCES) {
            const int len = src == 0 ? kv_len_cache : kv_len_cur;
            const int blk_off = src == 0 ? 0 : num_k_blocks_cache;
            while (pos < len) {
                if (bsa_wg_needs(mk, blk_off + pos / SPARSE_BLOCK_SIZE)) {
                    found = 1;
                    break;
                }
                pos = (pos / SPARSE_BLOCK_SIZE + 1) * SPARSE_BLOCK_SIZE;
            }
            if (found) {
                break;
            }
            src++;
            pos = 0;
        }
        const int tgt = have ? buf ^ 1 : buf;  // buffer of the chunk loaded in this iteration
        if (found) {
            __local half* ks = slm_k[tgt];
            __local half* vs = slm_v[tgt];
            if (src == 0) {
#    if KV_CACHE_COMPRESSION && defined(BSA_U8_TWO_PHASE)
                bsa_u8_fetch(kc, vc, k_meta, v_meta, KV_CACHE_COMPRESSION == 2, pitch, pos, kv_len_cache, &raw);
#    elif KV_CACHE_COMPRESSION
                bsa_load_chunk_u8(kc, vc, k_meta, v_meta, KV_CACHE_COMPRESSION == 2, pitch, pos, kv_len_cache, ks, vs);
#    else
                bsa_load_chunk_f16(kc, vc, pitch, pos, kv_len_cache, ks, vs);
#    endif
            } else {
                bsa_load_chunk_f16(kcur, vcur, pitch, pos, kv_len_cur, ks, vs);
            }
        }
        if (have) {
            // The chunk staged in slm[buf] was completed by the barrier of the previous iteration.
            const int c_blk = (c_src == 0 ? 0 : num_k_blocks_cache) + c_pos / SPARSE_BLOCK_SIZE;
            if (bsa_sg_needs(mk, c_blk)) {
                bsa_chunk(slm_k[buf], slm_v[buf], c_pos, c_src == 0 ? kv_len_cache : kv_len_cur, 0, 0, qv, o, &m, &l, pt);
            }
            buf ^= 1;
        }
        if (!found) {
            break;
        }
#    if KV_CACHE_COMPRESSION && defined(BSA_U8_TWO_PHASE)
        // The raw chunk fetched before the computation is dequantized into the free buffer.
        bsa_u8_commit(&raw, KV_CACHE_COMPRESSION == 2, slm_k[tgt], slm_v[tgt]);
#    endif
        barrier(CLK_LOCAL_MEM_FENCE);
        have = 1;
        c_src = src;
        c_pos = pos;
        pos += KV_CHUNK;
    }
#endif

#if USE_XMX
    for (int s = BSA_SLM_SOURCES; s < 2; s++) {
        const int len = s == 0 ? kv_len_cache : kv_len_cur;
        const int blk_off = s == 0 ? 0 : num_k_blocks_cache;
        const bsa_surface ks = bsa_make_surface(s == 0 ? (const __global half*)kc : kcur);
        const bsa_surface vs = bsa_make_surface(s == 0 ? (const __global half*)vc : vcur);
        for (int p = 0; p < len; p += SPARSE_BLOCK_SIZE) {
            if (!bsa_sg_needs(mk, blk_off + p / SPARSE_BLOCK_SIZE)) {
                continue;
            }
            const int end = min(p + SPARSE_BLOCK_SIZE, len);
            for (int kv0 = p; kv0 < end; kv0 += BSA_SIMD) {
                bsa_step_global(ks, vs, len, pitch * 2, kv0, len - kv0, qv, o, &m, &l, pt);
            }
        }
    }
#endif

    bsa_store_o(output + (((size_t)b * q_len + q_sg0) * num_heads + h) * HS, num_heads * HS, q_len - q_sg0, o, l);
}
