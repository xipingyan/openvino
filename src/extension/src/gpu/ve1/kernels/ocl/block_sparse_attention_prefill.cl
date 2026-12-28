// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// Single-source BlockSparseAttention prefill, OpenCL C port of block_sparse_attention_prefill.cm (same arguments for
// the configuration the provider builds: runtime scale, block mask, no additive mask, f16 K/V). CMFLA_IS_CAUSAL masks
// key j > query i (top-left aligned).
#include "include/rtext_ocl_bsa_prefill.hpp"

#ifndef CMFLA_IS_CAUSAL
#    define CMFLA_IS_CAUSAL 0
#endif
#ifndef MASK_BATCH
#    define MASK_BATCH 0
#endif
#if HAS_ATTN_MASK_INPUT
#    error "OCL block sparse attention has no additive attention mask"
#endif

__attribute__((intel_reqd_sub_group_size(BSA_SIMD))) __attribute__((reqd_work_group_size(1, 1, BSA_WG))) __kernel void
KERNEL_NAME(const __global half* query,
            const __global half* key,
            const __global half* value,
            float scale,
            __global half* output,
            int q_len,
            int kv_len,
            const __global uchar* sparse_block_mask,
            int num_q_blocks,
            int num_k_blocks) {
#if !USE_XMX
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
    const bsa_mask mk = bsa_make_mask(sparse_block_mask + (size_t)(b_mask * num_heads + h) * num_q_blocks * num_k_blocks,
                                      num_k_blocks,
                                      num_q_blocks,
                                      q_wg0,
                                      q_sg0);
    const __global half* k = key + ((size_t)b * kv_len * num_kv_heads + hkv) * HS;
    const __global half* v = value + ((size_t)b * kv_len * num_kv_heads + hkv) * HS;

#if USE_XMX
    // K/V are read straight from global memory: no SLM, no barrier, so a subgroup stops at its own causal end.
    const int sg_stop = CMFLA_IS_CAUSAL ? min(kv_len, q_sg0 + BSA_SIMD) : kv_len;
    const bsa_surface ksurf = bsa_make_surface(k);
    const bsa_surface vsurf = bsa_make_surface(v);
    for (int p = 0; p < sg_stop; p += SPARSE_BLOCK_SIZE) {
        if (!bsa_sg_needs(mk, p / SPARSE_BLOCK_SIZE)) {
            continue;
        }
        const int end = min(p + SPARSE_BLOCK_SIZE, sg_stop);
        for (int kv0 = p; kv0 < end; kv0 += BSA_SIMD) {
            bsa_step_global(ksurf,
                            vsurf,
                            kv_len,
                            pitch * 2,
                            kv0,
                            bsa_limit(kv0, kv_len, CMFLA_IS_CAUSAL, q),
                            qv,
                            o,
                            &m,
                            &l,
                            pt);
        }
    }
#else
    // Keys beyond the last query of the work-group are causally masked for all its queries.
    const int kv_stop = CMFLA_IS_CAUSAL ? min(kv_len, q_wg0 + BSA_WG) : kv_len;
    int pos = 0;
    int buf = 0;
    int have = 0;
    int c_pos = 0;
    while (1) {
        while (pos < kv_stop && !bsa_wg_needs(mk, pos / SPARSE_BLOCK_SIZE)) {
            pos = (pos / SPARSE_BLOCK_SIZE + 1) * SPARSE_BLOCK_SIZE;
        }
        const int found = pos < kv_stop;
        if (found) {
            bsa_load_chunk_f16(k, v, pitch, pos, kv_len, slm_k[have ? buf ^ 1 : buf], slm_v[have ? buf ^ 1 : buf]);
        }
        if (have) {
            if (bsa_sg_needs(mk, c_pos / SPARSE_BLOCK_SIZE)) {
                bsa_chunk(slm_k[buf], slm_v[buf], c_pos, kv_stop, CMFLA_IS_CAUSAL, q, qv, o, &m, &l, pt);
            }
            buf ^= 1;
        }
        if (!found) {
            break;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        have = 1;
        c_pos = pos;
        pos += KV_CHUNK;
    }
#endif

    bsa_store_o(output + (((size_t)b * q_len + q_sg0) * num_heads + h) * HS, num_heads * HS, q_len - q_sg0, o, l);
}
