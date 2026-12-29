// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// Mean-pool a windowed [N, WINDOW_TOKENS, NUM_HEADS*HEAD_DIM] tensor
// (half, or with K_CACHE_COMPRESSION the int8-packed K cache with region A / region B layout) over the window tokens,
// per head -> pooled [N(+out_row_offset), NUM_HEADS, HEAD_DIM] half.
//
// JIT constants: NUM_HEADS, HEAD_DIM, WINDOW_TOKENS, K_CACHE_COMPRESSION (0/1/2, default 0), HAS_OUT_ROW_OFFSET
// (default 0), GROUP_SIZE (BY_CHANNEL group size, default 16), HAS_VALID_SLOTS with NUM_SLOTS / VALID_SLOTS_I64
// (K-cache source only): a ring window without history is never selected, but its row is zeroed to stay defined.
// GWS {num_windows*16, NUM_HEADS, 1}, LWS {16,1,1}: one subgroup per (window = group id 0, head = group id 1); lanes
// stride over HEAD_DIM, serial over the WINDOW_TOKENS tokens.
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#ifndef K_CACHE_COMPRESSION
#define K_CACHE_COMPRESSION 0
#endif
#ifndef GROUP_SIZE
#define GROUP_SIZE 16
#endif
#ifndef HAS_OUT_ROW_OFFSET
#define HAS_OUT_ROW_OFFSET 0
#endif
#ifndef HAS_VALID_SLOTS
#define HAS_VALID_SLOTS 0
#endif

#if HAS_VALID_SLOTS
#include "include/rtext_ocl_dbm_valid_slots.hpp"
#endif

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void KERNEL_NAME(
#if K_CACHE_COMPRESSION
    __global const uchar* windowed,
#else
    __global const half* windowed,
#endif
    __global half* pooled
#if HAS_OUT_ROW_OFFSET
    ,
    uint out_row_offset
#endif
#if K_CACHE_COMPRESSION
    // Total physical token-row count of the cache, locates region B.
    ,
    uint lk_cache_raw
#endif
#if HAS_VALID_SLOTS
    ,
    __global const int* valid_slots,
    int num_k_windows_cache
#endif
) {
    const uint D_full = (uint)NUM_HEADS * (uint)HEAD_DIM;
    const uint lane = (uint)get_sub_group_local_id();
    const uint w = (uint)get_group_id(0);
    const uint h = (uint)get_group_id(1);

#if HAS_VALID_SLOTS
    if ((int)w >= dbm_valid_k_windows(valid_slots, num_k_windows_cache)) {
        for (int d = lane; d < HEAD_DIM; d += 16) {
            pooled[((ulong)w * NUM_HEADS + h) * HEAD_DIM + d] = (half)0.0f;
        }
        return;
    }
#endif

    float acc[(HEAD_DIM + 15) / 16];
#pragma unroll
    for (int i = 0; i < (HEAD_DIM + 15) / 16; i++) {
        acc[i] = 0.0f;
    }

#if K_CACHE_COMPRESSION == 1
    const ulong raw_tok_base = (ulong)w * WINDOW_TOKENS;
    const ulong row_base = raw_tok_base * D_full + (ulong)h * HEAD_DIM;
    // Region B: head-major, token-contiguous, right after region A.
    const ulong region_b_off = (ulong)lk_cache_raw * D_full + (ulong)h * lk_cache_raw * 4 + raw_tok_base * 4;
    for (uint t = 0; t < (uint)WINDOW_TOKENS; t++) {
        __global const uchar* raw_row = windowed + row_base + (ulong)t * D_full;
        __global const half* meta_ptr = (__global const half*)(windowed + region_b_off + (ulong)t * 4);
        const half scale = meta_ptr[0];
        const half zp = meta_ptr[1];
#pragma unroll
        for (int i = 0; i < (HEAD_DIM + 15) / 16; i++) {
            const int d = lane + 16 * i;
            if (d < HEAD_DIM) {
                half row = (half)raw_row[d] - zp;
                row = row * scale;
                acc[i] += (float)row;
            }
        }
    }
#elif K_CACHE_COMPRESSION == 2
    const ulong raw_tok_base = (ulong)w * WINDOW_TOKENS;
    const ulong row_base = raw_tok_base * D_full + (ulong)h * HEAD_DIM;
    // Region B: head-major, then group-major, then channel-contiguous, right after region A.
    const ulong region_b_head_stride = (ulong)(lk_cache_raw / (uint)GROUP_SIZE) * HEAD_DIM * 4;
    const ulong region_b_head_base = (ulong)lk_cache_raw * D_full + (ulong)h * region_b_head_stride;
    half scale_v[(HEAD_DIM + 15) / 16];
    half zp_v[(HEAD_DIM + 15) / 16];
    for (uint t = 0; t < (uint)WINDOW_TOKENS; t++) {
        __global const uchar* raw_row = windowed + row_base + (ulong)t * D_full;
        // Per-channel scale/zp, re-read once per GROUP_SIZE-token group.
        if (t % (uint)GROUP_SIZE == 0) {
            const ulong group = (raw_tok_base + t) / (uint)GROUP_SIZE;
            __global const half* meta = (__global const half*)(windowed + region_b_head_base + group * HEAD_DIM * 4);
#pragma unroll
            for (int i = 0; i < (HEAD_DIM + 15) / 16; i++) {
                const int d = lane + 16 * i;
                if (d < HEAD_DIM) {
                    scale_v[i] = meta[2 * d];
                    zp_v[i] = meta[2 * d + 1];
                }
            }
        }
#pragma unroll
        for (int i = 0; i < (HEAD_DIM + 15) / 16; i++) {
            const int d = lane + 16 * i;
            if (d < HEAD_DIM) {
                half row = (half)raw_row[d] - zp_v[i];
                row = row * scale_v[i];
                acc[i] += (float)row;
            }
        }
    }
#else
    const ulong row_base = (ulong)w * WINDOW_TOKENS * D_full + (ulong)h * HEAD_DIM;
    for (uint t = 0; t < (uint)WINDOW_TOKENS; t++) {
        __global const half* row = windowed + row_base + (ulong)t * D_full;
#pragma unroll
        for (int i = 0; i < (HEAD_DIM + 15) / 16; i++) {
            const int d = lane + 16 * i;
            if (d < HEAD_DIM) {
                acc[i] += (float)row[d];
            }
        }
    }
#endif

#if HAS_OUT_ROW_OFFSET
    const uint out_row = w + out_row_offset;
#else
    const uint out_row = w;
#endif
    const ulong out_off = ((ulong)out_row * NUM_HEADS + h) * HEAD_DIM;
    const float inv_window = 1.0f / (float)WINDOW_TOKENS;
#pragma unroll
    for (int i = 0; i < (HEAD_DIM + 15) / 16; i++) {
        const int d = lane + 16 * i;
        if (d < HEAD_DIM) {
            pooled[out_off + d] = (half)(acc[i] * inv_window);
        }
    }
}
