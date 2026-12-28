// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// Block-level QK^T on the pooled Q/K vectors, scaled, with
// the tiled local-window mask, fused with the row-wise softmax (float probabilities).
//
// JIT constants: NUM_HEADS, HEAD_DIM, HAS_CACHE_VALID_MASK (default 0), NUM_SLOTS and VALID_SLOTS_I64 (only used with
// HAS_CACHE_VALID_MASK: ring columns without history are masked, the current columns never are).
// GWS {num_q_windows*16, NUM_HEADS, 1}, LWS {16,1,1}: one subgroup per (q window = group id 0, head = group id 1);
// lanes split the channels of every dot product.
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#ifndef HAS_CACHE_VALID_MASK
#define HAS_CACHE_VALID_MASK 0
#endif
#if HAS_CACHE_VALID_MASK
#include "include/rtext_ocl_dbm_valid_slots.hpp"
#endif
#define DBM_J ((HEAD_DIM + 15) / 16)
// The dot product of a power-of-two HEAD_DIM is reduced by halving the vector; other sizes in another (fixed) order.
#define DBM_POW2 ((HEAD_DIM & (HEAD_DIM - 1)) == 0)
#define DBM_LANES (HEAD_DIM < 16 ? HEAD_DIM : 16)

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void KERNEL_NAME(__global const half* pooled_q,       // [num_q_windows, NUM_HEADS, HEAD_DIM]
                          __global const half* pooled_k,       // [num_k_windows, NUM_HEADS, HEAD_DIM]
                          __global const uchar* local_mask,    // [spatial_windows, spatial_windows_k]
                          __global float* raw_scores,          // [NUM_HEADS, num_q_windows, num_k_windows]
                          __global float* probs,               // [NUM_HEADS, num_q_windows, num_k_windows]
                          int num_q_windows,
                          int num_k_windows,
                          int spatial_windows,
                          int spatial_windows_k,
                          float scale
#if HAS_CACHE_VALID_MASK
                          ,
                          __global const int* valid_slots,
                          int num_k_windows_cache
#endif
) {
    const float log2e = 1.4426950408889634f;
    // row_max is initialised above masked_score, so a fully masked row keeps row_max == row_max_init.
    const float row_max_init = -3.0e38f;
    const float masked_score = -3.3e38f;

    const uint lane = (uint)get_sub_group_local_id();
    const uint l = (uint)get_group_id(0);
    const uint h = (uint)get_group_id(1);
    if ((int)l >= num_q_windows) {
        return;
    }

    // Lane i holds the channels i + 16 j of q: the dot product is reduced by halving the vector (the first halvings
    // stay in the lane, the last four go across lanes).
    __global const half* qrow = pooled_q + ((ulong)l * NUM_HEADS + h) * HEAD_DIM;
    float qv[DBM_J];
    __attribute__((opencl_unroll_hint)) for (int j = 0; j < DBM_J; j++) {
        qv[j] = lane + 16 * j < HEAD_DIM ? (float)qrow[lane + 16 * j] : 0.0f;
    }

    const uint l_spatial = l % (uint)spatial_windows;
    // local_mask is row-major with row stride spatial_windows_k.
    const ulong mask_row_off = (ulong)l_spatial * (uint)spatial_windows_k;
    const ulong out_row_off = ((ulong)h * num_q_windows + l) * (ulong)num_k_windows;

#if HAS_CACHE_VALID_MASK
    const int valid_k_windows_cache = dbm_valid_k_windows(valid_slots, num_k_windows_cache);
#endif

    // Pass 1: score + masks, running row max. Chunks of 16 k windows: window base + i is reduced by all lanes and
    // its score kept by lane i.
    float row_max = row_max_init;
    for (int base = 0; base < num_k_windows; base += 16) {
        float mine = 0.0f;
        for (int i = 0; i < 16 && base + i < num_k_windows; i++) {
            __global const half* krow = pooled_k + ((ulong)(base + i) * NUM_HEADS + h) * HEAD_DIM;
            float p[DBM_J];
            __attribute__((opencl_unroll_hint)) for (int j = 0; j < DBM_J; j++) {
                p[j] = lane + 16 * j < HEAD_DIM ? qv[j] * (float)krow[lane + 16 * j] : 0.0f;
            }
#if DBM_POW2
            __attribute__((opencl_unroll_hint)) for (int n = DBM_J / 2; n >= 1; n /= 2) {
                __attribute__((opencl_unroll_hint)) for (int j = 0; j < n; j++) {
                    p[j] = p[j] + p[j + n];
                }
            }
#else
            __attribute__((opencl_unroll_hint)) for (int j = 1; j < DBM_J; j++) {
                p[0] = p[0] + p[j];
            }
#endif
            float dot = p[0];
            __attribute__((opencl_unroll_hint)) for (int n = (DBM_POW2 ? DBM_LANES : 16) / 2; n >= 1; n /= 2) {
                dot = dot + intel_sub_group_shuffle_down(dot, dot, n);
            }
            dot = sub_group_broadcast(dot, 0);
            mine = lane == (uint)i ? dot : mine;
        }
        const int m = base + (int)lane;
        if (m < num_k_windows) {
            float score = mine * scale;
            if (!local_mask[mask_row_off + (uint)m % (uint)spatial_windows_k]) {
                score = masked_score;
            }
#if HAS_CACHE_VALID_MASK
            if (m < num_k_windows_cache && m >= valid_k_windows_cache) {
                score = masked_score;
            }
#endif
            raw_scores[out_row_off + m] = score;
            row_max = fmax(row_max, score);
        }
    }
    row_max = sub_group_reduce_max(row_max);

    // Fully masked row: all-zero probabilities (not uniform, not NaN).
    if (row_max <= row_max_init) {
        for (int m = lane; m < num_k_windows; m += 16) {
            probs[out_row_off + m] = 0.0f;
        }
        return;
    }

    // Pass 2: exp (as exp2) of the shifted score; masked entries are set to 0 explicitly.
    // The sum runs in window order.
    float sum = 0.0f;
    for (int base = 0; base < num_k_windows; base += 16) {
        const int m = base + (int)lane;
        float e = 0.0f;
        if (m < num_k_windows) {
            const float v = raw_scores[out_row_off + m];
            e = (v <= masked_score) ? 0.0f : native_exp2((v - row_max) * log2e);
            raw_scores[out_row_off + m] = e;
        }
        for (int i = 0; i < 16 && base + i < num_k_windows; i++) {
            sum += sub_group_broadcast(e, i);
        }
    }

    // Pass 3: normalize.
    const float inv_sum = sum > 0.0f ? 1.0f / sum : 0.0f;
    for (int m = lane; m < num_k_windows; m += 16) {
        probs[out_row_off + m] = raw_scores[out_row_off + m] * inv_sum;
    }
}
