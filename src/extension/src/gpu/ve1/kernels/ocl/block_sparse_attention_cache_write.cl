// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// Scatters `updates` (one `tokens_per_group`-token group per write_indices entry and batch) into `cache` in place.
//
// Layout of one batch: region A [lk_cache, NUM_KV_HEADS, HEAD_SIZE] (half, or uchar when compressed); compressed
// caches add region B with the packed half pairs (scale, zp):
//   BY_TOKEN    [NUM_KV_HEADS, lk_cache], one batch spans lk_cache*NUM_KV_HEADS*(HEAD_SIZE+4) bytes
//   BY_CHANNEL  [NUM_KV_HEADS, lk_cache/GROUP_SIZE, HEAD_SIZE], lk_cache*NUM_KV_HEADS*(HEAD_SIZE+HEAD_SIZE/4) bytes
// The batch strides must match block_sparse_attention_prefill_multisource.cl.
//
// JIT constants: NUM_KV_HEADS, HEAD_SIZE, CACHE_COMPRESSION (0 NONE, 1 BY_TOKEN, 2 BY_CHANNEL; default 0),
// GROUP_SIZE (BY_CHANNEL group size, default 16).
//
// The last GWS dimension is B*n_new for every variant; `write_indices` ([n_new]) is shared by the batches.
// CACHE_COMPRESSION==0: GWS {NUM_KV_HEADS*HEAD_SIZE/8, tokens_per_group, B*n_new}; one work item copies 8 halves.
// CACHE_COMPRESSION==1: GWS {NUM_KV_HEADS*16, tokens_per_group, B*n_new}, LWS {16,1,1}; one subgroup per
//                       (kv head, token), lanes stride over the HEAD_SIZE channels.
// CACHE_COMPRESSION==2: GWS {NUM_KV_HEADS*HEAD_SIZE, tokens_per_group/16, B*n_new}; one work item per
//                       (kv head, channel, GROUP_SIZE-token group).
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#ifndef CACHE_COMPRESSION
#define CACHE_COMPRESSION 0
#endif
#ifndef GROUP_SIZE
#define GROUP_SIZE 16
#endif

#if CACHE_COMPRESSION == 0

__kernel void KERNEL_NAME(__global const half* updates,         // [B, n_new, tokens_per_group, NUM_KV_HEADS*HEAD_SIZE]
                          __global const int* write_indices,    // [n_new]
                          __global half* cache,                 // [B, num_slots, tokens_per_group, NUM_KV_HEADS*HEAD_SIZE]
                          uint tokens_per_group,
                          uint n_new,
                          uint lk_cache) {
    const uint dim = (uint)NUM_KV_HEADS * (uint)HEAD_SIZE;
    const uint c8 = (uint)get_global_id(0);
    const uint t = (uint)get_global_id(1);
    const uint gb = (uint)get_global_id(2);
    const uint b = gb / n_new;
    if (c8 >= dim / 8 || t >= tokens_per_group) {
        return;
    }

    const int slot = write_indices[gb % n_new];
    // Division (not slot * tokens_per_group) so that a huge slot cannot wrap the 32-bit product.
    if (slot < 0 || (uint)slot >= lk_cache / tokens_per_group) {
        return;
    }

    const ulong src_off = ((ulong)gb * tokens_per_group + t) * dim + (ulong)c8 * 8;
    const ulong dst_off = ((ulong)b * lk_cache + (ulong)(uint)slot * tokens_per_group + t) * dim + (ulong)c8 * 8;
    vstore8(vload8(0, updates + src_off), 0, cache + dst_off);
}

#elif CACHE_COMPRESSION == 1  // BY_TOKEN

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void KERNEL_NAME(__global const half* updates,       // [B, n_new, tokens_per_group, NUM_KV_HEADS*HEAD_SIZE]
                          __global const int* write_indices,  // [n_new]
                          __global uchar* cache,
                          uint tokens_per_group,
                          uint n_new,
                          uint lk_cache) {
    const uint hkv = (uint)get_group_id(0);
    const uint t = (uint)get_group_id(1);
    const uint gb = (uint)get_group_id(2);
    const uint b = gb / n_new;
    const uint lane = (uint)get_sub_group_local_id();
    const uint dim = (uint)NUM_KV_HEADS * (uint)HEAD_SIZE;

    const int slot = write_indices[gb % n_new];
    if (slot < 0 || (uint)slot >= lk_cache / tokens_per_group) {
        return;
    }

    __global uchar* batch = cache + (ulong)b * lk_cache * NUM_KV_HEADS * ((uint)HEAD_SIZE + 4);
    const ulong region_b_base = (ulong)lk_cache * dim;
    const ulong region_b_head_stride = (ulong)lk_cache * 4;

    __global const half* row = updates + ((ulong)gb * tokens_per_group + t) * dim + (ulong)hkv * HEAD_SIZE;

    float lmax = -INFINITY;
    float lmin = INFINITY;
    for (uint c = lane; c < (uint)HEAD_SIZE; c += 16) {
        const float x = (float)row[c];
        lmax = fmax(lmax, x);
        lmin = fmin(lmin, x);
    }
    const half max_val = (half)sub_group_reduce_max(lmax);
    const half min_val = (half)sub_group_reduce_min(lmin);
    const half qrange = max_val - min_val;
    // Small-range guard (avoids +-INF scale/zp for tiny non-zero ranges).
    const bool qrange_is_zero = (qrange == (half)0.0f);
    const float min_range = ((float)max_val < 0.0f ? -(float)max_val : (float)max_val) * 0.1f;
    const float adjust_val = min_range > 1.0f ? min_range : 1.0f;
    float qrange_f = (float)qrange;
    if (qrange_f <= min_range) {
        qrange_f += adjust_val;
    }
    const float scale_val = qrange_is_zero ? 1.0f : 255.0f / qrange_f;
    const half scale_h = (half)scale_val;
    const half zp_val = (half)((0.0f - (float)min_val) * scale_val);

    const ulong dst_tok = (ulong)(uint)slot * tokens_per_group + t;
    __global uchar* dst = batch + dst_tok * dim + (ulong)hkv * HEAD_SIZE;
    for (uint c = lane; c < (uint)HEAD_SIZE; c += 16) {
        // One rounding (fma): the cache bytes depend on it.
        half q = fma(scale_h, row[c], zp_val);
        q = fmin(fmax(q, (half)0.0f), (half)255.0f);
        dst[c] = convert_uchar_sat_rte(q);
    }

    if (lane == 0) {
        __global half* scale_ptr = (__global half*)(batch + region_b_base + hkv * region_b_head_stride + dst_tok * 4);
        scale_ptr[0] = (half)(1.0f / scale_val);
        scale_ptr[1] = zp_val;
    }
}

#elif CACHE_COMPRESSION == 2  // BY_CHANNEL (K only)

__kernel void KERNEL_NAME(__global const half* updates,       // [B, n_new, tokens_per_group, NUM_KV_HEADS*HEAD_SIZE]
                          __global const int* write_indices,  // [n_new]
                          __global uchar* cache,
                          uint tokens_per_group,
                          uint n_new,
                          uint lk_cache) {
    const uint gid0 = (uint)get_global_id(0);
    const uint group_in_call = (uint)get_global_id(1);
    const uint gb = (uint)get_global_id(2);
    const uint b = gb / n_new;
    if (gid0 >= (uint)NUM_KV_HEADS * (uint)HEAD_SIZE || group_in_call * (uint)GROUP_SIZE >= tokens_per_group) {
        return;
    }
    const uint hkv = gid0 / (uint)HEAD_SIZE;
    const uint c = gid0 % (uint)HEAD_SIZE;
    const uint dim = (uint)NUM_KV_HEADS * (uint)HEAD_SIZE;

    const int slot = write_indices[gb % n_new];
    if (slot < 0 || (uint)slot >= lk_cache / tokens_per_group) {
        return;
    }

    __global uchar* batch = cache + (ulong)b * lk_cache * NUM_KV_HEADS * ((uint)HEAD_SIZE + (uint)HEAD_SIZE / 4);
    const ulong region_b_base = (ulong)lk_cache * dim;
    const ulong region_b_head_stride = (ulong)(lk_cache / (uint)GROUP_SIZE) * (uint)HEAD_SIZE * 4;

    const ulong src_tok_base = (ulong)gb * tokens_per_group + group_in_call * (uint)GROUP_SIZE;
    const ulong dst_tok_base = (ulong)(uint)slot * tokens_per_group + group_in_call * (uint)GROUP_SIZE;
    const ulong dst_group = dst_tok_base / (uint)GROUP_SIZE;

    half col[GROUP_SIZE];
    half max_val = updates[src_tok_base * dim + gid0];
    half min_val = max_val;
#pragma unroll
    for (int t = 0; t < GROUP_SIZE; t++) {
        col[t] = updates[(src_tok_base + t) * dim + gid0];
        max_val = fmax(max_val, col[t]);
        min_val = fmin(min_val, col[t]);
    }

    const half qrange = max_val - min_val;
    const bool qrange_is_zero = (qrange == (half)0.0f);
    const float min_range = ((float)max_val < 0.0f ? -(float)max_val : (float)max_val) * 0.1f;
    const float adjust_val = min_range > 1.0f ? min_range : 1.0f;
    float qrange_f = (float)qrange;
    if (qrange_f <= min_range) {
        qrange_f += adjust_val;
    }
    const float scale_val = qrange_is_zero ? 1.0f : 255.0f / qrange_f;
    const half scale_h = (half)scale_val;
    const half zp_val = (half)((0.0f - (float)min_val) * scale_val);

#pragma unroll
    for (int t = 0; t < GROUP_SIZE; t++) {
        // One rounding (fma): the cache bytes depend on it.
        half q = fma(scale_h, col[t], zp_val);
        q = fmin(fmax(q, (half)0.0f), (half)255.0f);
        batch[(dst_tok_base + t) * dim + gid0] = convert_uchar_sat_rte(q);
    }

    __global half* scale_ptr =
        (__global half*)(batch + region_b_base + hkv * region_b_head_stride + dst_group * (uint)HEAD_SIZE * 4 + (ulong)c * 4);
    scale_ptr[0] = (half)(1.0f / scale_val);
    scale_ptr[1] = zp_val;
}

#endif  // CACHE_COMPRESSION
