// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// OpenCL C port of ../cm/block_sparse_attention_decode.cm: single-token (decode) split-KV attention producing, per
// (batch, head, partition), the local softmax denominator / max and the normalized partial output consumed by
// block_sparse_attention_decode_finalization.cl.
//
// GWS {16, B*Hq, num_partitions}, LWS {16,1,1}: one subgroup per (bh = group id 1, partition = group id 2). Keys are
// processed in chunks of 16: lane j computes the score of key kv_pos+j; for P*V the lanes stride over head_size.
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#if (CMFLA_HEAD_SIZE % 16) != 0
#error "block_sparse_attention_decode.cl requires CMFLA_HEAD_SIZE % 16 == 0"
#endif

#ifndef HAS_ATTN_MASK_INPUT
#define HAS_ATTN_MASK_INPUT 0
#endif
#ifndef HAS_SCALE_INPUT
#define HAS_SCALE_INPUT 0
#endif
#ifndef CMFLA_KV_PARTITION_SIZE
#define CMFLA_KV_PARTITION_SIZE 256
#endif
#ifndef SPARSE_BLOCK_SIZE
#define SPARSE_BLOCK_SIZE 1
#endif
#ifndef CMFLA_IS_CAUSAL
#define CMFLA_IS_CAUSAL 0
#endif
#ifndef MASK_BATCH
#define MASK_BATCH 0
#endif
#ifndef CMFLA_Q_SCALED_BY_LOG2
#define CMFLA_Q_SCALED_BY_LOG2 1
#endif
// 0: [B,H,S,D] (heads outer), 1: [B,S,H,D] (heads inner)
#ifndef Q_TRANSPOSE_ORDER
#define Q_TRANSPOSE_ORDER 0
#endif
#ifndef K_TRANSPOSE_ORDER
#define K_TRANSPOSE_ORDER 0
#endif
#ifndef V_TRANSPOSE_ORDER
#define V_TRANSPOSE_ORDER 0
#endif

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void KERNEL_NAME(__global const half* query,
                          __global const half* key,
                          __global const half* value,
#if HAS_ATTN_MASK_INPUT
                          __global const half* attn_mask,  // [1,1,1,kv_len], additive, pre-scale units
#endif
#if HAS_SCALE_INPUT
                          float scale,  // overrides CMFLA_SCALE_FACTOR when set
#endif
                          __global float* exp_sums,    // [B,Hq,1,num_partitions]
                          __global float* max_logits,  // [B,Hq,1,num_partitions]
                          __global half* tmp_out,      // [B,Hq,1,num_partitions,D]
                          int kv_len
#if SPARSE_BLOCK_SIZE > 1
                          ,
                          __global const uchar* sparse_block_mask,  // [Bm,Hq,1,num_k_blocks]
                          int num_k_blocks
#endif
) {
    const int num_heads = CMFLA_NUM_HEADS;
    const int num_kv_heads = CMFLA_NUM_KV_HEADS;
    const int head_size = CMFLA_HEAD_SIZE;
    const int group_size = num_heads / num_kv_heads;
    const int KV_PARTITION_SIZE = CMFLA_KV_PARTITION_SIZE;
    const float log2e = 1.4426950408889634f;
    const float neg_big = -3.4e38f;

    const uint lane = (uint)get_sub_group_local_id();
    const uint bh = (uint)get_group_id(1);
    const uint b = bh / num_heads;
    const uint h = bh % num_heads;
    const uint hkv = h / group_size;
    const int p = (int)get_group_id(2);

    // Partitions span the full kv_len so that finalization sees one entry per partition; causal decode keeps key 0 only.
    const int kv_total = kv_len;
#if CMFLA_IS_CAUSAL
    if (kv_len > 1) {
        kv_len = 1;
    }
#endif

    const int kv_start = p * KV_PARTITION_SIZE;
    const int num_partitions = (kv_total + KV_PARTITION_SIZE - 1) / KV_PARTITION_SIZE;
    const ulong out_idx = (ulong)bh * num_partitions + p;
    if (kv_start >= kv_len) {
        // Empty partition (causal decode): contributes nothing to the finalization merge.
        if (lane == 0) {
            exp_sums[out_idx] = 0.0f;
            max_logits[out_idx] = neg_big;
        }
        for (int d = lane; d < head_size; d += 16) {
            tmp_out[out_idx * head_size + d] = (half)0.0f;
        }
        return;
    }
    int kv_count = kv_len - kv_start;
    if (kv_count > KV_PARTITION_SIZE) {
        kv_count = KV_PARTITION_SIZE;
    }

#if HAS_SCALE_INPUT
#if CMFLA_Q_SCALED_BY_LOG2
    const float q_prescale_rt = scale * log2e;
#else
    const float q_prescale_rt = scale;
#endif
#else
#if CMFLA_Q_SCALED_BY_LOG2
    const float q_prescale_rt = (float)(CMFLA_SCALE_FACTOR) * log2e;
#else
    const float q_prescale_rt = (float)(CMFLA_SCALE_FACTOR);
#endif
#endif

    // Element pitches / offsets of the dense Q/K/V tensors.
#if K_TRANSPOSE_ORDER == 1
    const ulong k_seq_pitch = (ulong)num_kv_heads * head_size;
    const ulong k_head_off = (ulong)hkv * head_size;
#else
    const ulong k_seq_pitch = head_size;
    const ulong k_head_off = (ulong)hkv * kv_total * head_size;
#endif
#if V_TRANSPOSE_ORDER == 1
    const ulong v_seq_pitch = (ulong)num_kv_heads * head_size;
    const ulong v_head_off = (ulong)hkv * head_size;
#else
    const ulong v_seq_pitch = head_size;
    const ulong v_head_off = (ulong)hkv * kv_total * head_size;
#endif
    // Single query token: both orders put head h at h * head_size within the batch chunk.
    const ulong q_off = (ulong)b * num_heads * head_size + (ulong)h * head_size;
    const ulong kv_batch_off = (ulong)b * kv_total * num_kv_heads * head_size;

    __global const half* k_base = key + kv_batch_off + k_head_off + (ulong)kv_start * k_seq_pitch;
    __global const half* v_base = value + kv_batch_off + v_head_off + (ulong)kv_start * v_seq_pitch;

    // Q row pre-scaled in half, shared by all lanes.
    __local half q_sh[CMFLA_HEAD_SIZE];
    const half q_scale_h = (half)q_prescale_rt;
    for (int d = lane; d < head_size; d += 16) {
        q_sh[d] = query[q_off + d] * q_scale_h;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

#if HAS_ATTN_MASK_INPUT
    __global const half* mask_ptr = attn_mask + kv_start;
#endif

    float cur_max = neg_big;
    float cur_sum = 0.0f;
    float rO[CMFLA_HEAD_SIZE / 16];
#pragma unroll
    for (int i = 0; i < CMFLA_HEAD_SIZE / 16; i++) {
        rO[i] = 0.0f;
    }

#if SPARSE_BLOCK_SIZE > 1
    // MASK_BATCH == 1: one block_mask row set shared by every batch (Bm == 1); otherwise dense [B,Hq,...].
    const ulong mask_bh = (MASK_BATCH == 1) ? (ulong)h : (ulong)bh;
    __global const uchar* mask_row = sparse_block_mask + mask_bh * (ulong)num_k_blocks;
#endif

    for (int kv_pos = 0; kv_pos < kv_count; kv_pos += 16) {
#if SPARSE_BLOCK_SIZE > 1
        // Masked block: the chunk adds neither scores nor denominator, so the online-softmax state is left untouched.
        if (!mask_row[(uint)(kv_start + kv_pos) / SPARSE_BLOCK_SIZE]) {
            continue;
        }
#endif
        const int valid = kv_count - kv_pos;

        // Score of key kv_pos+lane: float accumulation of exact half products.
        float St = neg_big;
        if ((int)lane < valid) {
            __global const half* krow = k_base + (ulong)(kv_pos + lane) * k_seq_pitch;
            float acc = 0.0f;
            for (int i = 0; i < head_size / 8; i++) {
                const float8 qf = convert_float8(vload8(i, (__local const half*)q_sh));
                const float8 kf = convert_float8(vload8(i, krow));
                acc = fma(qf.s0, kf.s0, acc);
                acc = fma(qf.s1, kf.s1, acc);
                acc = fma(qf.s2, kf.s2, acc);
                acc = fma(qf.s3, kf.s3, acc);
                acc = fma(qf.s4, kf.s4, acc);
                acc = fma(qf.s5, kf.s5, acc);
                acc = fma(qf.s6, kf.s6, acc);
                acc = fma(qf.s7, kf.s7, acc);
            }
            St = acc;
#if HAS_ATTN_MASK_INPUT
            St = St + (float)mask_ptr[kv_pos + lane] * q_prescale_rt;
#endif
        }

        const float row_max = sub_group_reduce_max(St);
        const float new_max = fmax(cur_max, row_max);

        // P is rounded to half before it is summed and before P*V, like the CM kernel (cm_exp == exp2).
        const half P = ((int)lane < valid) ? (half)native_exp2(St - new_max) : (half)0.0f;
        const float row_sum = sub_group_reduce_add((float)P);
        const float max_comp = native_exp2(cur_max - new_max);
        cur_sum = cur_sum * max_comp + row_sum;
        cur_max = new_max;

        if (kv_pos > 0) {
#pragma unroll
            for (int i = 0; i < CMFLA_HEAD_SIZE / 16; i++) {
                rO[i] = rO[i] * max_comp;
            }
        }

        const float Pf = (float)P;
        for (int j = 0; j < 16; j++) {
            const float Pj = sub_group_broadcast(Pf, j);
            if (j >= valid) {
                break;
            }
            __global const half* vrow = v_base + (ulong)(kv_pos + j) * v_seq_pitch;
#pragma unroll
            for (int i = 0; i < CMFLA_HEAD_SIZE / 16; i++) {
                rO[i] = fma(Pj, (float)vrow[lane + 16 * i], rO[i]);
            }
        }
    }

    if (lane == 0) {
        exp_sums[out_idx] = cur_sum;
        max_logits[out_idx] = cur_max;
    }

    // tmp_out holds the already-normalized partial output; an all-masked partition (cur_sum == 0) yields 0, not NaN.
    const float inv_sum = cur_sum > 0.0f ? 1.0f / cur_sum : 0.0f;
#pragma unroll
    for (int i = 0; i < CMFLA_HEAD_SIZE / 16; i++) {
        tmp_out[out_idx * head_size + lane + 16 * i] = (half)(rO[i] * inv_sum);
    }
}
