// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// OpenCL C port of ../cm/draft_block_mask_topk_mask.cm: global top-k over the spatial_windows*num_k_windows slice of
// one (head, Q temporal group), via an 8-pass 4-bit MSD radix-select on the float bit pattern (softmax outputs are
// non-negative, so the bit pattern order equals the value order). Keeps elements strictly greater than the
// (topk+1)-th largest value.
//
// JIT constants: NUM_HEADS, TOPK_LOCAL_SIZE.
// GWS {NUM_HEADS, num_groups, TOPK_LOCAL_SIZE}, LWS {1,1,TOPK_LOCAL_SIZE}: one work-group per (head = group id 0,
// temporal group = group id 1); its work items split the slice strided and reduce an SLM histogram each pass.

__kernel void KERNEL_NAME(__global const float* probs,  // [NUM_HEADS, num_q_windows, num_k_windows]
                          __global uchar* mask_out,     // [1, NUM_HEADS, num_q_windows, num_k_windows]
                          int num_q_windows,
                          int num_k_windows,
                          int spatial_windows,
                          int topk) {
    const uint LOCAL_SIZE = TOPK_LOCAL_SIZE;
    const uint NUM_BUCKETS = 16;
    const uint h = (uint)get_group_id(0);
    const uint g = (uint)get_group_id(1);
    const uint lid = (uint)get_local_id(2);

    // Bucket-major histogram (bucket * LOCAL_SIZE + lane): each lane owns an exclusive column.
    __local int hist[16 * TOPK_LOCAL_SIZE];
    __local uint prefix_sh;
    __local int rank_sh;

    const uint n = (uint)spatial_windows * (uint)num_k_windows;
    const ulong base_off = ((ulong)h * num_q_windows + (ulong)g * spatial_windows) * (ulong)num_k_windows;

    int apply_topk = topk;
    if (apply_topk > (int)n - 1) {
        apply_topk = (int)n - 1;
    }
    if (apply_topk < 0) {
        apply_topk = 0;
    }

    __global const uint* probs_bits = (__global const uint*)probs;

    if (lid == 0) {
        prefix_sh = 0;
        // 1-indexed order statistic: smallest threshold with count(x > threshold) <= apply_topk.
        rank_sh = apply_topk + 1;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int pass = 0; pass < 8; pass++) {
        const int shift = 28 - pass * 4;

        const uint prefix = prefix_sh;
        const int remaining_rank = rank_sh;
        // Pass 0 (shift + 4 == 32): nothing decided yet, so the mask is 0.
        const uint prefix_mask = (shift + 4 >= 32) ? 0u : ~((1u << (shift + 4)) - 1u);
        const uint prefix_bits = prefix & prefix_mask;

        for (uint b = 0; b < NUM_BUCKETS; b++) {
            hist[b * LOCAL_SIZE + lid] = 0;
        }
        for (uint i = lid; i < n; i += LOCAL_SIZE) {
            const uint v = probs_bits[base_off + i];
            if ((v & prefix_mask) == prefix_bits) {
                const uint b = (v >> shift) & 0xFu;
                hist[b * LOCAL_SIZE + lid] += 1;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (lid == 0) {
            int total_hist[16];
            for (int b = 0; b < (int)NUM_BUCKETS; b++) {
                int s = 0;
                for (uint k = 0; k < LOCAL_SIZE; k++) {
                    s += hist[b * LOCAL_SIZE + k];
                }
                total_hist[b] = s;
            }
            // Walk buckets 15..0: the first whose cumulative count reaches the rank holds the sought element.
            int cum_greater = 0;
            int chosen = 0;
            for (int b = (int)NUM_BUCKETS - 1; b >= 0; b--) {
                const int cnt = total_hist[b];
                if (remaining_rank <= cum_greater + cnt) {
                    chosen = b;
                    break;
                }
                cum_greater += cnt;
            }
            prefix_sh = prefix | ((uint)chosen << shift);
            rank_sh = remaining_rank - cum_greater;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    const uint threshold_bits = prefix_sh;
    for (uint i = lid; i < n; i += LOCAL_SIZE) {
        mask_out[base_off + i] = (probs_bits[base_off + i] > threshold_bits) ? 1 : 0;
    }
}
