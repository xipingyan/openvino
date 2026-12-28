// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// OpenCL C port of ../cm/block_sparse_attention_decode_finalization.cm: log-sum-exp merge of the split-KV partitions
// of block_sparse_attention_decode.cl into the final [B,Hq,1,D] output.
//
// GWS {16, B*Hq, 1}, LWS {16,1,1}: one subgroup per (batch, head); lanes stride over CMFLA_HEAD_SIZE, serial over
// partitions.
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void KERNEL_NAME(__global const float* exp_sums,    // [B,Hq,1,num_partitions]
                          __global const float* max_logits,  // [B,Hq,1,num_partitions]
                          __global const half* tmp_out,      // [B,Hq,1,num_partitions,D]
                          __global half* output,             // [B,Hq,1,D]
                          int num_partitions) {
    const int head_size = CMFLA_HEAD_SIZE;
    const uint lane = (uint)get_sub_group_local_id();
    const ulong bh = get_group_id(1);

    const ulong base = bh * (ulong)num_partitions;
    float global_max = max_logits[base];
    for (int p = 1; p < num_partitions; p++) {
        global_max = fmax(global_max, max_logits[base + p]);
    }

    // exp is exp2: max_logits live in the log2e-prescaled domain of the decode kernel.
    float total = 0.0f;
    for (int p = 0; p < num_partitions; p++) {
        total += native_exp2(max_logits[base + p] - global_max) * exp_sums[base + p];
    }

    // All partitions masked: output 0 instead of NaN.
    const float inv_total = total > 0.0f ? 1.0f / total : 0.0f;

    float acc[(CMFLA_HEAD_SIZE + 15) / 16];
#pragma unroll
    for (int i = 0; i < (CMFLA_HEAD_SIZE + 15) / 16; i++) {
        acc[i] = 0.0f;
    }
    for (int p = 0; p < num_partitions; p++) {
        const float w = native_exp2(max_logits[base + p] - global_max) * exp_sums[base + p] * inv_total;
        __global const half* chunk = tmp_out + (base + p) * head_size;
#pragma unroll
        for (int i = 0; i < (CMFLA_HEAD_SIZE + 15) / 16; i++) {
            const int d = lane + 16 * i;
            if (d < head_size) {
                const float t = (float)chunk[d] * w;
                acc[i] = acc[i] + t;
            }
        }
    }

#pragma unroll
    for (int i = 0; i < (CMFLA_HEAD_SIZE + 15) / 16; i++) {
        const int d = lane + 16 * i;
        if (d < head_size) {
            output[bh * head_size + d] = (half)(acc[i] * 1.0f);
        }
    }
}
