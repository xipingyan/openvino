// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// y = x * ALPHA + BETA, followed by ReLU when RELU == 1. T, ALPHA, BETA and RELU are JIT constants provided by
// ExtScaleAddProvider.
// KERNEL_NAME is defined by the GPU plugin. Inputs/outputs are dense; n is the element count.
__kernel void KERNEL_NAME(const __global T* restrict x, __global T* restrict y, uint n) {
    const uint i = get_global_id(0);
    if (i < n) {
        float v = (float)x[i] * (float)(ALPHA) + (float)(BETA);
#if RELU
        v = fmax(v, 0.0f);
#endif
        y[i] = (T)v;
    }
}
