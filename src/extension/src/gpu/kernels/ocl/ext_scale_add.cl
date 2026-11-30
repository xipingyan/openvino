// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// y = x * ALPHA + BETA. T, ALPHA and BETA are JIT constants provided by ExtScaleAddProvider.
// KERNEL_NAME is defined by the GPU plugin. Inputs/outputs are dense; n is the element count.
__kernel void KERNEL_NAME(const __global T* restrict x, __global T* restrict y, uint n) {
    const uint i = get_global_id(0);
    if (i < n) {
        y[i] = (T)((float)x[i] * (float)(ALPHA) + (float)(BETA));
    }
}
