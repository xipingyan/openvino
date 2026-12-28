// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// Ring-window masking shared by DraftBlockMask's pool and score_softmax kernels.
//
// valid_slots lives in device memory and the ring length is a runtime scalar (the ring dimension may be dynamic).
// The value is clamped to [0, NUM_SLOTS]. An i64 value (VALID_SLOTS_I64) is read as two little-endian i32 words.
// The including kernel provides NUM_SLOTS and VALID_SLOTS_I64.

// valid_slots as a plain scalar, clamped to [0, NUM_SLOTS].
inline int dbm_valid_slots(const __global int* ptr) {
    int v = ptr[0];
#if VALID_SLOTS_I64
    const int hi = ptr[1];
    if (hi < 0) {
        v = 0;
    } else if (hi > 0 || v < 0) {
        // Also an i64 in [2^31, 2^32): its low word alone is a negative i32.
        v = NUM_SLOTS;
    }
#endif
    return clamp(v, 0, (int)NUM_SLOTS);
}

// Number of leading ring windows holding real history.
inline int dbm_valid_k_windows(const __global int* valid_slots, int num_k_windows_cache) {
    return dbm_valid_slots(valid_slots) * (num_k_windows_cache / (int)NUM_SLOTS);
}
