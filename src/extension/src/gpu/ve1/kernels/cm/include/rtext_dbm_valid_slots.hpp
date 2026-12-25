// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// Ring-window masking shared by DraftBlockMask's pool and score_softmax kernels.
//
// The number of ring windows holding real history is a runtime value that lives in device memory: the ring length of the
// node may be dynamic, so the host cannot bake the valid count into a JIT define (the stages of a dynamic node are built
// once and reused for every later shape). `NUM_SLOTS` is the (static) attribute of the op, `num_k_windows_cache` the ring
// length passed as a dispatch scalar, `VALID_SLOTS_I64` the element width of the valid_slots tensor. An i64 value is read
// as two little-endian i32 words: a kernel buffer only has to be 32-bit aligned, so it is never read as an i64 vector.
//
// valid_slots is clamped to [0, NUM_SLOTS] on the device: a negative value masks the whole ring, a value beyond the slot
// count keeps all of it. A caller defines NUM_SLOTS and VALID_SLOTS_I64 and sets HAS_VALID_SLOTS to 1 *before* including
// this header. Only valid_slots is a device pointer (an ATTR svmptr_t kernel argument); the ring length is a scalar kernel
// parameter, so it is passed and used by value.
//
// Both helpers are one CM inline function group: CM resolves a call against the overloads declared in the same
// source, so all of them are defined here for every kernel that includes this header (an unused one is folded away).
#ifndef HAS_VALID_SLOTS
#define HAS_VALID_SLOTS 0
#endif

#if HAS_VALID_SLOTS
// valid_slots as a plain scalar, clamped to [0, NUM_SLOTS].
inline int dbm_valid_slots(int* ptr) {
    int v = cm_ptr_load<int, 1>(ptr, 0)[0];
#if VALID_SLOTS_I64
    int hi = cm_ptr_load<int, 1>(ptr, (uint)sizeof(int))[0];
    if (hi < 0)
        v = 0;
    else if (hi > 0)
        v = NUM_SLOTS;
#endif
    if (v < 0)
        v = 0;
    if (v > NUM_SLOTS)
        v = NUM_SLOTS;
    return v;
}

// Number of leading ring windows holding real history: the clamped slot count times the windows of one slot.
inline int dbm_valid_k_windows(int* valid_slots, int num_k_windows_cache) {
    return dbm_valid_slots(valid_slots) * (num_k_windows_cache / (int)NUM_SLOTS);
}
#endif
