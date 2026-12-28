// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// OpenCL C core of the block-sparse attention prefill kernels (single and dual source).
//
// Work split: work-groups of 256 queries, subgroups of 16 queries (one query per work item). A subgroup skips the KV
// blocks its query block masks; KV staged through SLM is loaded when a query block of the work-group needs it.
//
// Per subgroup, a step of 16 keys computes the scores S[kv][q] = K[kv] . Q[q] with lane = query, so the online softmax
// is lane local, then accumulates P * V.
//   USE_XMX=1  DPAS (intel_sub_group_f16_f16_matrix_mad_k16), the CM data flow: S = K * Q^T (A = 8 K rows, B = the
//              lane's own Q row), P transposed through a 512 byte SLM tile of the subgroup, O = P * V (A = 8 P rows,
//              B = V in VNNI pairs, lane = channel). f16 sources are read straight from global memory (2D block
//              loads, V with the VNNI transform); an int8 cache is dequantized once per work-group into SLM.
//   USE_XMX=0  portable: scalar FMAs, every source staged through SLM, O^T accumulated with lane = query.
// KV staged through SLM goes in chunks of KV_CHUNK tokens, double buffered with one barrier per chunk.
//
// Numerics follow the CM kernels: Q pre-scaled in half by scale * log2(e), scores and the running max / sum in float,
// exp2, P rounded to half for P*V, float accumulation, the output scaled by the reciprocal of the sum.

#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#if USE_XMX
#    pragma OPENCL EXTENSION cl_intel_subgroup_matrix_multiply_accumulate : enable
#    pragma OPENCL EXTENSION cl_intel_subgroup_2d_block_io : enable
#endif

#define BSA_SIMD 16
#define HS CMFLA_HEAD_SIZE
#define KV_CHUNK 32
#define BSA_STEPS (KV_CHUNK / BSA_SIMD)
#define BSA_LOG2E 1.4426950408889634f
#define BSA_MASKED (-3.4e38f)
#define BSA_MAX_INIT (-3.0e38f)
// Rows ahead of the current step prefetched by the XMX global path.
#ifndef BSA_PREFETCH
#    define BSA_PREFETCH 16
#endif
// Output accumulators per work item (float8 each).
// SLM P tile of a subgroup (XMX): [16 queries][16 keys] half.
#define BSA_P_TILE (BSA_SIMD * BSA_SIMD)
#define BSA_O_TILES (HS / 8)

#if HS % 16 != 0
#    error "OCL block sparse attention requires CMFLA_HEAD_SIZE % 16 == 0"
#endif
#if USE_XMX && HS % 32 != 0
#    error "OCL XMX block sparse attention requires CMFLA_HEAD_SIZE % 32 == 0 (2D block reads of 32 channels)"
#endif
#if SPARSE_BLOCK_SIZE != 128 && SPARSE_BLOCK_SIZE != 256
#    error "OCL block sparse attention requires SPARSE_BLOCK_SIZE 128 or 256"
#endif
#if !HAS_SCALE_INPUT
#    error "OCL block sparse attention requires the runtime scale (HAS_SCALE_INPUT=1)"
#endif

// A work-group covers 256 queries (16 subgroups), i.e. one or two query blocks of the block mask.
#define BSA_WG 256
#define BSA_NSG (BSA_WG / BSA_SIMD)
// SLM chunk, per buffer: K [HS/16][KV_CHUNK][16] (token rows of 16 channels: a DPAS A tile is 8 consecutive rows) and
// V, XMX: [HS/16][KV_CHUNK/2][16][2] (VNNI pairs of keys: the B operand of 16 keys is one block read), portable:
// [KV_CHUNK/16][HS/8][8][16].
#define BSA_TILE (KV_CHUNK * HS)

// Block mask rows ([num_k_blocks] bytes, non-zero = keep) of the subgroup's query block (own, null when it has no
// query) and of the query blocks of the work-group (lo, and hi when SPARSE_BLOCK_SIZE == 128 and it exists).
typedef struct {
    const __global uchar* own;
    const __global uchar* lo;
    const __global uchar* hi;
} bsa_mask;

inline bsa_mask bsa_make_mask(const __global uchar* head_mask, int num_k_blocks, int num_q_blocks, int q_wg0, int q_sg0) {
    bsa_mask r;
    const int qb_sg = q_sg0 / SPARSE_BLOCK_SIZE;
    const int qb_wg = q_wg0 / SPARSE_BLOCK_SIZE;
    r.own = qb_sg < num_q_blocks ? head_mask + (size_t)qb_sg * num_k_blocks : 0;
    r.lo = head_mask + (size_t)qb_wg * num_k_blocks;
    r.hi = BSA_WG > SPARSE_BLOCK_SIZE && qb_wg + 1 < num_q_blocks ? r.lo + num_k_blocks : 0;
    return r;
}

inline int bsa_wg_needs(bsa_mask mk, int blk) {
    return mk.lo[blk] || (mk.hi && mk.hi[blk]);
}

inline int bsa_sg_needs(bsa_mask mk, int blk) {
    return mk.own && mk.own[blk];
}

// 8 channels [dc * 8, dc * 8 + 8) of token `tok` of the chunk into the V layout.
// Offset (halves) of V[tok][ch] of the chunk in the SLM layout.
inline uint bsa_v_off(uint tok, uint ch) {
#if USE_XMX
    return (((ch / 16) * (KV_CHUNK / 2) + tok / 2) * 16 + ch % 16) * 2 + tok % 2;
#else
    return ((tok / 16) * (HS / 8) + ch / 8) * 128 + (ch % 8) * 16 + tok % 16;
#endif
}

inline void bsa_store_v8(__local half* vs, uint tok, uint dc, half8 x) {
    const half v[8] = {x.s0, x.s1, x.s2, x.s3, x.s4, x.s5, x.s6, x.s7};
    __attribute__((opencl_unroll_hint)) for (int i = 0; i < 8; i++) {
        vs[bsa_v_off(tok, dc * 8 + i)] = v[i];
    }
}

// fp16 chunk: tokens [pos, pos + KV_CHUNK) of a [tokens, pitch] source, zero beyond stop.
inline void bsa_load_chunk_f16(const __global half* k,
                               const __global half* v,
                               uint pitch,
                               int pos,
                               int stop,
                               __local half* ks,
                               __local half* vs) {
    const uint lid = get_local_id(2);
    for (uint u = lid; u < KV_CHUNK * (HS / 16); u += BSA_WG) {
        const uint tok = u / (HS / 16);
        const uint kc = u % (HS / 16);
        half16 x = (half16)(0);
        if (pos + (int)tok < stop) {
            x = vload16(0, k + (size_t)(pos + tok) * pitch + kc * 16);
        }
        vstore16(x, 0, ks + (kc * KV_CHUNK + tok) * 16);
    }
    for (uint u = lid; u < KV_CHUNK * (HS / 8); u += BSA_WG) {
        const uint tok = u / (HS / 8);
        const uint dc = u % (HS / 8);
        half8 x = (half8)(0);
        if (pos + (int)tok < stop) {
            x = vload8(0, v + (size_t)(pos + tok) * pitch + dc * 8);
        }
        bsa_store_v8(vs, tok, dc, x);
    }
}

// int8 dequantization of the CM kernels: (raw - zp) in half, then * scale in half.
inline half bsa_dequant(uchar raw, half scale, half zp) {
    half t = convert_half(raw) - zp;
    return t * scale;
}

// int8 chunk (region A [tokens, pitch] bytes). K meta: by channel (k_by_channel) [Lk/16][HS] or by token [Lk];
// V meta: by token. A meta entry is a (scale, zp) half pair.
inline void bsa_load_chunk_u8(const __global uchar* k,
                              const __global uchar* v,
                              const __global half* k_meta,
                              const __global half* v_meta,
                              int k_by_channel,
                              uint pitch,
                              int pos,
                              int stop,
                              __local half* ks,
                              __local half* vs) {
    const uint lid = get_local_id(2);
    for (uint u = lid; u < KV_CHUNK * (HS / 16); u += BSA_WG) {
        const uint tok = u / (HS / 16);
        const uint kc = u % (HS / 16);
        half x[16];
        const int t = pos + (int)tok;
        if (t < stop) {
            const uchar16 raw = vload16(0, k + (size_t)t * pitch + kc * 16);
            const uchar r[16] = {raw.s0, raw.s1, raw.s2, raw.s3, raw.s4, raw.s5, raw.s6, raw.s7,
                                 raw.s8, raw.s9, raw.sa, raw.sb, raw.sc, raw.sd, raw.se, raw.sf};
            if (k_by_channel) {
                const __global half* m = k_meta + ((size_t)(t / 16) * HS + kc * 16) * 2;
                __attribute__((opencl_unroll_hint)) for (int i = 0; i < 16; i++) {
                    x[i] = bsa_dequant(r[i], m[2 * i], m[2 * i + 1]);
                }
            } else {
                const half s = k_meta[2 * t];
                const half z = k_meta[2 * t + 1];
                __attribute__((opencl_unroll_hint)) for (int i = 0; i < 16; i++) {
                    x[i] = bsa_dequant(r[i], s, z);
                }
            }
        } else {
            __attribute__((opencl_unroll_hint)) for (int i = 0; i < 16; i++) {
                x[i] = 0;
            }
        }
        __local half* dst = ks + (kc * KV_CHUNK + tok) * 16;
        __attribute__((opencl_unroll_hint)) for (int i = 0; i < 16; i++) {
            dst[i] = x[i];
        }
    }
    for (uint u = lid; u < KV_CHUNK * (HS / 8); u += BSA_WG) {
        const uint tok = u / (HS / 8);
        const uint dc = u % (HS / 8);
        half8 x = (half8)(0);
        const int t = pos + (int)tok;
        if (t < stop) {
            const uchar8 raw = vload8(0, v + (size_t)t * pitch + dc * 8);
            const half s = v_meta[2 * t];
            const half z = v_meta[2 * t + 1];
            x = (half8)(bsa_dequant(raw.s0, s, z),
                        bsa_dequant(raw.s1, s, z),
                        bsa_dequant(raw.s2, s, z),
                        bsa_dequant(raw.s3, s, z),
                        bsa_dequant(raw.s4, s, z),
                        bsa_dequant(raw.s5, s, z),
                        bsa_dequant(raw.s6, s, z),
                        bsa_dequant(raw.s7, s, z));
        }
        bsa_store_v8(vs, tok, dc, x);
    }
}

#if USE_XMX && (HS == 32 || HS == 64 || HS == 128 || HS == 256)
// Two-phase int8 chunk load: bsa_u8_fetch() reads the raw bytes and the (scale, zp) pairs of the next chunk into
// registers before the current chunk is computed, bsa_u8_commit() dequantizes them into SLM afterwards, so the global
// latency hides behind the DPAS work. Subgroup sg handles the tokens [sg * BSA_TPS, sg * BSA_TPS + BSA_TPS) of the
// chunk, lane i the channels i, 16 + i, ...: every access is a subgroup block read / write.
#    define BSA_U8_TWO_PHASE 1
#    if HS == 32
#        define BSA_KC 2
#    elif HS == 64
#        define BSA_KC 4
#    elif HS == 128
#        define BSA_KC 8
#    else
#        define BSA_KC 16
#    endif
#    define BSA_TPS (KV_CHUNK / BSA_NSG)
#    define BSA_CAT_(a, b) a##b
#    define BSA_CAT(a, b) BSA_CAT_(a, b)
#    define BSA_UCV BSA_CAT(uchar, BSA_KC)
#    define BSA_READ_UC(p) BSA_CAT(intel_sub_group_block_read_uc, BSA_KC)(p)
#    if BSA_KC == 16
#        define BSA_READ_UI(p) ((uint16)(intel_sub_group_block_read8(p), intel_sub_group_block_read8((p) + 128)))
#    else
#        define BSA_READ_UI(p) BSA_CAT(intel_sub_group_block_read, BSA_KC)(p)
#    endif
#    if KV_CHUNK % BSA_NSG != 0 || 16 % BSA_TPS != 0 || BSA_TPS % 2 != 0
#        error "the int8 chunk must split into whole key pairs per subgroup within a 16 token group"
#    endif

typedef struct {
    BSA_UCV k[BSA_TPS];
    BSA_UCV v[BSA_TPS];
    BSA_CAT(uint, BSA_KC) k_meta;  // BY_CHANNEL: the pair of channel kc * 16 + lane in component kc
    uint k_tok_meta[BSA_TPS];      // BY_TOKEN
    uint v_meta[BSA_TPS];
} bsa_u8_raw;

inline void bsa_u8_fetch(const __global uchar* k,
                         const __global uchar* v,
                         const __global half* k_meta,
                         const __global half* v_meta,
                         int k_by_channel,
                         uint pitch,
                         int pos,
                         int stop,
                         bsa_u8_raw* r) {
    const int t0 = pos + (int)get_sub_group_id() * BSA_TPS;
    __attribute__((opencl_unroll_hint)) for (int i = 0; i < BSA_TPS; i++) {
        const int t = t0 + i;
        r->k[i] = (BSA_UCV)(0);
        r->v[i] = (BSA_UCV)(0);
        r->k_tok_meta[i] = 0;
        r->v_meta[i] = 0;
        if (t < stop) {
            r->k[i] = BSA_READ_UC(k + (size_t)t * pitch);
            r->v[i] = BSA_READ_UC(v + (size_t)t * pitch);
            r->v_meta[i] = ((const __global uint*)v_meta)[t];
            if (!k_by_channel) {
                r->k_tok_meta[i] = ((const __global uint*)k_meta)[t];
            }
        }
    }
    r->k_meta = 0;
    if (k_by_channel && t0 < stop) {
        r->k_meta = BSA_READ_UI((const __global uint*)k_meta + (size_t)(t0 / 16) * HS);
    }
}

inline void bsa_u8_commit(const bsa_u8_raw* r, int k_by_channel, __local half* ks, __local half* vs) {
    const uint tok0 = get_sub_group_id() * BSA_TPS;
    __attribute__((opencl_unroll_hint)) for (int i = 0; i < BSA_TPS; i += 2) {
        const half2 vm0 = as_half2(r->v_meta[i]);
        const half2 vm1 = as_half2(r->v_meta[i + 1]);
        __attribute__((opencl_unroll_hint)) for (int kc = 0; kc < BSA_KC; kc++) {
            __attribute__((opencl_unroll_hint)) for (int t = 0; t < 2; t++) {
                const half2 km = k_by_channel ? as_half2(r->k_meta[kc]) : as_half2(r->k_tok_meta[i + t]);
                const half kx = bsa_dequant(r->k[i + t][kc], km.s0, km.s1);
                intel_sub_group_block_write_us((__local ushort*)ks + (kc * KV_CHUNK + tok0 + i + t) * 16, as_ushort(kx));
            }
            // The VNNI pair of the two keys of channel kc * 16 + lane.
            const half2 vx = (half2)(bsa_dequant(r->v[i][kc], vm0.s0, vm0.s1), bsa_dequant(r->v[i + 1][kc], vm1.s0, vm1.s1));
            intel_sub_group_block_write((__local uint*)vs + (kc * (KV_CHUNK / 2) + (tok0 + i) / 2) * 16, as_uint(vx));
        }
    }
}
#endif

// Q chunks of 16 channels of the lane's query; XMX: packed in pairs, the DPAS B operand.
#if USE_XMX
typedef int8 bsa_q_t;
#else
typedef half16 bsa_q_t;
#endif

// Q row of this lane (query q < q_len, else zero), pre-scaled in half.
inline void bsa_load_q(const __global half* q_row, int valid, float prescale, bsa_q_t* qv) {
    const half qs = (half)prescale;
    __attribute__((opencl_unroll_hint)) for (int kc = 0; kc < HS / 16; kc++) {
        half16 x = (half16)(0);
        if (valid) {
            x = vload16(kc, q_row);
        }
#if USE_XMX
        qv[kc] = as_int8(x * qs);
#else
        qv[kc] = x * qs;
#endif
    }
}

// Mask limit of the 16 keys at kv0 for a lane: `stop - kv0` real keys, and with `causal` key kv0 + i <= q_abs.
inline int bsa_limit(int kv0, int stop, int causal, int q_abs) {
    const int valid = stop - kv0;
    return causal ? min(valid, q_abs - kv0 + 1) : valid;
}

// Online-softmax update of 16 scores (lane = query): keys i >= limit are masked. Returns P (half) and the factor
// rescaling the previous accumulators.
inline float bsa_softmax(float8 s0, float8 s1, int limit, float* m, float* l, half* p) {
    float sc[16] = {s0.s0, s0.s1, s0.s2, s0.s3, s0.s4, s0.s5, s0.s6, s0.s7,
                    s1.s0, s1.s1, s1.s2, s1.s3, s1.s4, s1.s5, s1.s6, s1.s7};
    float tile_max = BSA_MASKED;
    // Masking only for a partial (tail / causal) step: a full one skips the 32 compares and selects.
    if (limit < 16) {
        __attribute__((opencl_unroll_hint)) for (int i = 0; i < 16; i++) {
            sc[i] = i < limit ? sc[i] : BSA_MASKED;
        }
    }
    __attribute__((opencl_unroll_hint)) for (int i = 0; i < 16; i++) {
        tile_max = fmax(tile_max, sc[i]);
    }
    const float new_max = fmax(*m, tile_max);
    float row_sum = 0.0f;
    __attribute__((opencl_unroll_hint)) for (int i = 0; i < 16; i++) {
        const float e = native_exp2(sc[i] - new_max);
        row_sum += e;
        p[i] = convert_half(e);
    }
    const float max_comp = native_exp2(*m - new_max);
    *l = *l * max_comp + row_sum;
    *m = new_max;
    return max_comp;
}

#if USE_XMX
// ---- XMX: o[2 c + h] holds channels [16 c, 16 c + 16) (lane) of the queries 8 h + r (component r). ----

// Per-query value of a lane-indexed scalar, as the rows of query half h.
inline float8 bsa_rows(float x, int h) {
    return (float8)(sub_group_broadcast(x, 8 * h + 0),
                    sub_group_broadcast(x, 8 * h + 1),
                    sub_group_broadcast(x, 8 * h + 2),
                    sub_group_broadcast(x, 8 * h + 3),
                    sub_group_broadcast(x, 8 * h + 4),
                    sub_group_broadcast(x, 8 * h + 5),
                    sub_group_broadcast(x, 8 * h + 6),
                    sub_group_broadcast(x, 8 * h + 7));
}

// Softmax of the scores, rescale of O, and P transposed through the SLM tile `pt` of the subgroup into the A operands
// (rows = queries, lane = key) of the two query halves.
inline void bsa_softmax_xmx(float8 s0,
                            float8 s1,
                            int limit,
                            float8* o,
                            float* m,
                            float* l,
                            __local half* pt,
                            short8* pa0,
                            short8* pa1) {
    half p[16];
    const float max_comp = bsa_softmax(s0, s1, limit, m, l, p);
    const float8 mc0 = bsa_rows(max_comp, 0);
    const float8 mc1 = bsa_rows(max_comp, 1);
    __attribute__((opencl_unroll_hint)) for (int c = 0; c < HS / 16; c++) {
        o[2 * c] *= mc0;
        o[2 * c + 1] *= mc1;
    }
    sub_group_barrier(CLK_LOCAL_MEM_FENCE);
    vstore16((half16)(p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9], p[10], p[11], p[12], p[13], p[14], p[15]),
             get_sub_group_local_id(),
             pt);
    sub_group_barrier(CLK_LOCAL_MEM_FENCE);
    *pa0 = as_short8(intel_sub_group_block_read_us8((const __local ushort*)pt));
    *pa1 = as_short8(intel_sub_group_block_read_us8((const __local ushort*)pt + 8 * BSA_SIMD));
}

// One step of 16 keys starting at row `kvl` of the SLM chunk; keys i >= limit are masked.
inline void bsa_step(const __local half* ks,
                     const __local half* vs,
                     uint kvl,
                     int limit,
                     const bsa_q_t* qv,
                     float8* o,
                     float* m,
                     float* l,
                     __local half* pt) {
    float8 s0 = (float8)(0.0f);
    float8 s1 = (float8)(0.0f);
    __attribute__((opencl_unroll_hint)) for (int kc = 0; kc < HS / 16; kc++) {
        const __local ushort* kr = (const __local ushort*)ks + (kc * KV_CHUNK + kvl) * 16;
        s0 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(intel_sub_group_block_read_us8(kr)), qv[kc], s0);
        s1 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(intel_sub_group_block_read_us8(kr + 8 * 16)), qv[kc], s1);
    }
    short8 pa0, pa1;
    bsa_softmax_xmx(s0, s1, limit, o, m, l, pt, &pa0, &pa1);
    __attribute__((opencl_unroll_hint)) for (int c = 0; c < HS / 16; c++) {
        const int8 vb = as_int8(intel_sub_group_block_read8((const __local uint*)vs + (c * (KV_CHUNK / 2) + kvl / 2) * 16));
        o[2 * c] = intel_sub_group_f16_f16_matrix_mad_k16(pa0, vb, o[2 * c]);
        o[2 * c + 1] = intel_sub_group_f16_f16_matrix_mad_k16(pa1, vb, o[2 * c + 1]);
    }
}

// 2D block surface of an f16 [rows, pitch] source: the base must be 64-byte aligned, so it is rounded down and the
// remainder becomes an x offset (bytes).
typedef struct {
    const __global uchar* base;
    int off;
} bsa_surface;

inline bsa_surface bsa_make_surface(const __global half* p) {
    bsa_surface s;
    s.off = (int)((ulong)p & 63);
    s.base = (const __global uchar*)p - s.off;
    return s;
}

// x coordinate that IGC cannot hoist out of the step loop: it creates the address payload of a surface once and
// keeps the x of the first read when it is loop invariant, while later reads of the same surface change it, so from
// the second iteration on that read would use a stale x. (kv0 + stop) >> 31 is 0 (both < 2^30) but loop variant and
// not provable by the compiler.
inline int bsa_x(int x, int kv0, int stop) {
    return x + ((kv0 + stop) >> 31);
}

// One step of 16 keys at row kv0 of an f16 [stop, pitch] source read straight from global memory with 2D block loads
// (rows beyond stop read as zero): K rows as the A tiles of S, V with the VNNI transform as the B operands of P * V.
inline void bsa_step_global(bsa_surface k,
                            bsa_surface v,
                            int stop,
                            int pitch_bytes,
                            int kv0,
                            int limit,
                            const bsa_q_t* qv,
                            float8* o,
                            float* m,
                            float* l,
                            __local half* pt) {
    {
        // The subgroups of the work-group share the next step: each prefetches one 32-channel slice of K or V.
        const uint slice = get_sub_group_id() % (HS / 16);
        const bsa_surface src = slice < HS / 32 ? k : v;
        const uint c2 = slice % (HS / 32);
        intel_sub_group_2d_block_prefetch_16b_16r16x2c((__global void*)(src.base + c2 * 64),
                                                       HS * 2 + src.off - c2 * 64,
                                                       stop,
                                                       pitch_bytes,
                                                       (int2)(src.off / 2, kv0 + BSA_PREFETCH));
    }
    float8 s0 = (float8)(0.0f);
    float8 s1 = (float8)(0.0f);
    __attribute__((opencl_unroll_hint)) for (int kc = 0; kc < HS / 16; kc += 2) {
        ushort kt[32];
        intel_sub_group_2d_block_read_16b_16r16x2c((__global void*)k.base,
                                                   HS * 2 + k.off,
                                                   stop,
                                                   pitch_bytes,
                                                   (int2)(bsa_x(k.off / 2 + kc * 16, kv0, stop), kv0),
                                                   kt);
        s0 = intel_sub_group_f16_f16_matrix_mad_k16(
            (short8)(kt[0], kt[1], kt[2], kt[3], kt[4], kt[5], kt[6], kt[7]), qv[kc], s0);
        s1 = intel_sub_group_f16_f16_matrix_mad_k16(
            (short8)(kt[8], kt[9], kt[10], kt[11], kt[12], kt[13], kt[14], kt[15]), qv[kc], s1);
        s0 = intel_sub_group_f16_f16_matrix_mad_k16(
            (short8)(kt[16], kt[17], kt[18], kt[19], kt[20], kt[21], kt[22], kt[23]), qv[kc + 1], s0);
        s1 = intel_sub_group_f16_f16_matrix_mad_k16(
            (short8)(kt[24], kt[25], kt[26], kt[27], kt[28], kt[29], kt[30], kt[31]), qv[kc + 1], s1);
    }
    short8 pa0, pa1;
    bsa_softmax_xmx(s0, s1, limit, o, m, l, pt, &pa0, &pa1);
    __attribute__((opencl_unroll_hint)) for (int c = 0; c < HS / 16; c += 2) {
        uint vb[16];
        intel_sub_group_2d_block_read_transform_16b_16r16x2c((__global void*)v.base,
                                                             HS * 2 + v.off,
                                                             stop,
                                                             pitch_bytes,
                                                             (int2)(bsa_x(v.off / 2 + c * 16, kv0, stop), kv0),
                                                             vb);
        const int8 v0 = as_int8((uint8)(vb[0], vb[1], vb[2], vb[3], vb[4], vb[5], vb[6], vb[7]));
        const int8 v1 = as_int8((uint8)(vb[8], vb[9], vb[10], vb[11], vb[12], vb[13], vb[14], vb[15]));
        o[2 * c] = intel_sub_group_f16_f16_matrix_mad_k16(pa0, v0, o[2 * c]);
        o[2 * c + 1] = intel_sub_group_f16_f16_matrix_mad_k16(pa1, v0, o[2 * c + 1]);
        o[2 * c + 2] = intel_sub_group_f16_f16_matrix_mad_k16(pa0, v1, o[2 * c + 2]);
        o[2 * c + 3] = intel_sub_group_f16_f16_matrix_mad_k16(pa1, v1, o[2 * c + 3]);
    }
}

// Output rows of the subgroup's queries [q0, q0 + nvalid): o_q0 is the row of q0, rows are row_pitch halves apart.
inline void bsa_store_o(__global half* o_q0, uint row_pitch, int nvalid, const float8* o, float l) {
    const uint lane = get_sub_group_local_id();
    const float inv = l == 0.0f ? 0.0f : native_recip(l);
    __attribute__((opencl_unroll_hint)) for (int h = 0; h < 2; h++) {
        const float8 iv = bsa_rows(inv, h);
        __attribute__((opencl_unroll_hint)) for (int c = 0; c < HS / 16; c++) {
            const float8 x = o[2 * c + h] * iv;
            __attribute__((opencl_unroll_hint)) for (int r = 0; r < 8; r++) {
                if (8 * h + r < nvalid) {
                    o_q0[(size_t)(8 * h + r) * row_pitch + c * 16 + lane] = convert_half(x[r]);
                }
            }
        }
    }
}

#else
// ---- portable: o[j] holds channels [8 j, 8 j + 8) (component) of the lane's query. ----

inline void bsa_step(const __local half* ks,
                     const __local half* vs,
                     uint kvl,
                     int limit,
                     const bsa_q_t* qv,
                     float8* o,
                     float* m,
                     float* l,
                     __local half* pt) {
    float s[16];
    __attribute__((opencl_unroll_hint)) for (int i = 0; i < 16; i++) {
        float acc = 0.0f;
        for (int kc = 0; kc < HS / 16; kc++) {
            const float16 kf = convert_float16(vload16(0, ks + (kc * KV_CHUNK + kvl + i) * 16));
            const float16 qf = convert_float16(qv[kc]);
            const float16 p = qf * kf;
            acc += p.s0 + p.s1 + p.s2 + p.s3 + p.s4 + p.s5 + p.s6 + p.s7 + p.s8 + p.s9 + p.sa + p.sb + p.sc + p.sd +
                   p.se + p.sf;
        }
        s[i] = acc;
    }
    half p[16];
    const float max_comp = bsa_softmax((float8)(s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]),
                                       (float8)(s[8], s[9], s[10], s[11], s[12], s[13], s[14], s[15]),
                                       limit,
                                       m,
                                       l,
                                       p);
    __attribute__((opencl_unroll_hint)) for (int j = 0; j < HS / 8; j++) {
        o[j] *= max_comp;
    }
    for (int i = 0; i < 16; i++) {
        const float pf = convert_float(p[i]);
        __attribute__((opencl_unroll_hint)) for (int j = 0; j < HS / 8; j++) {
            const __local half* vr = vs + bsa_v_off(kvl + i, j * 8);
            const float8 vf = (float8)(vr[0], vr[16], vr[32], vr[48], vr[64], vr[80], vr[96], vr[112]);
            o[j] = fma((float8)(pf), vf, o[j]);
        }
    }
}

inline void bsa_store_o(__global half* o_q0, uint row_pitch, int nvalid, const float8* o, float l) {
    const uint lane = get_sub_group_local_id();
    if ((int)lane >= nvalid) {
        return;
    }
    const float inv = l == 0.0f ? 0.0f : native_recip(l);
    __attribute__((opencl_unroll_hint)) for (int j = 0; j < HS / 8; j++) {
        vstore8(convert_half8(o[j] * inv), j, o_q0 + (size_t)lane * row_pitch);
    }
}
#endif

// All steps of one SLM chunk at token `pos` of a source of `stop` tokens (causal: key index <= query index, both
// counted from the start of the single source).
inline void bsa_chunk(const __local half* ks,
                      const __local half* vs,
                      int pos,
                      int stop,
                      int causal,
                      int q_abs,
                      const bsa_q_t* qv,
                      float8* o,
                      float* m,
                      float* l,
                      __local half* pt) {
    __attribute__((opencl_unroll_hint)) for (int st = 0; st < BSA_STEPS; st++) {
        const int kv0 = pos + st * BSA_SIMD;
        if (kv0 < stop) {
            bsa_step(ks, vs, st * BSA_SIMD, bsa_limit(kv0, stop, causal, q_abs), qv, o, m, l, pt);
        }
    }
}
