// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// Host-side helpers for BlockSparseAttention / DraftBlockMask tests: deterministic data and the int8 packed KV-cache
// layout written by block_sparse_attention_cache_write.cm (ported from the FlashVSR fork's GPU unit tests).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "openvino/core/except.hpp"
#include "openvino/core/type/float16.hpp"

namespace ov_ext_test {

inline std::vector<ov::float16> random_f16(size_t n, uint32_t seed, float lo = -1.0f, float hi = 1.0f) {
    std::mt19937 gen(seed);
    std::uniform_int_distribution<int> dist(0, 255);
    std::vector<ov::float16> v(n);
    for (auto& x : v) {
        x = ov::float16(lo + (hi - lo) * static_cast<float>(dist(gen)) / 255.0f);
    }
    return v;
}

// BY_TOKEN: region A [L, Hkv, E] u8 data, region B [Hkv, L] packed (f16 inv_scale, f16 zp) pairs.
inline std::vector<uint8_t> quantize_cache_packed(const std::vector<ov::float16>& src, size_t L, size_t Hkv, size_t E) {
    std::vector<uint8_t> out(L * Hkv * (E + 4));
    const size_t region_b_base = L * Hkv * E;
    for (size_t l = 0; l < L; l++) {
        for (size_t h = 0; h < Hkv; h++) {
            float min_v = std::numeric_limits<float>::max();
            float max_v = std::numeric_limits<float>::lowest();
            for (size_t e = 0; e < E; e++) {
                const float v = static_cast<float>(src[(l * Hkv + h) * E + e]);
                min_v = std::min(min_v, v);
                max_v = std::max(max_v, v);
            }
            const float qrange = max_v - min_v;
            const float scale_val = qrange == 0.0f ? 1.0f : 255.0f / qrange;
            const float zp_val = (0.0f - min_v) * scale_val;
            uint8_t* dst = out.data() + (l * Hkv + h) * E;
            for (size_t e = 0; e < E; e++) {
                const float v = static_cast<float>(src[(l * Hkv + h) * E + e]);
                const float q = std::min(std::max(v * scale_val + zp_val, 0.0f), 255.0f);
                dst[e] = static_cast<uint8_t>(std::lround(q));
            }
            const ov::float16 inv_scale(1.0f / scale_val);
            const ov::float16 zp(zp_val);
            uint8_t* meta = out.data() + region_b_base + h * (L * 4) + l * 4;
            std::memcpy(meta, &inv_scale, sizeof(ov::float16));
            std::memcpy(meta + 2, &zp, sizeof(ov::float16));
        }
    }
    return out;
}

inline std::vector<ov::float16> dequantize_cache_packed(const std::vector<uint8_t>& data,
                                                        size_t L,
                                                        size_t Hkv,
                                                        size_t E) {
    std::vector<ov::float16> out(L * Hkv * E);
    const size_t region_b_base = L * Hkv * E;
    for (size_t l = 0; l < L; l++) {
        for (size_t h = 0; h < Hkv; h++) {
            const uint8_t* src = data.data() + (l * Hkv + h) * E;
            const uint8_t* meta = data.data() + region_b_base + h * (L * 4) + l * 4;
            ov::float16 scale, zp;
            std::memcpy(&scale, meta, sizeof(ov::float16));
            std::memcpy(&zp, meta + 2, sizeof(ov::float16));
            for (size_t e = 0; e < E; e++) {
                const float dq = (static_cast<float>(src[e]) - static_cast<float>(zp)) * static_cast<float>(scale);
                out[(l * Hkv + h) * E + e] = ov::float16(dq);
            }
        }
    }
    return out;
}

// BY_CHANNEL (K only, group of 16 tokens): region B [Hkv, L/16, E] packed pairs; per-token width E + E/4.
constexpr size_t kGroupSize = 16;

inline std::vector<uint8_t> quantize_cache_packed_by_channel(const std::vector<ov::float16>& src,
                                                             size_t L,
                                                             size_t Hkv,
                                                             size_t E) {
    OPENVINO_ASSERT(L % kGroupSize == 0 && E % 4 == 0, "unsupported BY_CHANNEL test geometry");
    const size_t num_groups = L / kGroupSize;
    std::vector<uint8_t> out(L * Hkv * (E + E / 4));
    const size_t region_b_base = L * Hkv * E;
    for (size_t h = 0; h < Hkv; h++) {
        for (size_t g = 0; g < num_groups; g++) {
            for (size_t e = 0; e < E; e++) {
                float min_v = std::numeric_limits<float>::max();
                float max_v = std::numeric_limits<float>::lowest();
                for (size_t t = 0; t < kGroupSize; t++) {
                    const float v = static_cast<float>(src[((g * kGroupSize + t) * Hkv + h) * E + e]);
                    min_v = std::min(min_v, v);
                    max_v = std::max(max_v, v);
                }
                const float qrange = max_v - min_v;
                const float scale_val = qrange == 0.0f ? 1.0f : 255.0f / qrange;
                const float zp_val = (0.0f - min_v) * scale_val;
                for (size_t t = 0; t < kGroupSize; t++) {
                    const size_t l = g * kGroupSize + t;
                    const float v = static_cast<float>(src[(l * Hkv + h) * E + e]);
                    const float q = std::min(std::max(v * scale_val + zp_val, 0.0f), 255.0f);
                    out[(l * Hkv + h) * E + e] = static_cast<uint8_t>(std::lround(q));
                }
                const ov::float16 inv_scale(1.0f / scale_val);
                const ov::float16 zp(zp_val);
                uint8_t* meta = out.data() + region_b_base + h * (num_groups * E * 4) + g * (E * 4) + e * 4;
                std::memcpy(meta, &inv_scale, sizeof(ov::float16));
                std::memcpy(meta + 2, &zp, sizeof(ov::float16));
            }
        }
    }
    return out;
}

inline std::vector<ov::float16> dequantize_cache_packed_by_channel(const std::vector<uint8_t>& data,
                                                                   size_t L,
                                                                   size_t Hkv,
                                                                   size_t E) {
    const size_t num_groups = L / kGroupSize;
    std::vector<ov::float16> out(L * Hkv * E);
    const size_t region_b_base = L * Hkv * E;
    for (size_t h = 0; h < Hkv; h++) {
        for (size_t g = 0; g < num_groups; g++) {
            for (size_t e = 0; e < E; e++) {
                const uint8_t* meta = data.data() + region_b_base + h * (num_groups * E * 4) + g * (E * 4) + e * 4;
                ov::float16 scale, zp;
                std::memcpy(&scale, meta, sizeof(ov::float16));
                std::memcpy(&zp, meta + 2, sizeof(ov::float16));
                for (size_t t = 0; t < kGroupSize; t++) {
                    const size_t l = g * kGroupSize + t;
                    const float dq = (static_cast<float>(data[(l * Hkv + h) * E + e]) - static_cast<float>(zp)) *
                                     static_cast<float>(scale);
                    out[(l * Hkv + h) * E + e] = ov::float16(dq);
                }
            }
        }
    }
    return out;
}

}  // namespace ov_ext_test
