// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// L2: ve1::BlockSparseAttention / ve1::DualSourceBlockSparseAttention / ve1::BlockSparseAttentionWithCacheWrite /
// ve1::DraftBlockMask on GPU (CM providers) against the host reference.
// Ported from the FlashVSR fork's cldnn unit tests to the public OpenVINO API.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <optional>
#include <vector>

#include "flashvsr_pytorch_golden.hpp"
#include "flashvsr_test_utils.hpp"
#include "openvino/extension/dev/ops/ve1/block_sparse_attention.hpp"
#include "openvino/extension/dev/ops/ve1/block_sparse_attention_cache_write.hpp"
#include "openvino/extension/dev/ops/ve1/draft_block_mask.hpp"
#include "openvino/extension/dev/ops/ve1/dual_source_block_sparse_attention.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/relu.hpp"
#include "openvino/runtime/core.hpp"
#include "openvino/runtime/intel_gpu/properties.hpp"
#include "openvino/runtime/properties.hpp"
#include "ops/reference/block_sparse_attention.hpp"
#include "ops/reference/draft_block_mask.hpp"
#include "test_utils.hpp"

using namespace ov_ext_test;
using ov::op::extension::ve1::BlockSparseAttention;
using ov::op::extension::ve1::BlockSparseAttentionWithCacheWrite;
using ov::op::extension::ve1::DraftBlockMask;
using ov::op::extension::ve1::DualSourceBlockSparseAttention;

namespace {

using Param = ov::op::v0::Parameter;

std::shared_ptr<Param> param(ov::element::Type et, ov::PartialShape shape, const std::string& name) {
    auto p = std::make_shared<Param>(et, std::move(shape));
    p->set_friendly_name(name);
    p->output(0).set_names({name});
    return p;
}

ov::Dimension dim(bool dynamic, size_t v) {
    return dynamic ? ov::Dimension::dynamic() : ov::Dimension(static_cast<int64_t>(v));
}

template <class T>
ov::Tensor make_tensor(ov::element::Type et, const ov::Shape& shape, const std::vector<T>& data) {
    ov::Tensor t(et, shape);
    OPENVINO_ASSERT(t.get_byte_size() == data.size() * sizeof(T), "test data size mismatch");
    std::memcpy(t.data(), data.data(), t.get_byte_size());
    return t;
}

size_t ceil_div(size_t a, size_t b) {
    return (a + b - 1) / b;
}

class FlashVsrOpsGpu : public ::testing::Test {
protected:
    void SetUp() override {
        m_core = std::make_unique<ov::Core>();
        bool has_gpu = false;
        for (const auto& d : m_core->get_available_devices()) {
            has_gpu |= d.rfind("GPU", 0) == 0;
        }
        if (!has_gpu) {
            GTEST_SKIP() << "No GPU device available";
        }
        const auto caps = m_core->get_property("GPU", ov::device::capabilities);
        if (std::find(caps.begin(), caps.end(), ov::intel_gpu::capability::HW_MATMUL) == caps.end()) {
            GTEST_SKIP() << "CM kernels of the FlashVSR operations require a GPU with systolic arrays";
        }
        m_core->add_extension(extension_library());
    }

    ov::CompiledModel compile(const std::shared_ptr<ov::Model>& model, const ov::AnyMap& cfg = {}) {
        return m_core->compile_model(model, "GPU", cfg);
    }

    // Device tensor initialized from host data: kernels that write the input in place are observable through it.
    ov::RemoteTensor device_tensor(const ov::CompiledModel& compiled, const ov::Tensor& host) {
        auto t = compiled.get_context().create_tensor(host.get_element_type(), host.get_shape());
        t.copy_from(host);
        return t;
    }

    static ov::Tensor to_host(const ov::RemoteTensor& t) {
        ov::Tensor host(t.get_element_type(), t.get_shape());
        t.copy_to(host);
        return host;
    }

    std::unique_ptr<ov::Core> m_core;
};

void expect_close(const ov::Tensor& out, const std::vector<ov::float16>& ref, float base_tol) {
    ASSERT_EQ(out.get_size(), ref.size());
    const auto* o = out.data<const ov::float16>();
    for (size_t i = 0; i < ref.size(); i++) {
        const float expected = static_cast<float>(ref[i]);
        const float tol = std::max(base_tol, std::abs(expected) * base_tol);
        ASSERT_NEAR(static_cast<float>(o[i]), expected, tol) << "index " << i;
    }
}

void expect_equal_mask(const ov::Tensor& out, const std::vector<char>& ref) {
    ASSERT_EQ(out.get_byte_size(), ref.size());
    const auto* o = static_cast<const uint8_t*>(out.data());
    for (size_t i = 0; i < ref.size(); i++) {
        ASSERT_EQ(static_cast<int>(o[i]), static_cast<int>(ref[i])) << "index " << i;
    }
}

// Bitwise comparison of two outputs produced by the same kernels from the same data.
void expect_same_tensor(const ov::Tensor& a, const ov::Tensor& b) {
    ASSERT_EQ(a.get_element_type(), b.get_element_type());
    ASSERT_EQ(a.get_shape(), b.get_shape());
    ASSERT_EQ(0, std::memcmp(a.data(), b.data(), a.get_byte_size()));
}

// ------------------------------------------------------------------------------------------------------------------
// BlockSparseAttention (single source), DualSourceBlockSparseAttention (read-only dual source) and
// BlockSparseAttentionWithCacheWrite (dual source with the fused cache write-back): one case description drives all
// three; the op is selected by `multisource` and a non-empty `write_indices`.
// ------------------------------------------------------------------------------------------------------------------

struct BsaCase {
    bool multisource = true;
    size_t B = 1;
    size_t Lq = 128;
    size_t Lk = 256;  // single source
    size_t Lk_cache = 128;
    size_t Lk_cur = 128;
    size_t Hq = 2;
    size_t Hkv = 2;
    size_t E = 64;
    size_t block = 128;
    std::vector<uint8_t> mask;  // empty: all ones
    size_t mask_batch = 0;      // block_mask batch dim (Bm), 0: B; the GPU kernels accept 1 (broadcast) or B
    size_t mask_heads = 0;      // block_mask head dim (Hm), 0: Hq (the only layout the GPU kernels support)
    bool has_scale = false;     // scale is a runtime Parameter (otherwise a 1/sqrt(E) Constant)
    bool dyn_tokens = false;
    std::vector<int32_t> write_indices;  // non-empty: fused cache write-back
    bool compressed = false;
    bool by_channel = false;
    bool causal = false;
    ov::element::Type data_et = ov::element::f16;  // q, key_cur, value_cur and an uncompressed cache
    bool relu_cache = false;                       // the caches are produced by a Relu instead of a Parameter
    uint32_t seed = 1;
};

struct BsaData {
    std::vector<ov::float16> q, k, v, k_cur, v_cur;  // k/v: single source or (dequantized) cache content
    std::vector<uint8_t> k_packed, v_packed;
    std::vector<uint8_t> mask;
    float scale = 0.f;
};

size_t mask_batch_of(const BsaCase& c) {
    return c.mask_batch == 0 ? c.B : c.mask_batch;
}

std::shared_ptr<ov::Model> make_bsa_model(const BsaCase& c) {
    const bool write = !c.write_indices.empty();
    const bool dyn = c.dyn_tokens;
    const size_t mask_heads = c.mask_heads == 0 ? c.Hq : c.mask_heads;
    const auto mask_b = static_cast<int64_t>(mask_batch_of(c));
    auto q = param(c.data_et, {static_cast<int64_t>(c.B), dim(dyn, c.Lq), c.Hq, c.E}, "q");
    std::shared_ptr<Param> mask;
    ov::ParameterVector params{q};
    std::shared_ptr<ov::Node> op;
    // `scale` is a mandatory input of every op: a runtime Parameter or the default 1/sqrt(E) Constant.
    std::shared_ptr<ov::Node> s;
    if (c.has_scale) {
        auto sp = param(c.data_et, ov::PartialShape{}, "scale");
        params.push_back(sp);
        s = sp;
    } else {
        s = ov::op::v0::Constant::create(c.data_et,
                                         ov::Shape{},
                                         std::vector<float>{1.0f / std::sqrt(static_cast<float>(c.E))});
    }
    if (!c.multisource) {
        const size_t nqb = ceil_div(c.Lq, c.block);
        const size_t nkb = ceil_div(c.Lk, c.block);
        mask = param(ov::element::u8, {mask_b, mask_heads, dim(dyn, nqb), dim(dyn, nkb)}, "mask");
        auto k = param(ov::element::f16, {static_cast<int64_t>(c.B), dim(dyn, c.Lk), c.Hkv, c.E}, "k");
        auto v = param(ov::element::f16, {static_cast<int64_t>(c.B), dim(dyn, c.Lk), c.Hkv, c.E}, "v");
        params.insert(params.end(), {k, v, mask});
        op = std::make_shared<BlockSparseAttention>(q, k, v, mask, s, c.block, c.block, c.causal);
    } else {
        const auto cache_et = c.compressed ? ov::element::u8 : c.data_et;
        const int64_t k_last =
            BlockSparseAttentionWithCacheWrite::get_packed_cache_last_dim(c.E, c.compressed, c.by_channel);
        const int64_t v_last = BlockSparseAttentionWithCacheWrite::get_packed_cache_last_dim(c.E, c.compressed, false);
        const size_t nqb = ceil_div(c.Lq, c.block);
        const size_t nkb = ceil_div(c.Lk_cache, c.block) + ceil_div(c.Lk_cur, c.block);
        mask = param(ov::element::u8, {mask_b, mask_heads, dim(dyn, nqb), dim(dyn, nkb)}, "mask");
        auto kc = param(cache_et, {static_cast<int64_t>(c.B), dim(dyn, c.Lk_cache), c.Hkv, k_last}, "k_cache");
        auto vc = param(cache_et, {static_cast<int64_t>(c.B), dim(dyn, c.Lk_cache), c.Hkv, v_last}, "v_cache");
        auto kn = param(c.data_et, {static_cast<int64_t>(c.B), dim(dyn, c.Lk_cur), c.Hkv, c.E}, "k_cur");
        auto vn = param(c.data_et, {static_cast<int64_t>(c.B), dim(dyn, c.Lk_cur), c.Hkv, c.E}, "v_cur");
        params.insert(params.end(), {kc, vc, kn, vn, mask});
        // The op input: the Parameter itself, or (relu_cache) an operation between the Parameter and the op.
        std::shared_ptr<ov::Node> kc_in = kc, vc_in = vc;
        if (c.relu_cache) {
            kc_in = std::make_shared<ov::op::v0::Relu>(kc);
            vc_in = std::make_shared<ov::op::v0::Relu>(vc);
        }
        if (write) {
            auto wi = param(ov::element::i32, {static_cast<int64_t>(c.write_indices.size())}, "write_indices");
            params.push_back(wi);
            op = std::make_shared<BlockSparseAttentionWithCacheWrite>(q,
                                                                     kc_in,
                                                                     vc_in,
                                                                     kn,
                                                                     vn,
                                                                     mask,
                                                                     s,
                                                                     wi,
                                                                     c.block,
                                                                     c.block,
                                                                     false,
                                                                     c.by_channel);
        } else {
            // Read-only dual source: the cache is never compressed and never written.
            op = std::make_shared<DualSourceBlockSparseAttention>(q,
                                                                 kc_in,
                                                                 vc_in,
                                                                 kn,
                                                                 vn,
                                                                 mask,
                                                                 s,
                                                                 c.block,
                                                                 c.block,
                                                                 c.causal);
        }
    }
    return std::make_shared<ov::Model>(ov::OutputVector{op}, params);
}

BsaData make_bsa_data(const BsaCase& c) {
    BsaData d;
    d.q = random_f16(c.B * c.Lq * c.Hq * c.E, c.seed);
    const size_t nqb = ceil_div(c.Lq, c.block);
    if (!c.multisource) {
        d.k = random_f16(c.B * c.Lk * c.Hkv * c.E, c.seed + 1);
        d.v = random_f16(c.B * c.Lk * c.Hkv * c.E, c.seed + 2);
        d.mask = c.mask.empty() ? std::vector<uint8_t>(mask_batch_of(c) * c.Hq * nqb * ceil_div(c.Lk, c.block), 1) : c.mask;
    } else {
        d.k = random_f16(c.B * c.Lk_cache * c.Hkv * c.E, c.seed + 1);
        d.v = random_f16(c.B * c.Lk_cache * c.Hkv * c.E, c.seed + 2);
        d.k_cur = random_f16(c.B * c.Lk_cur * c.Hkv * c.E, c.seed + 3);
        d.v_cur = random_f16(c.B * c.Lk_cur * c.Hkv * c.E, c.seed + 4);
        const size_t nkb = ceil_div(c.Lk_cache, c.block) + ceil_div(c.Lk_cur, c.block);
        d.mask = c.mask.empty() ? std::vector<uint8_t>(mask_batch_of(c) * c.Hq * nqb * nkb, 1) : c.mask;
        if (c.compressed) {
            d.k_packed = c.by_channel ? quantize_cache_packed_by_channel(d.k, c.Lk_cache, c.Hkv, c.E)
                                      : quantize_cache_packed(d.k, c.Lk_cache, c.Hkv, c.E);
            d.v_packed = quantize_cache_packed(d.v, c.Lk_cache, c.Hkv, c.E);
            d.k = c.by_channel ? dequantize_cache_packed_by_channel(d.k_packed, c.Lk_cache, c.Hkv, c.E)
                               : dequantize_cache_packed(d.k_packed, c.Lk_cache, c.Hkv, c.E);
            d.v = dequantize_cache_packed(d.v_packed, c.Lk_cache, c.Hkv, c.E);
        }
    }
    // A runtime scale different from the 1/sqrt(E) default proves that the value is actually read.
    d.scale = c.has_scale ? 0.5f / std::sqrt(static_cast<float>(c.E)) : 1.0f / std::sqrt(static_cast<float>(c.E));
    return d;
}

std::vector<ov::float16> bsa_reference(const BsaCase& c, const BsaData& d) {
    const size_t Lk = c.multisource ? c.Lk_cache + c.Lk_cur : c.Lk;
    std::vector<ov::float16> k = d.k, v = d.v;
    if (c.multisource) {
        k.insert(k.end(), d.k_cur.begin(), d.k_cur.end());  // B == 1: cache then cur along L
        v.insert(v.end(), d.v_cur.begin(), d.v_cur.end());
    }
    std::vector<char> mask(d.mask.begin(), d.mask.end());
    std::vector<ov::float16> out(c.B * c.Lq * c.Hq * c.E);
    ov::op::extension::reference::block_sparse_attention<ov::float16>(d.q.data(),
                                                                      k.data(),
                                                                      v.data(),
                                                                      mask.data(),
                                                                      out.data(),
                                                                      c.B,
                                                                      c.Lq,
                                                                      Lk,
                                                                      c.Hq,
                                                                      c.Hkv,
                                                                      c.E,
                                                                      c.E,
                                                                      c.B,
                                                                      c.Hq,
                                                                      c.block,
                                                                      c.block,
                                                                      d.scale,
                                                                      c.causal);
    return out;
}

class BlockSparseAttentionGpu : public FlashVsrOpsGpu {
protected:
    void run(const BsaCase& c) {
        ASSERT_EQ(c.B, 1u);
        const auto d = make_bsa_data(c);
        auto compiled = compile(make_bsa_model(c));
        auto req = compiled.create_infer_request();
        const auto q_shape = ov::Shape{c.B, c.Lq, c.Hq, c.E};
        req.set_tensor("q", make_tensor(ov::element::f16, q_shape, d.q));
        const size_t nqb = ceil_div(c.Lq, c.block);
        std::optional<ov::RemoteTensor> k_dev, v_dev;
        if (!c.multisource) {
            const ov::Shape kv{c.B, c.Lk, c.Hkv, c.E};
            req.set_tensor("k", make_tensor(ov::element::f16, kv, d.k));
            req.set_tensor("v", make_tensor(ov::element::f16, kv, d.v));
            req.set_tensor("mask", make_tensor(ov::element::u8, {c.B, c.Hq, nqb, ceil_div(c.Lk, c.block)}, d.mask));
        } else {
            const size_t nkb = ceil_div(c.Lk_cache, c.block) + ceil_div(c.Lk_cur, c.block);
            const size_t k_last =
                BlockSparseAttentionWithCacheWrite::get_packed_cache_last_dim(c.E, c.compressed, c.by_channel);
            const size_t v_last =
                BlockSparseAttentionWithCacheWrite::get_packed_cache_last_dim(c.E, c.compressed, false);
            const ov::Shape ks{c.B, c.Lk_cache, c.Hkv, k_last}, vs{c.B, c.Lk_cache, c.Hkv, v_last};
            const auto k_host =
                c.compressed ? make_tensor(ov::element::u8, ks, d.k_packed) : make_tensor(ov::element::f16, ks, d.k);
            const auto v_host =
                c.compressed ? make_tensor(ov::element::u8, vs, d.v_packed) : make_tensor(ov::element::f16, vs, d.v);
            // The cache write-back mutates key_cache / value_cache in place: bind device tensors to observe it.
            k_dev = device_tensor(compiled, k_host);
            v_dev = device_tensor(compiled, v_host);
            req.set_tensor("k_cache", *k_dev);
            req.set_tensor("v_cache", *v_dev);
            const ov::Shape cur{c.B, c.Lk_cur, c.Hkv, c.E};
            req.set_tensor("k_cur", make_tensor(ov::element::f16, cur, d.k_cur));
            req.set_tensor("v_cur", make_tensor(ov::element::f16, cur, d.v_cur));
            req.set_tensor("mask", make_tensor(ov::element::u8, {c.B, c.Hq, nqb, nkb}, d.mask));
            if (!c.write_indices.empty()) {
                req.set_tensor("write_indices",
                               make_tensor(ov::element::i32, {c.write_indices.size()}, c.write_indices));
            }
        }
        if (c.has_scale) {
            req.set_tensor("scale",
                           make_tensor(ov::element::f16, ov::Shape{}, std::vector<ov::float16>{ov::float16(d.scale)}));
        }
        req.infer();
        // int8 cache: the reference already uses the dequantized cache, the remaining error comes from quantization
        expect_close(req.get_output_tensor(0), bsa_reference(c, d), c.compressed ? 0.15f : 2e-2f);

        if (!c.write_indices.empty()) {
            check_cache_write(c, d, to_host(*k_dev), to_host(*v_dev));
        }
    }

    // Compiles and runs a read-only case (single source or DualSourceBlockSparseAttention) with any batch and block_mask
    // batch; returns a copy of the output.
    ov::Tensor infer_read_only(const BsaCase& c, const BsaData& d) {
        auto compiled = compile(make_bsa_model(c));
        auto req = compiled.create_infer_request();
        const size_t nqb = ceil_div(c.Lq, c.block);
        const size_t mb = mask_batch_of(c);
        req.set_tensor("q", make_tensor(ov::element::f16, {c.B, c.Lq, c.Hq, c.E}, d.q));
        if (!c.multisource) {
            const ov::Shape kv{c.B, c.Lk, c.Hkv, c.E};
            req.set_tensor("k", make_tensor(ov::element::f16, kv, d.k));
            req.set_tensor("v", make_tensor(ov::element::f16, kv, d.v));
            req.set_tensor("mask", make_tensor(ov::element::u8, {mb, c.Hq, nqb, ceil_div(c.Lk, c.block)}, d.mask));
        } else {
            const size_t nkb = ceil_div(c.Lk_cache, c.block) + ceil_div(c.Lk_cur, c.block);
            const ov::Shape cache{c.B, c.Lk_cache, c.Hkv, c.E}, cur{c.B, c.Lk_cur, c.Hkv, c.E};
            req.set_tensor("k_cache", make_tensor(ov::element::f16, cache, d.k));
            req.set_tensor("v_cache", make_tensor(ov::element::f16, cache, d.v));
            req.set_tensor("k_cur", make_tensor(ov::element::f16, cur, d.k_cur));
            req.set_tensor("v_cur", make_tensor(ov::element::f16, cur, d.v_cur));
            req.set_tensor("mask", make_tensor(ov::element::u8, {mb, c.Hq, nqb, nkb}, d.mask));
        }
        if (c.has_scale) {
            req.set_tensor("scale",
                           make_tensor(ov::element::f16, ov::Shape{}, std::vector<ov::float16>{ov::float16(d.scale)}));
        }
        req.infer();
        const auto out = req.get_output_tensor(0);
        ov::Tensor copy(out.get_element_type(), out.get_shape());
        out.copy_to(copy);
        return copy;
    }

    // A block_mask of batch 1 is broadcast across the batch of the attention: the result must be identical to the one
    // computed from the same mask replicated to every batch element.
    void expect_batch_broadcast_mask_matches_replicated(const BsaCase& broadcast) {
        ASSERT_EQ(broadcast.mask_batch, 1u);
        ASSERT_GT(broadcast.B, 1u);
        ASSERT_FALSE(broadcast.mask.empty());
        BsaCase replicated = broadcast;
        replicated.mask_batch = broadcast.B;
        replicated.mask.clear();
        for (size_t b = 0; b < broadcast.B; b++) {
            replicated.mask.insert(replicated.mask.end(), broadcast.mask.begin(), broadcast.mask.end());
        }
        const auto d_broadcast = make_bsa_data(broadcast);
        auto d_replicated = d_broadcast;  // identical q/k/v, only the mask differs
        d_replicated.mask = replicated.mask;
        const auto out_broadcast = infer_read_only(broadcast, d_broadcast);
        const auto out_replicated = infer_read_only(replicated, d_replicated);
        ASSERT_NO_FATAL_FAILURE(expect_same_tensor(out_broadcast, out_replicated));
        // The batch elements have different q/k/v: a kernel that ignored the batch index would not reproduce them.
        const size_t half = out_broadcast.get_byte_size() / broadcast.B;
        const auto* p = static_cast<const uint8_t*>(out_broadcast.data());
        EXPECT_NE(0, std::memcmp(p, p + half, half)) << "batch elements 0 and 1 are expected to differ";
    }

    // Binds every input of a write-back case except the caches.
    static void set_write_back_inputs(ov::InferRequest& req, const BsaCase& c, const BsaData& d) {
        const size_t nkb = ceil_div(c.Lk_cache, c.block) + ceil_div(c.Lk_cur, c.block);
        const ov::Shape cur{c.B, c.Lk_cur, c.Hkv, c.E};
        req.set_tensor("q", make_tensor(ov::element::f16, {c.B, c.Lq, c.Hq, c.E}, d.q));
        req.set_tensor("k_cur", make_tensor(ov::element::f16, cur, d.k_cur));
        req.set_tensor("v_cur", make_tensor(ov::element::f16, cur, d.v_cur));
        req.set_tensor("mask", make_tensor(ov::element::u8, {c.B, c.Hq, ceil_div(c.Lq, c.block), nkb}, d.mask));
        req.set_tensor("write_indices", make_tensor(ov::element::i32, {c.write_indices.size()}, c.write_indices));
    }

    static void check_cache_write(const BsaCase& c,
                                  const BsaData& d,
                                  const ov::Tensor& k_out,
                                  const ov::Tensor& v_out) {
        const size_t tokens_per_group = c.Lk_cur / c.write_indices.size();
        const size_t dim = c.Hkv * c.E;
        std::vector<ov::float16> k_cache, v_cache;
        if (c.compressed) {
            const auto* kb = static_cast<const uint8_t*>(k_out.data());
            const auto* vb = static_cast<const uint8_t*>(v_out.data());
            const std::vector<uint8_t> kp(kb, kb + k_out.get_byte_size()), vp(vb, vb + v_out.get_byte_size());
            k_cache = c.by_channel ? dequantize_cache_packed_by_channel(kp, c.Lk_cache, c.Hkv, c.E)
                                   : dequantize_cache_packed(kp, c.Lk_cache, c.Hkv, c.E);
            v_cache = dequantize_cache_packed(vp, c.Lk_cache, c.Hkv, c.E);
        } else {
            k_cache.assign(k_out.data<const ov::float16>(), k_out.data<const ov::float16>() + k_out.get_size());
            v_cache.assign(v_out.data<const ov::float16>(), v_out.data<const ov::float16>() + v_out.get_size());
        }
        const float tol = c.compressed ? 5e-2f : 0.0f;
        for (size_t g = 0; g < c.write_indices.size(); g++) {
            const size_t slot = static_cast<size_t>(c.write_indices[g]);
            for (size_t t = 0; t < tokens_per_group; t++) {
                for (size_t e = 0; e < dim; e++) {
                    const size_t src = (g * tokens_per_group + t) * dim + e;
                    const size_t dst = (slot * tokens_per_group + t) * dim + e;
                    ASSERT_NEAR(static_cast<float>(k_cache[dst]), static_cast<float>(d.k_cur[src]), tol) << "K g=" << g;
                    ASSERT_NEAR(static_cast<float>(v_cache[dst]), static_cast<float>(d.v_cur[src]), tol) << "V g=" << g;
                }
            }
        }
    }
};

// ------------------------------------------------------------------------------------------------------------------
// DraftBlockMask
// ------------------------------------------------------------------------------------------------------------------

// DraftBlockMask has a fixed arity of 6 inputs [q, k_ring, k_cur, local_mask, topk, valid_slots]; topk and valid_slots
// are scalar Constants unless the case asks for runtime Parameters. The output is always [1, num_heads, Nq, Nk].
struct DbmCase {
    size_t num_heads = 2;
    size_t head_dim = 8;
    size_t block_s = 4;
    size_t hw = 6;
    size_t seqlen = 2;
    size_t num_slots = 3;
    size_t windows_per_slot = 2;  // Nk_ring = num_slots * windows_per_slot
    size_t k_cur_groups = 1;      // Nk_cur = k_cur_groups * hw
    size_t topk = 4;
    bool runtime_topk = false;
    bool dyn_tokens = false;
    bool runtime_valid_slots = false;
    ov::element::Type valid_slots_type = ov::element::i64;  // element width of valid_slots (i64 or i32)
    std::optional<int64_t> valid_slots;  // empty: every ring slot holds history (num_slots)
    bool compressed = false;             // k_ring is the raw u8 cache (u8_by_token / u8_by_channel)
    bool by_channel = false;
    bool expect_infer_error = false;  // infer() must throw (invalid runtime valid_slots)
    std::vector<int64_t> valid_sequence;  // non-empty: one infer per value on the same request
    // Non-empty: one ring length (Nk_ring, in windows) per step, i.e. a dynamic ring whose own extent changes between two
    // infers of one request. valid_sequence must then hold one entry per step.
    std::vector<size_t> length_sequence;
    bool poison_invalid = false;          // ring windows invalid in some step would win top-k if not masked
    // LEGACY WORKAROUND: an upgraded legacy node keeps an ignored 7th input (`seqlen`) the kernels must never read.
    bool legacy_seqlen = false;
    uint32_t seed = 11;
    // Non-null: receives one mask per executed step (in order), so that a dynamic-ring run can be compared with the
    // static-ring run of the same data (P5).
    std::vector<ov::Tensor>* capture = nullptr;
};

class DraftBlockMaskGpu : public FlashVsrOpsGpu {
protected:
    void run(const DbmCase& c) {
        const size_t D = c.num_heads * c.head_dim;
        const size_t Nq = c.seqlen * c.hw;
        // windows_per_slot == 0 is the empty ring (Nk_ring == 0): only the cur source is pooled.
        const size_t nk_cache = c.num_slots * c.windows_per_slot;
        const size_t nk_cur = c.k_cur_groups * c.hw;
        const int64_t valid_slots = c.valid_slots.value_or(static_cast<int64_t>(c.num_slots));
        const size_t Lk_cache = nk_cache * c.block_s;
        const bool dyn = c.dyn_tokens;

        auto q_data = random_f16(Nq * c.block_s * D, c.seed);
        auto k_data = random_f16(nk_cache * c.block_s * D, c.seed + 1);  // [Lk_cache, H, hd] == [Nk, block_s, D]
        auto k_cur_data = random_f16(nk_cur * c.block_s * D, c.seed + 2);
        const std::vector<int64_t> steps = c.valid_sequence.empty() ? std::vector<int64_t>{valid_slots}
                                                                    : c.valid_sequence;
        // The ring length of every step (a dynamic ring whose extent changes per infer); a fixed ring has one.
        const std::vector<size_t> ring_steps = c.length_sequence.empty() ? std::vector<size_t>(steps.size(), nk_cache)
                                                                        : c.length_sequence;
        ASSERT_EQ(ring_steps.size(), steps.size()) << "length_sequence and valid_sequence must have one entry per step";
        if (c.poison_invalid) {
            // Every ring window that is invalid in at least one step would beat all valid ones: its pooled vector points
            // in the direction of its own query window with a gain that grows with the window index.
            const size_t first = static_cast<size_t>(std::max<int64_t>(
                                     0, *std::min_element(steps.begin(), steps.end()))) * c.windows_per_slot;
            for (size_t m = first; m < nk_cache; m++) {
                const float gain = 2.0f + 0.25f * static_cast<float>(m);
                for (size_t i = 0; i < c.block_s * D; i++) {
                    k_data[m * c.block_s * D + i] =
                        ov::float16(gain * static_cast<float>(q_data[(m % Nq) * c.block_s * D + i]));
                }
            }
        }
        std::vector<uint8_t> k_packed;
        if (c.compressed) {
            k_packed = c.by_channel ? quantize_cache_packed_by_channel(k_data, Lk_cache, c.num_heads, c.head_dim)
                                    : quantize_cache_packed(k_data, Lk_cache, c.num_heads, c.head_dim);
            k_data = c.by_channel ? dequantize_cache_packed_by_channel(k_packed, Lk_cache, c.num_heads, c.head_dim)
                                  : dequantize_cache_packed(k_packed, Lk_cache, c.num_heads, c.head_dim);
        }
        std::vector<uint8_t> local_mask(c.hw * c.hw, 1);

        // Model
        auto q = param(ov::element::f16, {dim(dyn, Nq), static_cast<int64_t>(c.block_s), static_cast<int64_t>(D)}, "q");
        auto mask = param(ov::element::u8, {dim(dyn, c.hw), dim(dyn, c.hw)}, "local_mask");
        ov::ParameterVector params{q};
        std::shared_ptr<Param> k;
        const int64_t k_last =
            BlockSparseAttentionWithCacheWrite::get_packed_cache_last_dim(c.head_dim, c.compressed, c.by_channel);
        if (c.compressed) {
            k = param(ov::element::u8,
                      {1, dim(dyn, Lk_cache), static_cast<int64_t>(c.num_heads), k_last},
                      "k");
        } else {
            k = param(ov::element::f16,
                      {dim(dyn, nk_cache), static_cast<int64_t>(c.block_s), static_cast<int64_t>(D)},
                      "k");
        }
        params.push_back(k);
        auto k_cur = param(ov::element::f16,
                           {dim(dyn, nk_cur), static_cast<int64_t>(c.block_s), static_cast<int64_t>(D)},
                           "k_cur");
        params.push_back(k_cur);
        params.push_back(mask);
        // topk / valid_slots: runtime scalar Parameters (rank 1) or scalar Constants.
        std::shared_ptr<ov::Node> topk_in, valid_in;
        if (c.runtime_topk) {
            auto topk_p = param(ov::element::i64, {1}, "topk");
            params.push_back(topk_p);
            topk_in = topk_p;
        } else {
            topk_in = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {static_cast<int64_t>(c.topk)});
        }
        if (c.runtime_valid_slots) {
            auto valid_p = param(c.valid_slots_type, {1}, "valid_slots");
            params.push_back(valid_p);
            valid_in = valid_p;
        } else {
            valid_in = ov::op::v0::Constant::create(c.valid_slots_type, ov::Shape{}, {valid_slots});
        }
        const char* layout = !c.compressed ? DraftBlockMask::kLayoutUncompressed
                             : c.by_channel ? DraftBlockMask::kLayoutU8ByChannel
                                            : DraftBlockMask::kLayoutU8ByToken;
        std::shared_ptr<DraftBlockMask> op;
        if (c.legacy_seqlen) {
            // LEGACY WORKAROUND: the 7th input of the upgraded node is an i64 scalar the kernels never bind.
            auto seqlen_in = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {static_cast<int64_t>(c.seqlen)});
            op = std::make_shared<DraftBlockMask>(q,
                                                  k,
                                                  k_cur,
                                                  mask,
                                                  topk_in,
                                                  valid_in,
                                                  seqlen_in,
                                                  static_cast<int64_t>(c.num_heads),
                                                  static_cast<int64_t>(c.num_slots),
                                                  layout);
        } else {
            op = std::make_shared<DraftBlockMask>(q,
                                                  k,
                                                  k_cur,
                                                  mask,
                                                  topk_in,
                                                  valid_in,
                                                  static_cast<int64_t>(c.num_heads),
                                                  static_cast<int64_t>(c.num_slots),
                                                  layout);
        }
        auto compiled = compile(std::make_shared<ov::Model>(ov::OutputVector{op}, params));

        // Inference
        auto req = compiled.create_infer_request();
        req.set_tensor("q", make_tensor(ov::element::f16, {Nq, c.block_s, D}, q_data));
        if (c.compressed) {
            req.set_tensor(
                "k",
                make_tensor(ov::element::u8, {1, Lk_cache, c.num_heads, static_cast<size_t>(k_last)}, k_packed));
        } else {
            req.set_tensor("k", make_tensor(ov::element::f16, {nk_cache, c.block_s, D}, k_data));
        }
        req.set_tensor("k_cur", make_tensor(ov::element::f16, {nk_cur, c.block_s, D}, k_cur_data));
        req.set_tensor("local_mask", make_tensor(ov::element::u8, {c.hw, c.hw}, local_mask));
        if (c.runtime_topk) {
            req.set_tensor("topk",
                           make_tensor(ov::element::i64, {1}, std::vector<int64_t>{static_cast<int64_t>(c.topk)}));
        }
        if (c.runtime_valid_slots) {
            req.set_tensor("valid_slots", valid_tensor(c.valid_slots_type, valid_slots));
        }
        // Reference over concat(cache, cur): built per step, over that step's ring length (below).
        std::vector<char> mask_ref(local_mask.begin(), local_mask.end());

        // Several steps run on ONE request: the stages are built once and reused for every later shape / value. A step
        // whose ring length differs from the model's own feeds a shorter / longer ring tensor, which the dynamic ring
        // shape admits; the reference is computed for that step's own Nk_ring.
        for (size_t step = 0; step < steps.size(); step++) {
            const int64_t v = steps[step];
            const size_t nk_ring = ring_steps[step];
            const size_t lk_cache_step = nk_ring * c.block_s;
            SCOPED_TRACE("step " + std::to_string(step) + ", valid_slots=" + std::to_string(v) + ", Nk_ring=" +
                         std::to_string(nk_ring) + (c.compressed ? " compressed" : " f16"));
            if (c.runtime_valid_slots) {
                req.set_tensor("valid_slots", valid_tensor(c.valid_slots_type, v));
            }
            if (nk_ring != nk_cache) {
                if (c.compressed) {
                    // A packed u8 cache is not a byte prefix of the longer one: its metadata region B is laid out per
                    // [token][head] and every 16-token group owns its own (scale, zero point) pair. Repack this step's
                    // ring from the dequantized values, so the step feeds a well-formed short cache.
                    // Lk_cache * Hkv * E: the ring's own values, in the layout the packers take.
                    const size_t head_e = c.head_dim;
                    std::vector<ov::float16> ring_step(k_data.begin(),
                                                       k_data.begin() + lk_cache_step * c.num_heads * head_e);
                    const auto packed_step = c.by_channel
                                                 ? quantize_cache_packed_by_channel(ring_step, lk_cache_step, c.num_heads, head_e)
                                                 : quantize_cache_packed(ring_step, lk_cache_step, c.num_heads, head_e);
                    req.set_tensor("k",
                                   make_tensor(ov::element::u8,
                                               {1, lk_cache_step, c.num_heads, static_cast<size_t>(k_last)},
                                               packed_step));
                } else {
                    req.set_tensor("k",
                                   make_tensor(ov::element::f16,
                                               {nk_ring, c.block_s, D},
                                               std::vector<ov::float16>(k_data.begin(),
                                                                        k_data.begin() + nk_ring * c.block_s * D)));
                }
            } else if (c.length_sequence.size() > 0) {
                // Back to the full ring after a shortened step: restore the model's own tensor.
                if (c.compressed) {
                    req.set_tensor(
                        "k",
                        make_tensor(ov::element::u8,
                                    {1, Lk_cache, c.num_heads, static_cast<size_t>(k_last)},
                                    k_packed));
                } else {
                    req.set_tensor("k", make_tensor(ov::element::f16, {nk_cache, c.block_s, D}, k_data));
                }
            }
            if (c.expect_infer_error) {
                // The provider asserts valid_slots in [0, num_slots] at run time.
                EXPECT_THROW(req.infer(), ov::Exception);
                return;
            }
            req.infer();

            const auto out_shape = req.get_output_tensor(0).get_shape();
            ASSERT_EQ(out_shape, (ov::Shape{1, c.num_heads, Nq, nk_ring + nk_cur}));

            // valid_slots is clamped to [0, num_slots] on the device: that is the expected value.
            const size_t clamped = static_cast<size_t>(std::min<int64_t>(std::max<int64_t>(v, 0), c.num_slots));
            // The device masks whole slots of THIS step's ring: dbm_valid_k_windows() of the kernels multiplies the
            // clamped slot count by num_k_windows_cache / NUM_SLOTS, so a ring shorter than num_slots windows has one
            // window per slot and a ring of 3 windows over 2 slots masks 1 window per valid slot.
            const size_t valid_ring = clamped * (nk_ring / c.num_slots);
            // The reference reads the ring slice of this step: the ring windows [0, nk_ring) of the padded cache.
            std::vector<ov::float16> k_step(k_data.begin(), k_data.begin() + nk_ring * c.block_s * D);
            k_step.insert(k_step.end(), k_cur_data.begin(), k_cur_data.end());
            const size_t nk_step = nk_ring + nk_cur;
            std::vector<char> ref(c.num_heads * Nq * nk_step);
            ov::op::extension::reference::draft_block_mask<ov::float16>(q_data.data(),
                                                                        k_step.data(),
                                                                        mask_ref.data(),
                                                                        ref.data(),
                                                                        Nq,
                                                                        nk_step,
                                                                        c.block_s,
                                                                        D,
                                                                        c.num_heads,
                                                                        c.hw,
                                                                        c.seqlen,
                                                                        c.topk,
                                                                        1,
                                                                        nk_ring,
                                                                        valid_ring);
            expect_equal_mask(req.get_output_tensor(0), ref);
            if (c.capture != nullptr) {
                const auto out = req.get_output_tensor(0);
                ov::Tensor copy(out.get_element_type(), out.get_shape());
                out.copy_to(copy);
                c.capture->push_back(copy);
            }
        }
    }

    // A rank-1 tensor of `type` (i64 unless the case asks for i32) holding `v`.
    static ov::Tensor valid_tensor(ov::element::Type type, int64_t v) {
        return type == ov::element::i32 ? make_tensor(ov::element::i32, {1}, std::vector<int32_t>{static_cast<int32_t>(v)})
                                        : make_tensor(ov::element::i64, {1}, std::vector<int64_t>{v});
    }
};

// Batch > 1 oracle: two independent B = 1 runs concatenated along the batch dim. Every per-batch slice of the batched
// run must reproduce the corresponding single-batch run, byte for byte for the caches (the oracle the batch write is
// required to satisfy) and within f16 accumulation tolerance for the attention output.
//
// The same run is also the oracle of the reader's per-batch cache strides: the write and the attention read happen in
// one inference, from the same [B, Lk_cache, Hkv, ...] cache. BY_CHANNEL is the mode whose stride is not head_size+4
// (its region B is one (scale, zero-point) pair per channel per 16-token group, i.e. head_size/4 bytes per token on
// average), so CacheWriteInt8ByChannel fails if either side of that stride is wrong.
class BsaBatchGpu : public BlockSparseAttentionGpu {
protected:
    struct Result {
        std::vector<uint8_t> out, k, v;
    };
    static std::vector<uint8_t> bytes(const ov::Tensor& t) {
        const auto* p = static_cast<const uint8_t*>(t.data());
        return {p, p + t.get_byte_size()};
    }
    Result infer(const BsaCase& c, const BsaData& d) {
        auto compiled = compile(make_bsa_model(c));
        auto req = compiled.create_infer_request();
        const size_t k_last = BlockSparseAttentionWithCacheWrite::get_packed_cache_last_dim(c.E, c.compressed, c.by_channel);
        const size_t v_last = BlockSparseAttentionWithCacheWrite::get_packed_cache_last_dim(c.E, c.compressed, false);
        const ov::Shape ks{c.B, c.Lk_cache, c.Hkv, k_last}, vs{c.B, c.Lk_cache, c.Hkv, v_last};
        const ov::Shape cur{c.B, c.Lk_cur, c.Hkv, c.E};
        const size_t nkb = ceil_div(c.Lk_cache, c.block) + ceil_div(c.Lk_cur, c.block);
        const auto k_dev = device_tensor(compiled, c.compressed ? make_tensor(ov::element::u8, ks, d.k_packed)
                                                                : make_tensor(ov::element::f16, ks, d.k));
        const auto v_dev = device_tensor(compiled, c.compressed ? make_tensor(ov::element::u8, vs, d.v_packed)
                                                                : make_tensor(ov::element::f16, vs, d.v));
        req.set_tensor("k_cache", k_dev);
        req.set_tensor("v_cache", v_dev);
        req.set_tensor("q", make_tensor(ov::element::f16, {c.B, c.Lq, c.Hq, c.E}, d.q));
        req.set_tensor("k_cur", make_tensor(ov::element::f16, cur, d.k_cur));
        req.set_tensor("v_cur", make_tensor(ov::element::f16, cur, d.v_cur));
        req.set_tensor("mask", make_tensor(ov::element::u8, {c.B, c.Hq, ceil_div(c.Lq, c.block), nkb}, d.mask));
        req.set_tensor("write_indices",
                       make_tensor(ov::element::i32, {c.write_indices.size()}, c.write_indices));
        req.infer();
        return {bytes(req.get_output_tensor(0)), bytes(to_host(k_dev)), bytes(to_host(v_dev))};
    }
    void check(bool compressed, bool by_channel) {
        BsaCase one;
        one.Lk_cache = 384;
        one.Lk_cur = 256;
        one.write_indices = {2, 0};
        one.compressed = compressed;
        one.by_channel = by_channel;
        BsaCase other = one;
        other.seed = 21;
        BsaCase two = one;
        two.B = 2;
        const BsaData d0 = make_bsa_data(one), d1 = make_bsa_data(other);
        const auto cat = [](auto a, const auto& b) {
            a.insert(a.end(), b.begin(), b.end());
            return a;
        };
        BsaData d;
        d.q = cat(d0.q, d1.q);
        d.k = cat(d0.k, d1.k);
        d.v = cat(d0.v, d1.v);
        d.k_cur = cat(d0.k_cur, d1.k_cur);
        d.v_cur = cat(d0.v_cur, d1.v_cur);
        d.k_packed = cat(d0.k_packed, d1.k_packed);
        d.v_packed = cat(d0.v_packed, d1.v_packed);
        d.mask = cat(d0.mask, d1.mask);
        const Result r0 = infer(one, d0), r1 = infer(one, d1), r = infer(two, d);
        EXPECT_TRUE(r.k == cat(r0.k, r1.k)) << "key cache";
        EXPECT_TRUE(r.v == cat(r0.v, r1.v)) << "value cache";
        // The attention output of batch b can differ from its single-batch run in the last bits: the two runs are two
        // Lk_cur-length chunks of one Lk_cache+Lk_cur sequence, so the online-softmax accumulator only re-associates.
        EXPECT_EQ(r.out.size(), r0.out.size() + r1.out.size()) << "attention output";
        if (r.out.size() == r0.out.size() + r1.out.size()) {
            const auto same = [](const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
                return std::memcmp(a.data(), b.data(), a.size()) == 0;
            };
            const std::vector<uint8_t> expected = cat(r0.out, r1.out);
            EXPECT_TRUE(same(r.out, expected)) << "attention output (bitwise)";
            if (!same(r.out, expected)) {
                const auto* o = reinterpret_cast<const ov::float16*>(r.out.data());
                const auto* e = reinterpret_cast<const ov::float16*>(expected.data());
                double max_diff = 0.0;
                for (size_t i = 0; i < r.out.size() / sizeof(ov::float16); i++) {
                    max_diff = std::max(max_diff, std::abs(static_cast<double>(o[i]) - static_cast<double>(e[i])));
                }
                EXPECT_LE(max_diff, 2e-2) << "attention output (max abs element difference)";
            }
        }
    }
};

}  // namespace

TEST_F(BsaBatchGpu, CacheWriteFp16) {
    check(false, false);
}

TEST_F(BsaBatchGpu, CacheWriteInt8ByToken) {
    check(true, false);
}

TEST_F(BsaBatchGpu, CacheWriteInt8ByChannel) {
    check(true, true);
}

TEST_F(BlockSparseAttentionGpu, SingleSourcePrefillDense) {
    BsaCase c;
    c.multisource = false;
    run(c);
}

TEST_F(BlockSparseAttentionGpu, SingleSourcePrefillSparseBlockGqa) {
    BsaCase c;
    c.multisource = false;
    c.Hq = 4;
    c.Hkv = 2;
    c.Lq = 256;
    c.Lk = 256;
    // [B=1, Hq=4, 2, 2]: drop one key block per query block row
    c.mask = {1, 0, 1, 1, 0, 1, 1, 1, 1, 1, 1, 0, 1, 0, 0, 1};
    run(c);
}

TEST_F(BlockSparseAttentionGpu, SingleSourceDecode) {
    BsaCase c;
    c.multisource = false;
    c.Lq = 1;
    c.Lk = 512;
    run(c);
}

TEST_F(BlockSparseAttentionGpu, SingleSourceDecodeSparseBlock) {
    BsaCase c;
    c.multisource = false;
    c.Lq = 1;
    c.Lk = 600;  // 5 key blocks of 128, last one partial; 3 split-KV partitions
    // [B=1, Hq=2, 1, 5]: the decode kernel must skip the masked key blocks like the reference
    c.mask = {1, 0, 1, 0, 1, 0, 1, 1, 0, 0};
    run(c);
}

TEST_F(BlockSparseAttentionGpu, SingleSourceDecodeAllMasked) {
    BsaCase c;
    c.multisource = false;
    c.Lq = 1;
    c.Lk = 512;
    c.mask = std::vector<uint8_t>(2 * 4, 0);  // no attended key: zero output, no NaN
    run(c);
}

TEST_F(BlockSparseAttentionGpu, SingleSourceDecodeCausal) {
    BsaCase c;
    c.multisource = false;
    c.causal = true;  // top-left aligned: the single query row only attends key 0
    c.Lq = 1;
    c.Lk = 512;
    run(c);
}

TEST_F(BlockSparseAttentionGpu, SingleSourcePrefillCausal) {
    BsaCase c;
    c.multisource = false;
    c.causal = true;
    c.Lq = 256;
    c.Lk = 256;
    run(c);
}

TEST_F(BlockSparseAttentionGpu, SingleSourcePrefillCausalSparseBlock) {
    BsaCase c;
    c.multisource = false;
    c.causal = true;
    c.Lq = 256;
    c.Lk = 256;
    c.mask = {1, 0, 1, 1, 1, 1, 0, 1};  // [B=1, Hq=2, 2, 2]
    run(c);
}

TEST_F(BlockSparseAttentionGpu, MultiSourceCausalIsRejected) {
    BsaCase c;
    c.causal = true;  // the dual-source kernel has no causal mask: must not be silently ignored
    EXPECT_THROW(compile(make_bsa_model(c)), ov::Exception);
}

// The op and its reference accept a broadcast block_mask (Bm in {1, B}, Hm in {1, Hkv, Hq}). The GPU kernels index
// block_mask as [Bm, Hq] with Bm in {1, B}: a batch-broadcast mask is supported (see the *BroadcastBatchMask* tests),
// a head-broadcast one is reported as unsupported at compile time, so the limit cannot silently change.
TEST_F(BlockSparseAttentionGpu, HeadBroadcastBlockMaskIsRejected) {
    for (const bool multisource : {false, true}) {
        BsaCase c;
        c.multisource = multisource;
        c.mask_heads = 1;  // Hm = 1 with Hq = 2
        EXPECT_NO_THROW(make_bsa_model(c)) << "the op itself accepts a broadcast block_mask";
        EXPECT_THROW(compile(make_bsa_model(c)), ov::Exception) << "multisource=" << multisource;

        BsaCase gqa;
        gqa.multisource = multisource;
        gqa.Hq = 4;
        gqa.Hkv = 2;
        gqa.mask_heads = gqa.Hkv;  // Hm = Hkv != Hq
        EXPECT_NO_THROW(make_bsa_model(gqa)) << "the op itself accepts a per-KV-head block_mask";
        EXPECT_THROW(compile(make_bsa_model(gqa)), ov::Exception) << "gqa multisource=" << multisource;
    }
}

// block_mask of batch 1 (what DraftBlockMask produces) is broadcast across B on the GPU: the result equals the one of
// the mask replicated to every batch element.
TEST_F(BlockSparseAttentionGpu, SingleSourceBroadcastBatchMaskMatchesReplicated) {
    BsaCase c;
    c.multisource = false;
    c.B = 2;
    c.Lq = 256;
    c.Lk = 256;
    c.mask_batch = 1;
    c.mask = {1, 0, 1, 1, 1, 1, 0, 1};  // [Bm=1, Hq=2, 2, 2]
    expect_batch_broadcast_mask_matches_replicated(c);
}

TEST_F(BlockSparseAttentionGpu, DualSourceBroadcastBatchMaskMatchesReplicated) {
    BsaCase c;
    c.B = 2;
    c.Lq = 128;
    c.Lk_cache = 128;
    c.Lk_cur = 256;
    c.mask_batch = 1;
    c.mask = {1, 0, 1, 1, 1, 0};  // [Bm=1, Hq=2, 1, 3]: 1 cache block + 2 cur blocks per head
    expect_batch_broadcast_mask_matches_replicated(c);
}

TEST_F(BlockSparseAttentionGpu, SingleSourceDynamicRuntimeScale) {
    BsaCase c;
    c.multisource = false;
    c.dyn_tokens = true;
    c.has_scale = true;
    run(c);
}

TEST_F(BlockSparseAttentionGpu, MultiSourceDense) {
    run(BsaCase{});
}

TEST_F(BlockSparseAttentionGpu, MultiSourceSparseBlock) {
    BsaCase c;
    c.Lk_cur = 256;
    c.mask = {1, 1, 0, 1, 1, 0};  // 1 cache block + 2 cur blocks per head, skip the last cur block
    run(c);
}

TEST_F(BlockSparseAttentionGpu, MultiSourceRuntimeScaleDynamic) {
    BsaCase c;
    c.has_scale = true;
    c.dyn_tokens = true;
    run(c);
}

TEST_F(BlockSparseAttentionGpu, MultiSourceCacheWrite) {
    BsaCase c;
    c.Lk_cache = 384;
    c.Lk_cur = 256;
    c.write_indices = {2, 0};
    run(c);
}

TEST_F(BlockSparseAttentionGpu, MultiSourceCacheWriteInt8ByToken) {
    BsaCase c;
    c.Lk_cache = 384;
    c.Lk_cur = 256;
    c.write_indices = {2, 0};
    c.compressed = true;
    run(c);
}

TEST_F(BlockSparseAttentionGpu, MultiSourceCacheWriteInt8ByChannel) {
    BsaCase c;
    c.Lk_cache = 384;
    c.Lk_cur = 256;
    c.write_indices = {2, 0};
    c.compressed = true;
    c.by_channel = true;
    run(c);
}

TEST_F(BlockSparseAttentionGpu, MultiSourceCacheWriteInt8DynamicTokens) {
    BsaCase c;
    c.Lk_cache = 384;
    c.Lk_cur = 256;
    c.write_indices = {1, 2};
    c.compressed = true;
    c.by_channel = true;
    c.dyn_tokens = true;
    run(c);
}

// Streaming: two consecutive inferences of one infer request share the same device-resident key / value cache tensors.
// Chunk 1 writes its current key / value into the cache in place, chunk 2 attends over the cache written by chunk 1.
// The value data is chosen so that chunk 2 depends on what chunk 1 wrote and on the slot it was written to: the initial
// value cache is -1, chunk 1 writes +1 into slot 2 and +0.5 into slot 0, slot 1 keeps -1.
TEST_F(BlockSparseAttentionGpu, TwoChunkStreamingKeepsTheWrittenCache) {
    BsaCase c;
    c.Lk_cache = 384;  // 3 cache slots of one 128 token block each
    c.Lk_cur = 256;    // 2 groups, group g is written into slot write_indices[g]
    c.write_indices = {2, 0};
    // Block mask per head over [cache slot 0, 1, 2 | current block 0, 1]:
    // head 0 attends slot 2 and the current block 0, head 1 attends slot 0 and the current block 0.
    c.mask = {0, 0, 1, 1, 0, 1, 0, 0, 1, 0};
    const size_t nkb = 5;
    const size_t group_elems = c.Lk_cur / c.write_indices.size() * c.Hkv * c.E;
    const auto fill = [&](std::vector<ov::float16>& v, size_t first, float value) {
        std::fill_n(v.begin() + first, group_elems, ov::float16(value));
    };

    auto d1 = make_bsa_data(c);
    std::fill(d1.v.begin(), d1.v.end(), ov::float16(-1.0f));
    fill(d1.v_cur, 0, 1.0f);
    fill(d1.v_cur, group_elems, 0.5f);
    BsaCase c2 = c;
    c2.seed = 7;
    auto d2 = make_bsa_data(c2);
    fill(d2.v_cur, 0, 0.0f);
    fill(d2.v_cur, group_elems, 0.75f);
    const std::vector<int32_t> write_chunk1 = c.write_indices, write_chunk2 = {1, 2};

    auto compiled = compile(make_bsa_model(c));
    auto req = compiled.create_infer_request();
    const ov::Shape cache_shape{c.B, c.Lk_cache, c.Hkv, c.E}, cur_shape{c.B, c.Lk_cur, c.Hkv, c.E};
    const auto k_dev = device_tensor(compiled, make_tensor(ov::element::f16, cache_shape, d1.k));
    const auto v_dev = device_tensor(compiled, make_tensor(ov::element::f16, cache_shape, d1.v));
    req.set_tensor("k_cache", k_dev);
    req.set_tensor("v_cache", v_dev);

    // The expected cache content is tracked on the host.
    auto k_host = d1.k, v_host = d1.v;
    const auto set_chunk = [&](const BsaData& d, const std::vector<int32_t>& indices) {
        req.set_tensor("q", make_tensor(ov::element::f16, {c.B, c.Lq, c.Hq, c.E}, d.q));
        req.set_tensor("k_cur", make_tensor(ov::element::f16, cur_shape, d.k_cur));
        req.set_tensor("v_cur", make_tensor(ov::element::f16, cur_shape, d.v_cur));
        req.set_tensor("mask", make_tensor(ov::element::u8, {c.B, c.Hq, ceil_div(c.Lq, c.block), nkb}, d.mask));
        req.set_tensor("write_indices", make_tensor(ov::element::i32, {indices.size()}, indices));
    };
    const auto write_back = [&](const BsaData& d, const std::vector<int32_t>& indices) {
        for (size_t g = 0; g < indices.size(); g++) {
            const size_t slot = static_cast<size_t>(indices[g]);
            std::copy_n(d.k_cur.begin() + g * group_elems, group_elems, k_host.begin() + slot * group_elems);
            std::copy_n(d.v_cur.begin() + g * group_elems, group_elems, v_host.begin() + slot * group_elems);
        }
    };
    const auto expect_cache = [&](const char* after) {
        const auto k = to_host(k_dev), v = to_host(v_dev);
        ASSERT_EQ(k.get_byte_size(), k_host.size() * sizeof(ov::float16));
        ASSERT_EQ(0, std::memcmp(k.data(), k_host.data(), k.get_byte_size())) << "key cache after " << after;
        ASSERT_EQ(0, std::memcmp(v.data(), v_host.data(), v.get_byte_size())) << "value cache after " << after;
    };

    set_chunk(d1, write_chunk1);
    req.infer();
    ASSERT_NO_FATAL_FAILURE(expect_close(req.get_output_tensor(0), bsa_reference(c, d1), 2e-2f));
    write_back(d1, write_chunk1);
    ASSERT_NO_FATAL_FAILURE(expect_cache("chunk 1"));

    // Chunk 2 reads the cache as written by chunk 1. The result computed from the stale cache differs clearly, so the
    // comparison below is sensitive to the write of chunk 1.
    d2.k = k_host;
    d2.v = v_host;
    auto stale = d2;
    stale.k = d1.k;
    stale.v = d1.v;
    const auto expected = bsa_reference(c, d2), stale_expected = bsa_reference(c, stale);
    float max_gap = 0.f;
    for (size_t i = 0; i < expected.size(); i++) {
        max_gap = std::max(max_gap, std::abs(static_cast<float>(expected[i]) - static_cast<float>(stale_expected[i])));
    }
    ASSERT_GT(max_gap, 0.2f);

    set_chunk(d2, write_chunk2);
    req.infer();
    ASSERT_NO_FATAL_FAILURE(expect_close(req.get_output_tensor(0), expected, 2e-2f));
    write_back(d2, write_chunk2);
    ASSERT_NO_FATAL_FAILURE(expect_cache("chunk 2"));
}

// key_cache / value_cache are INOUT arguments of the cache write stages: the GPU plugin fails the compilation when the
// write would not reach the caller's tensor, instead of silently losing it.
// An f32 model gets Convert operations to f16 in front of the caches: the kernel would write a temporary copy.
TEST_F(BlockSparseAttentionGpu, CacheWriteToConvertedCacheIsRejected) {
    BsaCase c;
    c.Lk_cache = 384;
    c.Lk_cur = 256;
    c.write_indices = {2, 0};
    c.data_et = ov::element::f32;
    EXPECT_NO_THROW(make_bsa_model(c));
    try {
        compile(make_bsa_model(c));
        ADD_FAILURE() << "an f32 cache that is converted before the kernel is accepted for the in-place write";
    } catch (const ov::Exception& e) {
        EXPECT_NE(std::string(e.what()).find("written in place"), std::string::npos) << e.what();
    }
    // The same f32 model without the write-back is fine: the conversion itself is not the problem
    BsaCase read_only = c;
    read_only.write_indices.clear();
    EXPECT_NO_THROW(compile(make_bsa_model(read_only)));
}

// A cache produced by another operation is a temporary tensor: the write would not reach any Parameter or Variable.
TEST_F(BlockSparseAttentionGpu, CacheWriteToNonParameterCacheIsRejected) {
    BsaCase c;
    c.Lk_cache = 384;
    c.Lk_cur = 256;
    c.write_indices = {2, 0};
    c.relu_cache = true;
    EXPECT_NO_THROW(make_bsa_model(c));
    try {
        compile(make_bsa_model(c));
        ADD_FAILURE() << "a cache produced by a Relu is accepted for the in-place write";
    } catch (const ov::Exception& e) {
        EXPECT_NE(std::string(e.what()).find("written in place"), std::string::npos) << e.what();
    }
    // Without the write-back the cache is only read and may come from any operation
    BsaCase read_only = c;
    read_only.write_indices.clear();
    EXPECT_NO_THROW(compile(make_bsa_model(read_only)));
}

// key_cache / value_cache are INOUT arguments: the kernel writes the memory the plugin uses for them. A tensor that
// the plugin has to copy into a separate device buffer (a plain host tensor) would silently lose the write, so infer()
// rejects it. A RemoteTensor and a USM host tensor of the compiled model's context are used directly.
TEST_F(BlockSparseAttentionGpu, CacheWriteToPlainHostTensorIsRejected) {
    BsaCase c;
    c.Lk_cache = 384;
    c.Lk_cur = 256;
    c.write_indices = {2, 0};
    const auto d = make_bsa_data(c);
    auto compiled = compile(make_bsa_model(c));
    const ov::Shape cache_shape{c.B, c.Lk_cache, c.Hkv, c.E};
    const auto k_init = make_tensor(ov::element::f16, cache_shape, d.k);
    const auto v_init = make_tensor(ov::element::f16, cache_shape, d.v);

    {  // plain host tensors: copied by the plugin, the write would be lost
        auto req = compiled.create_infer_request();
        set_write_back_inputs(req, c, d);
        req.set_tensor("k_cache", k_init);
        req.set_tensor("v_cache", v_init);
        try {
            req.infer();
            ADD_FAILURE() << "a plain host tensor bound to an in-place written cache is accepted";
        } catch (const ov::Exception& e) {
            const std::string message = e.what();
            EXPECT_NE(message.find("_cache"), std::string::npos) << message;  // names the input, e.g. parameter:v_cache
            EXPECT_NE(message.find("copied"), std::string::npos) << message;
        }
    }
    {  // RemoteTensor: used directly, the write is visible
        auto req = compiled.create_infer_request();
        set_write_back_inputs(req, c, d);
        const auto k_dev = device_tensor(compiled, k_init);
        const auto v_dev = device_tensor(compiled, v_init);
        req.set_tensor("k_cache", k_dev);
        req.set_tensor("v_cache", v_dev);
        ASSERT_NO_THROW(req.infer());
        check_cache_write(c, d, to_host(k_dev), to_host(v_dev));
    }
    {  // USM host tensor of the compiled model's context: shared with the device, the write is visible
        auto req = compiled.create_infer_request();
        set_write_back_inputs(req, c, d);
        auto context = compiled.get_context();
        auto k_usm = context.create_host_tensor(ov::element::f16, cache_shape);
        auto v_usm = context.create_host_tensor(ov::element::f16, cache_shape);
        k_init.copy_to(k_usm);
        v_init.copy_to(v_usm);
        req.set_tensor("k_cache", k_usm);
        req.set_tensor("v_cache", v_usm);
        ASSERT_NO_THROW(req.infer());
        check_cache_write(c, d, k_usm, v_usm);
    }
}

// topk and valid_slots are Constants, a fully populated uncompressed ring.
TEST_F(DraftBlockMaskGpu, StaticConstantTopkAndValidSlots) {
    run(DbmCase{});
}

// LEGACY WORKAROUND: the same node with the ignored 7th input of an upgraded legacy IR compiles and gives the same
// mask as the 6-input node.
TEST_F(DraftBlockMaskGpu, LegacySeqlenInputCompilesAndIsIgnored) {
    DbmCase c;
    c.legacy_seqlen = true;
    run(c);
    c.dyn_tokens = true;
    run(c);
}

TEST_F(DraftBlockMaskGpu, DynamicRuntimeTopk) {
    DbmCase c;
    c.dyn_tokens = true;
    c.runtime_topk = true;
    run(c);
}

TEST_F(DraftBlockMaskGpu, MultiSourceDense) {
    DbmCase c;
    c.num_slots = 2;
    c.windows_per_slot = 6;
    run(c);
}

TEST_F(DraftBlockMaskGpu, UncompressedRuntimeValidSlots) {
    DbmCase c;
    c.runtime_valid_slots = true;
    c.valid_slots = 1;  // one of three ring slots holds history
    run(c);
}

TEST_F(DraftBlockMaskGpu, MultiSourceInt8ValidSlots) {
    DbmCase c;
    c.runtime_topk = true;
    c.runtime_valid_slots = true;
    c.valid_slots = 3;
    c.compressed = true;
    c.dyn_tokens = true;
    run(c);
}

TEST_F(DraftBlockMaskGpu, MultiSourceInt8ValidSlotsZero) {
    DbmCase c;
    c.runtime_topk = true;
    c.runtime_valid_slots = true;
    c.valid_slots = 0;  // warm-up: the cache pooling stage is skipped
    c.compressed = true;
    c.dyn_tokens = true;
    run(c);
}

// P5: a dynamic ring whose slots are only partially valid computes exactly the mask its static-ring twin computes for the
// same data and the same valid_slots. Both rings are built from one loop over the ring windows, so the poison of the
// invalid slots covers the same window count in both graphs -- only the graph's ring extent differs (dynamic vs static).
TEST_F(DraftBlockMaskGpu, DynamicRingPartiallyValidMatchesTheStaticPath) {
    for (const bool compressed : {false, true}) {
        for (const int64_t first_step : {1, 2}) {
            SCOPED_TRACE(std::string(compressed ? "u8 ring" : "f16 ring") + ", first valid_slots " +
                         std::to_string(first_step));
            const std::vector<int64_t> steps{first_step, 0, 2, 3};
            DbmCase c;
            c.dyn_tokens = true;
            c.compressed = compressed;
            c.runtime_valid_slots = true;
            c.poison_invalid = true;
            c.valid_sequence = steps;
            std::vector<ov::Tensor> dynamic_masks;
            c.capture = &dynamic_masks;
            run(c);  // asserts every step against the reference, and records the masks
            ASSERT_EQ(dynamic_masks.size(), steps.size());

            // The static twin: the same case with the ring extent known at compile time.
            DbmCase fixed = c;
            fixed.dyn_tokens = false;
            std::vector<ov::Tensor> static_masks;
            fixed.capture = &static_masks;
            run(fixed);
            ASSERT_EQ(static_masks.size(), steps.size());
            for (size_t i = 0; i < steps.size(); i++) {
                SCOPED_TRACE("step " + std::to_string(i));
                EXPECT_EQ(dynamic_masks[i].get_shape(), static_masks[i].get_shape());
                expect_same_tensor(dynamic_masks[i], static_masks[i]);
            }
            // A partially valid ring really is partially masked: the steps do not all produce one mask.
            bool differs = false;
            for (size_t i = 1; i < dynamic_masks.size(); i++) {
                differs |= std::memcmp(dynamic_masks[i].data(),
                                       dynamic_masks[0].data(),
                                       dynamic_masks[i].get_byte_size()) != 0;
            }
            EXPECT_TRUE(differs) << "the valid_slots sequence must move the mask";
        }
    }
}

// P5: the ring length itself changes between two infers of ONE request (not only valid_slots). The stages are built once
// from the dynamic shape and reused, so the ring length must reach the kernels as a dispatch scalar: every step below is
// checked against the reference computed for that step's own Nk_ring, and the mask of a shortened ring must stop growing
// with the windows the longer ring had.
TEST_F(DraftBlockMaskGpu, DynamicRingLengthChangesOnOneRequest) {
    for (const bool compressed : {false, true}) {
        DbmCase c;
        c.dyn_tokens = true;
        c.compressed = compressed;
        c.hw = 2;
        c.seqlen = 2;
        c.num_slots = 2;
        c.windows_per_slot = 2;  // Nk_ring = 4 windows, split into 4 x 1-window steps below
        c.k_cur_groups = 1;
        c.runtime_valid_slots = true;
        // A different ring length per step, on the same infer request: Nk (= Nk_ring + Nk_cur) is the output's last dim.
        // Every length is a whole number of the node's ring slots: the provider dispatches one work item per ring window
        // and asserts the ring is slot-counted at run time, so that rule (not the shape inference) bounds the values.
        std::vector<size_t> lengths{4, 2, 4, 0, 2, 4};
        c.length_sequence = lengths;
        c.valid_sequence.assign(lengths.size(), static_cast<int64_t>(c.num_slots));
        std::vector<ov::Tensor> masks;
        c.capture = &masks;
        run(c);
        ASSERT_EQ(masks.size(), lengths.size());
        const size_t nk_cur = c.k_cur_groups * c.hw;
        for (size_t i = 0; i < lengths.size(); i++) {
            SCOPED_TRACE(std::string(compressed ? "u8 ring" : "f16 ring") + ", Nk_ring=" +
                         std::to_string(lengths[i]));
            ASSERT_EQ(masks[i].get_shape(), (ov::Shape{1, c.num_heads, c.seqlen * c.hw, lengths[i] + nk_cur}));
        }
    }
}

// The ring length is dynamic, so the stages are built once and reused for every later shape: a value that changes between
// two infers must still mask the ring windows it leaves invalid.
TEST_F(DraftBlockMaskGpu, DynamicRingPartiallyValid) {
    DbmCase c;
    c.dyn_tokens = true;
    c.runtime_valid_slots = true;
    c.poison_invalid = true;
    c.valid_sequence = {1, 0, 2, 3, 1};
    run(c);
}

TEST_F(DraftBlockMaskGpu, DynamicInt8RingPartiallyValid) {
    DbmCase c;
    c.dyn_tokens = true;
    c.compressed = true;
    c.runtime_valid_slots = true;
    c.poison_invalid = true;
    c.valid_sequence = {0, 1, 3, 2};
    run(c);
}

// valid_slots outside [0, num_slots] is clamped on the device: below 0 masks the whole ring, above num_slots keeps it.
TEST_F(DraftBlockMaskGpu, ValidSlotsOutOfRangeIsClamped) {
    DbmCase c;
    c.dyn_tokens = true;
    c.runtime_valid_slots = true;
    c.poison_invalid = true;
    c.valid_sequence = {-1, 4, 0, 3};
    run(c);
}

TEST_F(DraftBlockMaskGpu, MultiSourceInt8ByChannelValidSlots) {
    DbmCase c;
    c.runtime_topk = true;
    c.runtime_valid_slots = true;
    c.compressed = true;
    c.by_channel = true;
    c.block_s = 16;
    c.hw = 2;
    c.seqlen = 1;
    c.num_slots = 2;
    c.windows_per_slot = 1;
    c.valid_slots = 2;
    c.topk = 2;
    c.dyn_tokens = true;
    run(c);
}

// valid_slots of i32 has its own element width (VALID_SLOTS_I64=0): the value is still read, clamped and applied.
TEST_F(DraftBlockMaskGpu, I32ValidSlots) {
    DbmCase c;
    c.dyn_tokens = true;
    c.runtime_valid_slots = true;
    c.valid_slots_type = ov::element::i32;
    c.poison_invalid = true;
    c.valid_sequence = {1, 0, 3};
    run(c);
}

// An empty ring (Nk_ring == 0): there is no ring window to pool, so the ring pooling stage would run with a zero-sized
// work group, and the mask must not depend on what such a launch does. The cases below cover the two runs a streaming
// caller makes at cache chunk 0: an all-masked warm-up (no valid slot yet) and the first real mask.
TEST_F(DraftBlockMaskGpu, EmptyRing) {
    DbmCase c;
    c.windows_per_slot = 0;
    c.runtime_valid_slots = true;
    c.valid_slots = 0;
    run(c);
    c.valid_slots = 2;  // hw == 2: every cur window valid
    run(c);
    run(c);
}

// The bridged single-source legacy IR has its empty ring as a zero-sized Constant, not as a Parameter.
TEST_F(DraftBlockMaskGpu, EmptyConstantRing) {
    DbmCase c;
    c.windows_per_slot = 0;
    run(c);  // skips without a suitable GPU and creates m_core
    if (IsSkipped()) {
        return;
    }
    constexpr int64_t H = 2, block_s = 16, Nq = 4, Nk = 4, HW = 2;
    constexpr size_t D = 32;
    auto q = param(ov::element::f16, {Nq, block_s, static_cast<int64_t>(D)}, "q");
    auto k_ring = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{0, block_s, D}, {0});
    auto k_cur = param(ov::element::f16, {Nk, block_s, static_cast<int64_t>(D)}, "k_cur");
    auto local_mask = param(ov::element::u8, {HW, HW}, "local_mask");
    auto topk = param(ov::element::i64, {1}, "topk");
    auto valid_slots = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{}, {1});
    auto op = std::make_shared<DraftBlockMask>(q, k_ring, k_cur, local_mask, topk, valid_slots, H, 1);
    auto compiled = compile(std::make_shared<ov::Model>(ov::OutputVector{op->output(0)},
                                                        ov::ParameterVector{q, k_cur, local_mask, topk}));

    const auto q_data = random_f16(Nq * block_s * D, 11);
    const auto k_data = random_f16(Nk * block_s * D, 12);
    std::vector<uint8_t> mask_data{1, 0, 1, 1};
    auto req = compiled.create_infer_request();
    req.set_tensor("q", make_tensor(ov::element::f16, {Nq, block_s, D}, q_data));
    req.set_tensor("k_cur", make_tensor(ov::element::f16, {Nk, block_s, D}, k_data));
    req.set_tensor("local_mask", make_tensor(ov::element::u8, {HW, HW}, mask_data));
    req.set_tensor("topk", make_tensor(ov::element::i64, {1}, std::vector<int64_t>{1}));
    req.infer();

    std::vector<char> ref(H * Nq * Nk);
    const std::vector<char> mask_ref(mask_data.begin(), mask_data.end());
    ov::op::extension::reference::draft_block_mask<ov::float16>(q_data.data(), k_data.data(), mask_ref.data(), ref.data(),
                                                                Nq, Nk, block_s, D, H, HW, Nq / HW, 1, 1, 0, 1);
    expect_equal_mask(req.get_output_tensor(0), ref);
}

// ------------------------------------------------------------------------------------------------------------------
// PyTorch golden fixtures (src/extension/tools/generate_flashvsr_golden.py -> flashvsr_pytorch_golden.hpp)
// ------------------------------------------------------------------------------------------------------------------

namespace {

namespace golden = ov::extension::test::golden;

struct GoldenMetrics {
    double cosine;
    double mean_abs;
    double max_abs;
};

template <size_t N>
std::vector<ov::float16> golden_f16(const uint16_t (&bits)[N]) {
    std::vector<ov::float16> v(N);
    for (size_t i = 0; i < N; i++) {
        v[i] = ov::float16::from_bits(bits[i]);
    }
    return v;
}

template <size_t N>
std::vector<uint8_t> golden_u8(const uint8_t (&data)[N]) {
    return std::vector<uint8_t>(data, data + N);
}

// out: f16 device result, ref: float PyTorch result.
template <size_t N>
GoldenMetrics golden_metrics(const ov::Tensor& out, const float (&ref)[N]) {
    GoldenMetrics m{0.0, 0.0, 0.0};
    if (out.get_size() != N || out.get_element_type() != ov::element::f16) {
        ADD_FAILURE() << "unexpected output size " << out.get_size() << " or type " << out.get_element_type();
        return m;
    }
    const auto* o = out.data<const ov::float16>();
    double dot = 0.0, na = 0.0, nb = 0.0, sum_abs = 0.0;
    for (size_t i = 0; i < N; i++) {
        const double a = static_cast<double>(static_cast<float>(o[i]));
        const double b = static_cast<double>(ref[i]);
        dot += a * b;
        na += a * a;
        nb += b * b;
        const double d = std::abs(a - b);
        sum_abs += d;
        m.max_abs = std::max(m.max_abs, d);
    }
    m.cosine = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-30);
    m.mean_abs = sum_abs / static_cast<double>(N);
    return m;
}

void print_golden_metrics(const std::string& name, const GoldenMetrics& m) {
    std::cout << "[golden] " << name << ": cosine=" << m.cosine << " mean_abs=" << m.mean_abs
              << " max_abs=" << m.max_abs << std::endl;
}

void expect_golden_metrics(const GoldenMetrics& m) {
    EXPECT_GE(m.cosine, 0.999);
    EXPECT_LE(m.mean_abs, 1e-2);
    EXPECT_LE(m.max_abs, 5e-2);
}

BsaCase golden_cache_write_case(bool by_channel) {
    BsaCase c;
    c.B = 1;
    c.Lq = 128;
    c.Lk_cache = 256;
    c.Lk_cur = 128;
    c.Hq = 1;
    c.Hkv = 1;
    c.E = 64;
    c.block = 128;
    c.compressed = true;
    c.by_channel = by_channel;
    c.write_indices = {0};
    return c;
}

// Two consecutive chunks on the same persistent int8 cache RemoteTensors (INOUT arguments).
void run_golden_cache_write_two_chunk(ov::CompiledModel& compiled, bool by_channel) {
    const auto c = golden_cache_write_case(by_channel);
    const auto k0 = golden_f16(golden::kCwCacheK0);
    const auto v0 = golden_f16(golden::kCwCacheV0);
    const auto k_packed = by_channel ? quantize_cache_packed_by_channel(k0, c.Lk_cache, c.Hkv, c.E)
                                     : quantize_cache_packed(k0, c.Lk_cache, c.Hkv, c.E);
    const auto v_packed = quantize_cache_packed(v0, c.Lk_cache, c.Hkv, c.E);
    const size_t k_last =
        static_cast<size_t>(BlockSparseAttentionWithCacheWrite::get_packed_cache_last_dim(c.E, true, by_channel));
    const size_t v_last =
        static_cast<size_t>(BlockSparseAttentionWithCacheWrite::get_packed_cache_last_dim(c.E, true, false));
    const ov::Shape k_shape{c.B, c.Lk_cache, c.Hkv, k_last}, v_shape{c.B, c.Lk_cache, c.Hkv, v_last};

    auto context = compiled.get_context();
    auto k_dev = context.create_tensor(ov::element::u8, k_shape);
    auto v_dev = context.create_tensor(ov::element::u8, v_shape);
    k_dev.copy_from(make_tensor(ov::element::u8, k_shape, k_packed));
    v_dev.copy_from(make_tensor(ov::element::u8, v_shape, v_packed));

    auto req = compiled.create_infer_request();
    req.set_tensor("k_cache", k_dev);
    req.set_tensor("v_cache", v_dev);

    const size_t nkb = ceil_div(c.Lk_cache, c.block) + ceil_div(c.Lk_cur, c.block);
    const ov::Shape cur_shape{c.B, c.Lk_cur, c.Hkv, c.E};
    const auto run_chunk = [&](const std::vector<ov::float16>& q,
                               const std::vector<ov::float16>& k_cur,
                               const std::vector<ov::float16>& v_cur,
                               const std::vector<uint8_t>& mask,
                               int32_t write_index) {
        const std::vector<int32_t> wi{write_index};
        req.set_tensor("q", make_tensor(ov::element::f16, {c.B, c.Lq, c.Hq, c.E}, q));
        req.set_tensor("k_cur", make_tensor(ov::element::f16, cur_shape, k_cur));
        req.set_tensor("v_cur", make_tensor(ov::element::f16, cur_shape, v_cur));
        req.set_tensor("mask", make_tensor(ov::element::u8, {c.B, c.Hq, ceil_div(c.Lq, c.block), nkb}, mask));
        req.set_tensor("write_indices", make_tensor(ov::element::i32, {wi.size()}, wi));
        req.infer();
    };

    run_chunk(golden_f16(golden::kCwQ1),
              golden_f16(golden::kCwKCur1),
              golden_f16(golden::kCwVCur1),
              golden_u8(golden::kCwMask1),
              0);
    const auto m1 = golden_metrics(req.get_output_tensor(0), golden::kCwOut1);

    run_chunk(golden_f16(golden::kCwQ2),
              golden_f16(golden::kCwKCur2),
              golden_f16(golden::kCwVCur2),
              golden_u8(golden::kCwMask2),
              1);
    const auto m2 = golden_metrics(req.get_output_tensor(0), golden::kCwOut2);

    const std::string tag = by_channel ? "CacheWrite int8 by_channel" : "CacheWrite int8 by_token";
    print_golden_metrics(tag + " chunk1", m1);
    print_golden_metrics(tag + " chunk2", m2);
    expect_golden_metrics(m1);
    expect_golden_metrics(m2);
    EXPECT_LE(m2.mean_abs, std::max(2.0 * m1.mean_abs, 1e-3)) << "chunk 2 error grows beyond 2x chunk 1";
}

}  // namespace

TEST_F(FlashVsrOpsGpu, PyTorchGolden_BlockSparseAttentionFp16) {
    BsaCase c;
    c.multisource = false;
    c.B = 1;
    c.Lq = 128;
    c.Lk = 256;
    c.Hq = 1;
    c.Hkv = 1;
    c.E = 64;
    c.block = 128;
    auto compiled = compile(make_bsa_model(c));
    auto req = compiled.create_infer_request();
    req.set_tensor("q", make_tensor(ov::element::f16, {c.B, c.Lq, c.Hq, c.E}, golden_f16(golden::kBsaFp16Q)));
    req.set_tensor("k", make_tensor(ov::element::f16, {c.B, c.Lk, c.Hkv, c.E}, golden_f16(golden::kBsaFp16K)));
    req.set_tensor("v", make_tensor(ov::element::f16, {c.B, c.Lk, c.Hkv, c.E}, golden_f16(golden::kBsaFp16V)));
    req.set_tensor("mask",
                   make_tensor(ov::element::u8,
                               {c.B, c.Hq, ceil_div(c.Lq, c.block), ceil_div(c.Lk, c.block)},
                               golden_u8(golden::kBsaFp16Mask)));
    req.infer();
    const auto m = golden_metrics(req.get_output_tensor(0), golden::kBsaFp16Out);
    print_golden_metrics("BlockSparseAttention fp16", m);
    expect_golden_metrics(m);
}

TEST_F(FlashVsrOpsGpu, PyTorchGolden_CacheWriteInt8ByTokenTwoChunkStreaming) {
    auto compiled = compile(make_bsa_model(golden_cache_write_case(false)));
    ASSERT_NO_FATAL_FAILURE(run_golden_cache_write_two_chunk(compiled, false));
}

TEST_F(FlashVsrOpsGpu, PyTorchGolden_CacheWriteInt8ByChannelTwoChunkStreaming) {
    auto compiled = compile(make_bsa_model(golden_cache_write_case(true)));
    ASSERT_NO_FATAL_FAILURE(run_golden_cache_write_two_chunk(compiled, true));
}

TEST_F(FlashVsrOpsGpu, PyTorchGolden_DraftBlockMaskDualSourceValidSlots) {
    constexpr size_t H = 2, hd = 64, D = H * hd, block_s = 8, Nq = 4, Nk_ring = 8, Nk_cur = 4, HW = 2;
    constexpr size_t Nk = Nk_ring + Nk_cur;
    constexpr int64_t num_slots = 4, valid_slots = 2, topk = 3;

    auto q = param(ov::element::f16, {Nq, block_s, D}, "q");
    auto k = param(ov::element::f16, {Nk_ring, block_s, D}, "k");
    auto k_cur = param(ov::element::f16, {Nk_cur, block_s, D}, "k_cur");
    auto mask = param(ov::element::u8, {HW, HW}, "local_mask");
    auto topk_in = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {topk});
    auto valid_in = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {valid_slots});
    auto op = std::make_shared<DraftBlockMask>(q,
                                               k,
                                               k_cur,
                                               mask,
                                               topk_in,
                                               valid_in,
                                               static_cast<int64_t>(H),
                                               num_slots,
                                               DraftBlockMask::kLayoutUncompressed);
    auto compiled = compile(std::make_shared<ov::Model>(ov::OutputVector{op}, ov::ParameterVector{q, k, k_cur, mask}));

    auto req = compiled.create_infer_request();
    req.set_tensor("q", make_tensor(ov::element::f16, {Nq, block_s, D}, golden_f16(golden::kDbmQ)));
    req.set_tensor("k", make_tensor(ov::element::f16, {Nk_ring, block_s, D}, golden_f16(golden::kDbmKRing)));
    req.set_tensor("k_cur", make_tensor(ov::element::f16, {Nk_cur, block_s, D}, golden_f16(golden::kDbmKCur)));
    req.set_tensor("local_mask", make_tensor(ov::element::u8, {HW, HW}, golden_u8(golden::kDbmLocalMask)));
    req.infer();

    const auto out = req.get_output_tensor(0);
    ASSERT_EQ(out.get_shape(), (ov::Shape{1, H, Nq, Nk}));
    ASSERT_EQ(out.get_byte_size(), sizeof(golden::kDbmExpectedMask));
    const auto* o = static_cast<const uint8_t*>(out.data());
    for (size_t i = 0; i < sizeof(golden::kDbmExpectedMask); i++) {
        ASSERT_EQ(static_cast<int>(o[i]), static_cast<int>(golden::kDbmExpectedMask[i])) << "index " << i;
    }
}

// ------------------------------------------------------------------------------------------------------------------
// P0: the shapes of the real FlashVSR graph (remote v57/e2e/bundle_pi/dit.xml). The attention op writes its target
// cache in place and the DraftBlockMask node is read from an IR whose shapes are partly dynamic. The shapes below are
// reconstructed exactly as that IR writes them; the test pins down that the node is ACCEPTED (so a GPU model of this
// graph cannot fail with "does not support this node" over the DraftBlockMask geometry) and that the mask it computes
// is the batch-1 slice the attention node broadcasts over.
// ------------------------------------------------------------------------------------------------------------------
namespace {

const ov::Dimension dyn{};

std::shared_ptr<ov::op::v0::Parameter> ir_param(const ov::element::Type& type, const ov::PartialShape& shape, const char* name) {
    auto p = std::make_shared<ov::op::v0::Parameter>(type, shape);
    p->set_friendly_name(name);
    p->output(0).set_names({name});
    return p;
}

// The DraftBlockMask node of the real dit.xml, with the IR's own geometry, run against the host reference. Lk_cache is
// 384 tokens -- 3 ring windows, divisible by num_slots 3 -- and the IR's runtime topk / valid_slots are bound as i64
// rank-1 tensors. Step 0 leaves one valid slot and the ring its original values, step 1 the whole ring and one window
// rewritten: the mask must move, and each step must equal the reference of that step.
void run_dit_dbm_steps(ov::Core& core) {
    constexpr int64_t H = 12, E = 128, block_s = 128;
    constexpr int64_t Lk_cache = 384, Nq = 2, Nk_cur = 3, HW = 1, num_slots = 3;
    constexpr size_t D = static_cast<size_t>(H * E);
    const int64_t Nk_ring = Lk_cache / block_s;
    // The ring carries the window tokens in the BY_CHANNEL layout the IR's cache_k.0 Parameter has: 128 channels + one
    // (f16 scale, f16 zero point) pair per channel per 16-token group of 160.
    const int64_t k_last = BlockSparseAttentionWithCacheWrite::get_packed_cache_last_dim(E, true, true);
    ASSERT_EQ(k_last, 160);

    auto q = param(ov::element::f16, {dim(true, Nq), block_s, static_cast<int64_t>(D)}, "q");
    auto k_ring = param(ov::element::u8, {1, dim(true, Lk_cache), H, k_last}, "k_ring");
    auto k_cur = param(ov::element::f16, {dim(true, Nk_cur), block_s, static_cast<int64_t>(D)}, "k_cur");
    auto local_mask = param(ov::element::u8, {dim(true, HW), dim(true, HW)}, "local_mask");
    auto topk = param(ov::element::i64, {1}, "topk");
    auto valid_slots = param(ov::element::i64, {1}, "valid_slots");
    auto op = std::make_shared<DraftBlockMask>(q, k_ring, k_cur, local_mask, topk, valid_slots, H, num_slots,
                                               DraftBlockMask::kLayoutU8ByChannel);
    EXPECT_EQ(op->get_output_partial_shape(0), (ov::PartialShape{1, H, dim(true, Nq), dim(true, Nk_ring + Nk_cur)}));
    const std::shared_ptr<const ov::Model> model = std::make_shared<const ov::Model>(
        ov::OutputVector{op->output(0)},
        ov::ParameterVector{q, k_ring, k_cur, local_mask, topk, valid_slots});
    auto compiled = core.compile_model(model, "GPU", ov::AnyMap{});

    // Key/value rows are scale * (q + 2 * k): the scores live away from exp() underflow and the mask stays dense.
    const auto q_data = random_f16(static_cast<size_t>(Nq * block_s) * D, 5);
    auto k_cur_data = random_f16(static_cast<size_t>(Nk_cur * block_s) * D, 6);
    for (size_t i = 0; i < k_cur_data.size(); i++) {
        k_cur_data[i] = ov::float16(0.5f * (static_cast<float>(q_data[i % q_data.size()]) +
                                            2.0f * static_cast<float>(k_cur_data[i])));
    }
    // HW = 1: the local window keeps every key column.
    const std::vector<uint8_t> mask_data(static_cast<size_t>(HW * HW), 1);
    std::vector<ov::float16> k_data = random_f16(static_cast<size_t>(Nk_ring * block_s) * D, 7);
    for (size_t i = 0; i < k_data.size(); i++) {
        k_data[i] = ov::float16(0.5f * (static_cast<float>(q_data[i % q_data.size()]) + 2.0f * static_cast<float>(k_data[i])));
    }
    std::mt19937 gen(9);
    std::uniform_int_distribution<int> byte(0, 255);
    // One ring window's real values, as keys pointing at their own query windows like the rest of the ring.
    const auto write_window = [&](size_t w) {
        for (size_t i = 0; i < block_s * D; i++) {
            const float qv = static_cast<float>(q_data[i % q_data.size()]);
            k_data[w * block_s * D + i] = ov::float16(0.5f * (qv + 2.0f * static_cast<float>(byte(gen)) / 255.0f));
        }
    };

    // The packed cache of the ring as it feeds the kernels, and as the reference dequantizes it.
    const auto pack = [&]() {
        return quantize_cache_packed_by_channel(k_data, static_cast<size_t>(Lk_cache), static_cast<size_t>(H), E);
    };
    const auto quantized = [&](const std::vector<uint8_t>& packed) {
        return dequantize_cache_packed_by_channel(packed, static_cast<size_t>(Lk_cache), static_cast<size_t>(H), E);
    };
    auto k_packed = pack();
    auto k_deq = quantized(k_packed);
    std::vector<ov::Tensor> masks;

    auto req = compiled.create_infer_request();
    req.set_tensor("q", make_tensor(ov::element::f16, {Nq, block_s, static_cast<size_t>(D)}, q_data));
    req.set_tensor("k_cur", make_tensor(ov::element::f16, {Nk_cur, block_s, static_cast<size_t>(D)}, k_cur_data));
    req.set_tensor("local_mask", make_tensor(ov::element::u8, {static_cast<size_t>(HW), static_cast<size_t>(HW)}, mask_data));
    req.set_tensor("topk", make_tensor(ov::element::i64, {1}, std::vector<int64_t>{2}));

    const auto step = [&](int64_t slots) {
        req.set_tensor("k_ring", make_tensor(ov::element::u8,
                                             {1, static_cast<size_t>(Lk_cache), static_cast<size_t>(H),
                                              static_cast<size_t>(k_last)},
                                             k_packed));
        req.set_tensor("valid_slots", make_tensor(ov::element::i64, {1}, std::vector<int64_t>{slots}));
        req.infer();
        // valid_slots is clamped to [0, num_slots] on the device; windows_per_slot is 3 / 3 = 1.
        const size_t clamped = static_cast<size_t>(std::min<int64_t>(std::max<int64_t>(slots, 0), num_slots));
        std::vector<ov::float16> k_step(k_deq);
        k_step.insert(k_step.end(), k_cur_data.begin(), k_cur_data.end());
        std::vector<char> ref(static_cast<size_t>(H * Nq) * static_cast<size_t>(Nk_ring + Nk_cur));
        std::vector<char> mask_ref(mask_data.begin(), mask_data.end());
        ov::op::extension::reference::draft_block_mask<ov::float16>(q_data.data(),
                                                                   k_step.data(),
                                                                   mask_ref.data(),
                                                                   ref.data(),
                                                                   static_cast<size_t>(Nq),
                                                                   static_cast<size_t>(Nk_ring + Nk_cur),
                                                                   static_cast<size_t>(block_s),
                                                                   D,
                                                                   static_cast<size_t>(H),
                                                                   static_cast<size_t>(HW),
                                                                   static_cast<size_t>(Nq / HW),
                                                                   2,
                                                                   1,
                                                                   static_cast<size_t>(Nk_ring),
                                                                   clamped);
        expect_equal_mask(req.get_output_tensor(0), ref);
        const auto out = req.get_output_tensor(0);
        ov::Tensor copy(out.get_element_type(), out.get_shape());
        out.copy_to(copy);
        masks.push_back(copy);
    };

    step(1);
    write_window(2);
    k_packed = pack();
    k_deq = quantized(k_packed);
    step(3);
    ASSERT_EQ(masks.size(), 2u);
    // Each step asserts equality with its own reference above; this only pins that the steps are not one repeated mask, so
    // a kernel ignoring both the ring contents and valid_slots cannot pass.
    EXPECT_NE(0, std::memcmp(masks[1].data(), masks[0].data(), masks[1].get_byte_size()))
        << "step 1 must differ from step 0";
}

}  // namespace

// The dit.xml geometry: H = 12 heads of E = 128, block 128. The compressed caches carry their quantization metadata in
// the last extent (160 = by_token, 132 = by_channel over 128 channels), the mask is BOOL there ([1, H, ?, ?]).
TEST_F(FlashVsrOpsGpu, DitIrShapesAreSupported) {
    constexpr int64_t H = 12, E = 128, block = 128;
    // dit.xml: key_cache is BY_CHANNEL packed -- 128 logical channels + one (f16 scale, f16 zero point) pair per
    // channel per 16-token group = 160 -- and value_cache BY_TOKEN: 128 + one pair per token = 132. The attention op
    // keys BY_CHANNEL off its own key_cache_by_channel attribute, while `value_cache` always stays BY_TOKEN (see
    // BlockSparseAttentionWithCacheWrite::validate_and_infer_types), which is exactly the 160 / 132 the IR writes.
    const int64_t k_last = BlockSparseAttentionWithCacheWrite::get_packed_cache_last_dim(E, true, true);
    const int64_t v_last = BlockSparseAttentionWithCacheWrite::get_packed_cache_last_dim(E, true, false);
    EXPECT_EQ(k_last, 160);
    EXPECT_EQ(v_last, 132);
    auto q = ir_param(ov::element::f16, {1, dyn, H, E}, "q");
    auto k_cache = ir_param(ov::element::u8, {1, dyn, H, k_last}, "key_cache");
    auto v_cache = ir_param(ov::element::u8, {1, dyn, H, v_last}, "value_cache");
    auto k_cur = ir_param(ov::element::f16, {1, dyn, H, E}, "key_cur");
    auto v_cur = ir_param(ov::element::f16, {1, dyn, H, E}, "value_cur");
    auto mask = ir_param(ov::element::boolean, {1, H, dyn, dyn}, "mask");
    auto write_indices = ir_param(ov::element::i64, {dyn}, "write_indices");
    // scale is input 6 of the fixed layout, write_indices input 7. dit.xml writes a rank-0 FP16 scale (port 6).
    auto scale = ir_param(ov::element::f16, ov::PartialShape{}, "scale");
    auto attention = std::make_shared<BlockSparseAttentionWithCacheWrite>(q, k_cache, v_cache, k_cur, v_cur, mask,
                                                                         scale, write_indices, block, block, false, true);
    EXPECT_EQ(attention->get_key_cache_by_channel(), true);

    // DraftBlockMask: [?, 128, 1536] f16 windows over the same cache, local mask [?, ?] u8, i64 scalars.
    auto dbm_q = ir_param(ov::element::f16, {dyn, 128, H * E}, "dbm_q");
    auto dbm_k = ir_param(ov::element::u8, {1, dyn, H, k_last}, "dbm_k");
    auto dbm_k_cur = ir_param(ov::element::f16, {dyn, 128, H * E}, "dbm_k_cur");
    auto dbm_mask = ir_param(ov::element::u8, {dyn, dyn}, "dbm_local_mask");
    auto topk = ir_param(ov::element::i64, {1}, "topk");
    auto valid = ir_param(ov::element::i64, {1}, "valid_slots");
    auto dbm = std::make_shared<DraftBlockMask>(dbm_q, dbm_k, dbm_k_cur, dbm_mask, topk, valid, H, 1,
                                                DraftBlockMask::kLayoutU8ByChannel);
    // The IR's own output shape: [1, 12, ?, ?] (Nq keeps the query's symbol-free dynamic extent).
    EXPECT_EQ(dbm->get_output_partial_shape(0), (ov::PartialShape{1, ov::Dimension(H), dyn, dyn}));

    ov::ParameterVector params{q, k_cache, v_cache, k_cur, v_cur, mask, scale, write_indices,
                               dbm_q, dbm_k, dbm_k_cur, dbm_mask, topk, valid};
    auto model = std::make_shared<ov::Model>(ov::OutputVector{attention->output(0), dbm->output(0)}, params);
    const auto supported = m_core->query_model(model, "GPU");
    std::string reported;
    for (const auto& entry : supported) {
        reported += entry.first + " ";
    }
    // query_model() reports the nodes the plugin DOES run (the keys of the map it returns), so both extension ops must
    // be in it, each exactly once.
    EXPECT_EQ(supported.count(attention->get_friendly_name()), 1u) << "reported: " << reported;
    EXPECT_EQ(supported.count(dbm->get_friendly_name()), 1u) << "reported: " << reported;

    // The same node with the IR's own extents runs. Lk_cache 384 is 3 ring windows, divisible by num_slots 3 (P5 parity
    // is bit-exact against the loop below, which asserts that every step differs from its predecessor).
    ASSERT_NO_FATAL_FAILURE(run_dit_dbm_steps(*m_core));
}
