// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// L2: ve1::BlockSparseAttention / ve1::DraftBlockMask on GPU (CM providers) against the host reference.
// Ported from the FlashVSR fork's cldnn unit tests to the public OpenVINO API.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <optional>

#include "flashvsr_test_utils.hpp"
#include "openvino/extension/dev/ops/ve1/block_sparse_attention.hpp"
#include "openvino/extension/dev/ops/ve1/block_sparse_attention_cache_write.hpp"
#include "openvino/extension/dev/ops/ve1/draft_block_mask.hpp"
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

// ------------------------------------------------------------------------------------------------------------------
// BlockSparseAttention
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
    size_t mask_heads = 0;      // block_mask head dim (Hm), 0: Hq (the only layout the GPU kernels support)
    bool has_scale = false;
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

std::shared_ptr<ov::Model> make_bsa_model(const BsaCase& c) {
    const bool write = !c.write_indices.empty();
    const bool dyn = c.dyn_tokens;
    const size_t mask_heads = c.mask_heads == 0 ? c.Hq : c.mask_heads;
    auto q = param(c.data_et, {static_cast<int64_t>(c.B), dim(dyn, c.Lq), c.Hq, c.E}, "q");
    std::shared_ptr<Param> mask;
    ov::ParameterVector params{q};
    std::shared_ptr<ov::Node> op;
    if (!c.multisource) {
        const size_t nqb = ceil_div(c.Lq, c.block);
        const size_t nkb = ceil_div(c.Lk, c.block);
        mask = param(ov::element::u8, {static_cast<int64_t>(c.B), mask_heads, dim(dyn, nqb), dim(dyn, nkb)}, "mask");
        auto k = param(ov::element::f16, {static_cast<int64_t>(c.B), dim(dyn, c.Lk), c.Hkv, c.E}, "k");
        auto v = param(ov::element::f16, {static_cast<int64_t>(c.B), dim(dyn, c.Lk), c.Hkv, c.E}, "v");
        params.insert(params.end(), {k, v, mask});
        if (c.has_scale) {
            auto s = param(ov::element::f16, ov::PartialShape{}, "scale");
            params.push_back(s);
            op = std::make_shared<BlockSparseAttention>(q, k, v, mask, s, c.block, c.block, c.causal);
        } else {
            op = std::make_shared<BlockSparseAttention>(q, k, v, mask, c.block, c.block, c.causal);
        }
    } else {
        const auto cache_et = c.compressed ? ov::element::u8 : c.data_et;
        const int64_t k_last = BlockSparseAttention::get_packed_cache_last_dim(c.E, c.compressed, c.by_channel);
        const int64_t v_last = BlockSparseAttention::get_packed_cache_last_dim(c.E, c.compressed, false);
        const size_t nqb = ceil_div(c.Lq, c.block);
        const size_t nkb = ceil_div(c.Lk_cache, c.block) + ceil_div(c.Lk_cur, c.block);
        mask = param(ov::element::u8, {static_cast<int64_t>(c.B), mask_heads, dim(dyn, nqb), dim(dyn, nkb)}, "mask");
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
        std::shared_ptr<Param> s, wi;
        if (c.has_scale) {
            s = param(ov::element::f16, ov::PartialShape{}, "scale");
            params.push_back(s);
        }
        if (write) {
            wi = param(ov::element::i32, {static_cast<int64_t>(c.write_indices.size())}, "write_indices");
            params.push_back(wi);
        }
        if (write && s) {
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
        } else if (write) {
            op = std::make_shared<BlockSparseAttentionWithCacheWrite>(q,
                                                                     kc_in,
                                                                     vc_in,
                                                                     kn,
                                                                     vn,
                                                                     mask,
                                                                     wi,
                                                                     c.block,
                                                                     c.block,
                                                                     false,
                                                                     c.by_channel);
        } else if (s) {
            op = std::make_shared<
                BlockSparseAttention>(q, kc_in, vc_in, kn, vn, mask, s, c.block, c.block, c.causal, c.by_channel);
        } else {
            op = std::make_shared<
                BlockSparseAttention>(q, kc_in, vc_in, kn, vn, mask, c.block, c.block, c.causal, c.by_channel);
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
        d.mask = c.mask.empty() ? std::vector<uint8_t>(c.B * c.Hq * nqb * ceil_div(c.Lk, c.block), 1) : c.mask;
    } else {
        d.k = random_f16(c.B * c.Lk_cache * c.Hkv * c.E, c.seed + 1);
        d.v = random_f16(c.B * c.Lk_cache * c.Hkv * c.E, c.seed + 2);
        d.k_cur = random_f16(c.B * c.Lk_cur * c.Hkv * c.E, c.seed + 3);
        d.v_cur = random_f16(c.B * c.Lk_cur * c.Hkv * c.E, c.seed + 4);
        const size_t nkb = ceil_div(c.Lk_cache, c.block) + ceil_div(c.Lk_cur, c.block);
        d.mask = c.mask.empty() ? std::vector<uint8_t>(c.B * c.Hq * nqb * nkb, 1) : c.mask;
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
            const size_t k_last = BlockSparseAttention::get_packed_cache_last_dim(c.E, c.compressed, c.by_channel);
            const size_t v_last = BlockSparseAttention::get_packed_cache_last_dim(c.E, c.compressed, false);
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

struct DbmCase {
    bool multisource = false;
    size_t num_heads = 2;
    size_t head_dim = 8;
    size_t block_s = 4;
    size_t hw = 6;
    size_t seqlen = 2;
    size_t k_groups = 2;  // single source K temporal groups
    size_t num_slots = 3;
    size_t windows_per_slot = 2;  // multisource ring
    size_t k_cur_groups = 1;
    size_t topk = 4;
    bool runtime_topk = false;
    bool dyn_tokens = false;
    bool valid_slots_input = false;
    int64_t valid_slots = 0;
    bool compressed = false;
    bool by_channel = false;
    uint32_t seed = 11;
};

class DraftBlockMaskGpu : public FlashVsrOpsGpu {
protected:
    void run(const DbmCase& c) {
        const size_t D = c.num_heads * c.head_dim;
        const size_t Nq = c.seqlen * c.hw;
        const size_t nk_cache = c.multisource ? c.num_slots * c.windows_per_slot : c.k_groups * c.hw;
        const size_t nk_cur = c.multisource ? c.k_cur_groups * c.hw : 0;
        const size_t Nk = nk_cache + nk_cur;
        const size_t Lk_cache = nk_cache * c.block_s;
        const bool dyn = c.dyn_tokens;

        auto q_data = random_f16(Nq * c.block_s * D, c.seed);
        auto k_data = random_f16(nk_cache * c.block_s * D, c.seed + 1);  // [Lk_cache, H, hd] == [Nk, block_s, D]
        auto k_cur_data = random_f16(nk_cur * c.block_s * D, c.seed + 2);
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
        std::shared_ptr<Param> k, k_cur, seqlen_p, topk_p, valid_p;
        const int64_t k_last = BlockSparseAttention::get_packed_cache_last_dim(c.head_dim, c.compressed, c.by_channel);
        if (c.compressed) {
            k = param(ov::element::u8,
                      {1, static_cast<int64_t>(Lk_cache), static_cast<int64_t>(c.num_heads), k_last},
                      "k");
        } else {
            k = param(ov::element::f16,
                      {dim(dyn, nk_cache), static_cast<int64_t>(c.block_s), static_cast<int64_t>(D)},
                      "k");
        }
        params.push_back(k);
        if (c.multisource) {
            k_cur = param(ov::element::f16,
                          {dim(dyn, nk_cur), static_cast<int64_t>(c.block_s), static_cast<int64_t>(D)},
                          "k_cur");
            params.push_back(k_cur);
        }
        params.push_back(mask);
        if (c.runtime_topk) {
            // Scheme B: the runtime forms keep a `seqlen` placeholder in front of `topk`, so the port count and order
            // match the legacy "extension" IR. The kernel derives seqlen from Nq / HW and never reads this input.
            seqlen_p = param(ov::element::i64, {1}, "seqlen");
            params.push_back(seqlen_p);
            topk_p = param(ov::element::i64, {1}, "topk");
            params.push_back(topk_p);
        }
        if (c.valid_slots_input) {
            valid_p = param(ov::element::i64, {1}, "valid_slots");
            params.push_back(valid_p);
        }
        std::shared_ptr<ov::Node> op;
        const auto H = static_cast<int64_t>(c.num_heads);
        if (!c.multisource) {
            op = c.runtime_topk ? std::make_shared<DraftBlockMask>(q, k, mask, seqlen_p, topk_p, H, 1)
                                : std::make_shared<DraftBlockMask>(q, k, mask, H, c.seqlen, c.topk, 1);
        } else if (c.valid_slots_input) {
            op = std::make_shared<DraftBlockMask>(q,
                                                  k,
                                                  k_cur,
                                                  mask,
                                                  seqlen_p,
                                                  topk_p,
                                                  valid_p,
                                                  H,
                                                  c.num_slots,
                                                  1,
                                                  c.by_channel);
        } else if (c.runtime_topk) {
            op = std::make_shared<DraftBlockMask>(q, k, k_cur, mask, seqlen_p, topk_p, H, 1, c.by_channel);
        } else {
            op = std::make_shared<DraftBlockMask>(q, k, k_cur, mask, H, c.seqlen, c.topk, 1, c.by_channel);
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
        if (c.multisource) {
            req.set_tensor("k_cur", make_tensor(ov::element::f16, {nk_cur, c.block_s, D}, k_cur_data));
        }
        req.set_tensor("local_mask", make_tensor(ov::element::u8, {c.hw, c.hw}, local_mask));
        if (c.runtime_topk) {
            // The placeholder value is validated but ignored by the kernel (seqlen = Nq / HW), so a consistent value is
            // set to keep the graph realistic.
            req.set_tensor("seqlen", make_tensor(ov::element::i64, {1}, std::vector<int64_t>{c.seqlen}));
            req.set_tensor("topk",
                           make_tensor(ov::element::i64, {1}, std::vector<int64_t>{static_cast<int64_t>(c.topk)}));
        }
        if (c.valid_slots_input) {
            req.set_tensor("valid_slots", make_tensor(ov::element::i64, {1}, std::vector<int64_t>{c.valid_slots}));
        }
        req.infer();

        // Reference over concat(cache, cur)
        std::vector<ov::float16> k_all = k_data;
        k_all.insert(k_all.end(), k_cur_data.begin(), k_cur_data.end());
        std::vector<char> mask_ref(local_mask.begin(), local_mask.end());
        std::vector<char> ref(c.num_heads * Nq * Nk);
        const size_t ring = c.valid_slots_input ? nk_cache : 0;
        const size_t valid_ring = c.valid_slots_input ? static_cast<size_t>(c.valid_slots) * c.windows_per_slot : 0;
        ov::op::extension::reference::draft_block_mask<ov::float16>(q_data.data(),
                                                                    k_all.data(),
                                                                    mask_ref.data(),
                                                                    ref.data(),
                                                                    Nq,
                                                                    Nk,
                                                                    c.block_s,
                                                                    D,
                                                                    c.num_heads,
                                                                    c.hw,
                                                                    c.seqlen,
                                                                    c.topk,
                                                                    1,
                                                                    ring,
                                                                    valid_ring);
        expect_equal_mask(req.get_output_tensor(0), ref);
    }
};

}  // namespace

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

// The op and its reference accept a broadcast block_mask (Bm in {1, B}, Hm in {1, Hkv, Hq}), the GPU kernels only index
// a dense [B, Hq] mask: the node is reported as unsupported at compile time, so the limit cannot silently change.
TEST_F(BlockSparseAttentionGpu, BroadcastBlockMaskIsRejected) {
    for (const bool multisource : {false, true}) {
        BsaCase c;
        c.multisource = multisource;
        c.mask_heads = 1;  // Hm = 1 with Hq = 2
        EXPECT_NO_THROW(make_bsa_model(c)) << "the op itself accepts a broadcast block_mask";
        EXPECT_THROW(compile(make_bsa_model(c)), ov::Exception) << "multisource=" << multisource;
    }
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

TEST_F(DraftBlockMaskGpu, SingleSourceStatic) {
    run(DbmCase{});
}

TEST_F(DraftBlockMaskGpu, SingleSourceDynamicRuntimeTopk) {
    DbmCase c;
    c.dyn_tokens = true;
    c.runtime_topk = true;
    run(c);
}

TEST_F(DraftBlockMaskGpu, MultiSourceDense) {
    DbmCase c;
    c.multisource = true;
    c.num_slots = 2;
    c.windows_per_slot = 6;
    run(c);
}

TEST_F(DraftBlockMaskGpu, MultiSourceInt8ValidSlots) {
    DbmCase c;
    c.multisource = true;
    c.runtime_topk = true;
    c.valid_slots_input = true;
    c.valid_slots = 3;
    c.compressed = true;
    c.dyn_tokens = true;
    run(c);
}

TEST_F(DraftBlockMaskGpu, MultiSourceInt8ValidSlotsZero) {
    DbmCase c;
    c.multisource = true;
    c.runtime_topk = true;
    c.valid_slots_input = true;
    c.valid_slots = 0;  // warm-up: the cache pooling stage is skipped
    c.compressed = true;
    c.dyn_tokens = true;
    run(c);
}

TEST_F(DraftBlockMaskGpu, MultiSourceInt8ByChannelValidSlots) {
    DbmCase c;
    c.multisource = true;
    c.runtime_topk = true;
    c.valid_slots_input = true;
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
