// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// UT-3 / UT-4: ExtScaleAdd end-to-end on GPU (requires an Intel GPU and the GPU plugin kernel provider support).

#include <gtest/gtest.h>

#include <cmath>

#include "openvino/core/except.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/extension/ve1/ext_scale_add.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/runtime/core.hpp"
#include "openvino/runtime/properties.hpp"
#include "test_utils.hpp"

using namespace ov_ext_test;
using ov::op::extension::ve1::ExtScaleAdd;

namespace {

bool has_gpu(ov::Core& core) {
    for (const auto& d : core.get_available_devices()) {
        if (d.rfind("GPU", 0) == 0) {
            return true;
        }
    }
    return false;
}

class ExtScaleAddGpu : public ::testing::Test {
protected:
    void SetUp() override {
        m_disable = std::make_unique<EnvGuard>("OV_DISABLE_AUTO_RUNTIME_EXTENSIONS", std::string("1"));
        m_core = std::make_unique<ov::Core>();
        if (!has_gpu(*m_core)) {
            GTEST_SKIP() << "No GPU device available";
        }
        m_core->add_extension(extension_library());
    }

    std::shared_ptr<ov::Model> read(const std::shared_ptr<ov::Model>& model) {
        const auto ir = serialize(model);
        return m_core->read_model(ir.xml, ir.weights());
    }

    std::unique_ptr<EnvGuard> m_disable;
    std::unique_ptr<ov::Core> m_core;
};

std::shared_ptr<ov::Model> make_model(ov::element::Type et, const ov::PartialShape& shape, float a, float b) {
    auto x = std::make_shared<ov::op::v0::Parameter>(et, shape);
    auto y = std::make_shared<ExtScaleAdd>(x, a, b);
    return std::make_shared<ov::Model>(ov::OutputVector{y}, ov::ParameterVector{x});
}

void check_scale_add(ov::InferRequest& req, const ov::Shape& shape, float a, float b, float tol) {
    ov::Tensor in(ov::element::f32, shape);
    auto* p = in.data<float>();
    for (size_t i = 0; i < in.get_size(); ++i) {
        p[i] = static_cast<float>(i % 17) * 0.25f - 2.0f;
    }
    req.set_input_tensor(in);
    req.infer();
    auto out = req.get_output_tensor();
    ASSERT_EQ(out.get_shape(), shape);
    const auto* o = out.data<float>();
    for (size_t i = 0; i < in.get_size(); ++i) {
        ASSERT_NEAR(o[i], p[i] * a + b, tol) << "index " << i;
    }
}

}  // namespace

TEST_F(ExtScaleAddGpu, StaticFp32) {
    auto model = read(make_model(ov::element::f32, {1, 3, 8, 8}, 2.5f, -1.0f));
    auto compiled = m_core->compile_model(model, "GPU", ov::hint::inference_precision(ov::element::f32));
    auto req = compiled.create_infer_request();
    check_scale_add(req, {1, 3, 8, 8}, 2.5f, -1.0f, 1e-5f);
}

TEST_F(ExtScaleAddGpu, DefaultPrecision) {
    auto model = read(make_model(ov::element::f32, {1, 3, 8, 8}, 2.5f, -1.0f));
    auto compiled = m_core->compile_model(model, "GPU");
    auto req = compiled.create_infer_request();
    check_scale_add(req, {1, 3, 8, 8}, 2.5f, -1.0f, 1e-2f);
}

TEST_F(ExtScaleAddGpu, DynamicShape) {
    auto model = read(make_model(ov::element::f32, {-1, 4, -1, -1}, 0.5f, 3.0f));
    auto compiled = m_core->compile_model(model, "GPU", ov::hint::inference_precision(ov::element::f32));
    auto req = compiled.create_infer_request();
    check_scale_add(req, {1, 4, 5, 6}, 0.5f, 3.0f, 1e-5f);
    check_scale_add(req, {2, 4, 3, 7}, 0.5f, 3.0f, 1e-5f);
}

TEST_F(ExtScaleAddGpu, QueryModel) {
    auto model = read(make_model(ov::element::f32, {1, 3, 8, 8}, 1.0f, 0.0f));
    std::string name;
    for (const auto& op : model->get_ordered_ops()) {
        if (std::string(op->get_type_name()) == "ExtScaleAdd") {
            name = op->get_friendly_name();
        }
    }
    EXPECT_EQ(m_core->query_model(model, "GPU").count(name), 1u);
}

TEST_F(ExtScaleAddGpu, CompiledModelOutlivesCore) {
    auto model = read(make_model(ov::element::f32, {1, 3, 8, 8}, 2.0f, 1.0f));
    auto compiled = m_core->compile_model(model, "GPU", ov::hint::inference_precision(ov::element::f32));
    m_core.reset();
    auto req = compiled.create_infer_request();
    check_scale_add(req, {1, 3, 8, 8}, 2.0f, 1.0f, 1e-5f);
}

TEST_F(ExtScaleAddGpu, ModelCacheRoundTrip) {
    TempDir cache;
    auto model = read(make_model(ov::element::f32, {1, 3, 8, 8}, 2.0f, 1.0f));
    const ov::AnyMap cfg{ov::cache_dir(cache.path().string()), ov::hint::inference_precision(ov::element::f32)};
    {
        auto compiled = m_core->compile_model(model, "GPU", cfg);
        EXPECT_FALSE(compiled.get_property(ov::loaded_from_cache));
    }
    auto compiled = m_core->compile_model(model, "GPU", cfg);
    EXPECT_TRUE(compiled.get_property(ov::loaded_from_cache));
    auto req = compiled.create_infer_request();
    check_scale_add(req, {1, 3, 8, 8}, 2.0f, 1.0f, 1e-5f);
}

// A model with standard operations only, cached without the extension, must be recompiled once the extension is
// loaded (its plugin pass changes the compilation result), and vice versa.
TEST_F(ExtScaleAddGpu, ModelCacheDependsOnExtensions) {
    TempDir cache;
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 3, 8, 8});
    auto mul = std::make_shared<ov::op::v1::Multiply>(x, ov::op::v0::Constant::create(ov::element::f32, {}, {3.0f}));
    auto add = std::make_shared<ov::op::v1::Add>(mul, ov::op::v0::Constant::create(ov::element::f32, {}, {-0.5f}));
    add->get_rt_info()["ov_ext_enable_scale_add_fusion"] = true;
    auto model = std::make_shared<ov::Model>(ov::OutputVector{add}, ov::ParameterVector{x});
    const ov::AnyMap cfg{ov::cache_dir(cache.path().string()), ov::hint::inference_precision(ov::element::f32)};

    const auto has_external_op = [](const ov::CompiledModel& compiled) {
        for (const auto& op : compiled.get_runtime_model()->get_ordered_ops()) {
            const auto& rt = op->get_rt_info();
            auto it = rt.find("layerType");
            if (it != rt.end() && it->second.as<std::string>() == "external_op") {
                return true;
            }
        }
        return false;
    };

    ov::Core plain;  // automatic discovery is disabled by the fixture
    {
        auto compiled = plain.compile_model(model, "GPU", cfg);
        EXPECT_FALSE(compiled.get_property(ov::loaded_from_cache));
        EXPECT_FALSE(has_external_op(compiled));
    }
    {
        auto compiled = m_core->compile_model(model, "GPU", cfg);
        EXPECT_FALSE(compiled.get_property(ov::loaded_from_cache));
        EXPECT_TRUE(has_external_op(compiled));
    }
    {
        auto compiled = m_core->compile_model(model, "GPU", cfg);
        EXPECT_TRUE(compiled.get_property(ov::loaded_from_cache));
        EXPECT_TRUE(has_external_op(compiled));
        auto req = compiled.create_infer_request();
        check_scale_add(req, {1, 3, 8, 8}, 3.0f, -0.5f, 1e-5f);
    }
    {
        auto compiled = plain.compile_model(model, "GPU", cfg);
        EXPECT_FALSE(compiled.get_property(ov::loaded_from_cache));
        EXPECT_FALSE(has_external_op(compiled));
    }
}

// UT-4: the GPU plugin pass of the extension fuses Mul+Add on GPU only; CPU is unaffected.
TEST_F(ExtScaleAddGpu, PluginPassIsolation) {
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 3, 8, 8});
    auto mul = std::make_shared<ov::op::v1::Multiply>(x, ov::op::v0::Constant::create(ov::element::f32, {}, {3.0f}));
    auto add = std::make_shared<ov::op::v1::Add>(mul, ov::op::v0::Constant::create(ov::element::f32, {}, {-0.5f}));
    add->get_rt_info()["ov_ext_enable_scale_add_fusion"] = true;
    auto model = std::make_shared<ov::Model>(ov::OutputVector{add}, ov::ParameterVector{x});

    auto gpu = m_core->compile_model(model, "GPU", ov::hint::inference_precision(ov::element::f32));
    bool fused = false;
    for (const auto& op : gpu.get_runtime_model()->get_ordered_ops()) {
        const auto& rt = op->get_rt_info();
        auto it = rt.find("layerType");
        // Operations executed by runtime extension kernel providers appear as the generic external_op primitive
        if (it != rt.end() && it->second.as<std::string>() == "external_op") {
            fused = true;
        }
    }
    EXPECT_TRUE(fused);
    auto gpu_req = gpu.create_infer_request();
    check_scale_add(gpu_req, {1, 3, 8, 8}, 3.0f, -0.5f, 1e-5f);

    auto cpu = m_core->compile_model(model, "CPU");
    auto cpu_req = cpu.create_infer_request();
    check_scale_add(cpu_req, {1, 3, 8, 8}, 3.0f, -0.5f, 1e-5f);
}
