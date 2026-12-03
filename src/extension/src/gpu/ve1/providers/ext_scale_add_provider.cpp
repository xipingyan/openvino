// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "ext_scale_add_provider.hpp"

#include <iomanip>
#include <locale>
#include <sstream>

#include "binder/attribute_collector.hpp"
#include "embedded_kernels.hpp"

namespace ov::op::extension::gpu {
namespace {

using namespace ov::intel_gpu::ext;

constexpr size_t kLocalSize = 64;

std::string format_float(float v) {
    std::ostringstream ss;
    ss.imbue(std::locale::classic());
    ss << std::setprecision(9) << std::showpoint << v << "f";
    return ss.str();
}

}  // namespace

std::string ExtScaleAddProvider::provider_id() const {
    return "ExtScaleAdd@ve1";
}

std::string ExtScaleAddProvider::content_hash() const {
    // Provider logic (every source of the library) and kernel source: a change invalidates cached models that contain
    // the operation.
    return std::string(kernels::sources_hash) + ":" + kernels::ext_scale_add_cl_hash;
}

ov::AnyMap ExtScaleAddProvider::capture_attrs(const ov::Node& node) const {
    // Float attributes are visited as double (alpha, beta).
    return collect_attributes(node);
}

bool ExtScaleAddProvider::validate(const NodeView& view) const {
    if (view.inputs.size() != 1 || view.outputs.size() != 1) {
        return false;
    }
    const auto& et = view.inputs[0].type;
    if (et == ov::element::f16) {
        return view.device.supports_fp16;
    }
    return et == ov::element::f32;
}

std::vector<TensorDesc> ExtScaleAddProvider::infer_outputs(const NodeView& view) const {
    return {view.inputs.at(0)};
}

std::vector<StageSpec> ExtScaleAddProvider::make_stages(const NodeView& view) const {
    StageSpec stage;
    stage.name = "main";
    stage.language = KernelLanguage::OCL;
    stage.source = kernels::ext_scale_add_cl;
    const bool f16 = view.inputs.at(0).type == ov::element::f16;
    // Attributes captured by older compiled models may not contain "relu".
    const auto relu_it = view.attrs.find("relu");
    const bool relu = relu_it != view.attrs.end() && relu_it->second.as<bool>();
    stage.defines = {{"T", f16 ? "half" : "float"},
                     {"RELU", relu ? "1" : "0"},
                     {"ALPHA", format_float(static_cast<float>(view.attrs.at("alpha").as<double>()))},
                     {"BETA", format_float(static_cast<float>(view.attrs.at("beta").as<double>()))}};
    if (f16) {
        stage.source = "#pragma OPENCL EXTENSION cl_khr_fp16 : enable\n" + stage.source;
    }
    stage.build_options = "-cl-mad-enable";
    stage.args = {{ArgKind::INPUT, 0}, {ArgKind::OUTPUT, 0}, {ArgKind::SCALAR, 0}};
    return {stage};
}

void ExtScaleAddProvider::dispatch(uint32_t /*stage_idx*/, const RuntimeView& view, DispatchSpec& out) const {
    const size_t n = view.inputs.at(0).element_count();
    const size_t rounded = ((n + kLocalSize - 1) / kLocalSize) * kLocalSize;
    out.gws = {rounded == 0 ? kLocalSize : rounded, 1, 1};
    out.lws = {kLocalSize, 1, 1};
    out.scalars = {Scalar::make_u32(static_cast<uint32_t>(n))};
}

}  // namespace ov::op::extension::gpu
