// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "intel_gpu/primitives/external_op.hpp"

#include "intel_gpu/plugin/common_utils.hpp"
#include "intel_gpu/plugin/program_builder.hpp"
#include "intel_gpu/runtime/extension_registry.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/runtime/extension/gpu_extension_api.hpp"
#include "openvino/runtime/extension/op_attributes.hpp"
#include "transformations/rt_info/fused_names_attribute.hpp"

namespace cldnn {
extern bool check_cm_jit_support(cldnn::engine& e, const cldnn::ExecutionConfig& config);
}  // namespace cldnn

namespace ov::intel_gpu {

namespace {

ext::TensorDesc to_tensor_desc(const ov::element::Type& type, const ov::PartialShape& shape) {
    OPENVINO_ASSERT(shape.rank().is_static(), "[GPU] Runtime extension operations do not support dynamic rank");
    ext::TensorDesc desc;
    desc.type = type;
    for (const auto& d : shape) {
        desc.dims.push_back(d.is_static() ? d.get_length() : -1);
    }
    return desc;
}

}  // namespace

// Creates a cldnn::external_op for an operation implemented by a runtime extension kernel provider.
void CreateExternalOp(ProgramBuilder& p, const std::shared_ptr<ov::Node>& op, const std::shared_ptr<const ext::IGpuKernelProvider>& provider) {
    OPENVINO_ASSERT(op->get_output_size() > 0, "[GPU] ", op->get_friendly_name(), ": runtime extension operations must have at least one output");
    auto inputs = p.GetInputInfo(op);
    const std::string layer_name = layer_type_name_ID(op);

    ext::NodeView view;
    view.provider_id = provider->provider_id();
    view.attrs = ov::read_attributes(*op);
    for (size_t i = 0; i < op->get_input_size(); i++) {
        view.inputs.push_back(to_tensor_desc(op->get_input_element_type(i), op->get_input_partial_shape(i)));
    }
    for (size_t i = 0; i < op->get_output_size(); i++) {
        view.outputs.push_back(to_tensor_desc(op->get_output_element_type(i), op->get_output_partial_shape(i)));
    }
    const bool use_cm = p.get_config().get_use_cm();
    view.device = make_ext_device_caps(p.get_engine().get_device_info(), use_cm, use_cm && cldnn::check_cm_jit_support(p.get_engine(), p.get_config()));
    // Rejected here (not only at implementation selection) so that query_model reports the node as unsupported.
    OPENVINO_ASSERT(provider->validate(view),
                    "[GPU] ",
                    op->get_friendly_name(),
                    ": runtime extension kernel provider ",
                    view.provider_id,
                    " does not support this node on the current device");

    auto mutated_inputs = provider->mutated_inputs(view);
    auto host_read_inputs = provider->host_read_inputs(view);
    for (auto idx : mutated_inputs) {
        OPENVINO_ASSERT(idx < op->get_input_size(), "[GPU] ", op->get_friendly_name(), ": mutated input index ", idx, " is out of range");
        OPENVINO_ASSERT(ov::is_type<ov::op::v0::Parameter>(op->get_input_node_ptr(idx)),
                        "[GPU] ",
                        op->get_friendly_name(),
                        ": input ",
                        idx,
                        " is written in place by the kernel and must be connected to a Parameter");
    }
    for (auto idx : host_read_inputs) {
        OPENVINO_ASSERT(idx < op->get_input_size(), "[GPU] ", op->get_friendly_name(), ": host read input index ", idx, " is out of range");
    }

    std::vector<cldnn::optional_data_type> output_types;
    for (size_t i = 0; i < op->get_output_size(); i++) {
        output_types.emplace_back(cldnn::element_type_to_data_type(op->get_output_element_type(i)));
    }

    cldnn::external_op prim(layer_name,
                            inputs,
                            view.provider_id,
                            view.attrs,
                            op->get_output_size(),
                            std::move(output_types),
                            std::move(mutated_inputs),
                            std::move(host_read_inputs));
    prim.fused_names = ov::getFusedNamesVector(op);
    p.add_primitive(*op, prim);
}

}  // namespace ov::intel_gpu
