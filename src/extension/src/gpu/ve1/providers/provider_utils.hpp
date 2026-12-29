// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// Helpers shared by the FlashVSR kernel providers (pure functions, testable without a GPU).
#pragma once

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <locale>
#include <sstream>
#include <string>

#include "openvino/core/except.hpp"
#include "openvino/core/type/float16.hpp"
#include "openvino/runtime/extension/gpu_extension_api.hpp"

namespace ov::op::extension::gpu {

/// Locale independent float JIT constant; 9 significant digits round-trip a float exactly.
inline std::string jit_float(float v) {
    std::ostringstream ss;
    ss.imbue(std::locale::classic());
    ss << std::setprecision(9) << std::showpoint << v << "f";
    return ss.str();
}

/// OpenCL C kernel variant of a FlashVSR operation.
///   OCL      portable fallback: 16-wide subgroups, scalar FMAs, fp16
///   OCL_XMX  DPAS (cl_intel_subgroup_matrix_multiply_accumulate, 16-wide) and 2D block loads: Xe-HPC, Xe2+
enum class KernelImpl { OCL, OCL_XMX };

inline bool ocl_device_supported(const ov::intel_gpu::ext::DeviceCaps& caps) {
    return caps.supports_fp16;
}

// Xe-HPG has XMX too, but its DPAS subgroups are 8 wide and it has no 2D block loads: it uses the fallback.
inline bool ocl_xmx_supported(const ov::intel_gpu::ext::DeviceCaps& caps) {
    using ov::intel_gpu::ext::GpuArch;
    const auto arch = static_cast<uint32_t>(caps.arch);
    return ocl_device_supported(caps) && caps.supports_immad &&
           (caps.arch == GpuArch::XE_HPC || arch >= static_cast<uint32_t>(GpuArch::XE2));
}

/// OCL_XMX when the device supports it, else OCL. The developer variable OV_EXT_GPU_KERNEL_IMPL=ocl forces the
/// fallback (A/B comparison).
inline KernelImpl select_kernel_impl(const ov::intel_gpu::ext::DeviceCaps& caps) {
    const char* env = std::getenv("OV_EXT_GPU_KERNEL_IMPL");
    if (env && std::string(env) == "ocl") {
        return KernelImpl::OCL;
    }
    return ocl_xmx_supported(caps) ? KernelImpl::OCL_XMX : KernelImpl::OCL;
}

/// Content hash suffix of the OV_EXT_GPU_KERNEL_IMPL override: an imported compiled model must have been built with
/// the same kernel variant.
inline std::string kernel_impl_hash_tag() {
    const char* env = std::getenv("OV_EXT_GPU_KERNEL_IMPL");
    return env ? std::string(";impl=") + env : std::string();
}

/// Subgroup size of every kernel.
inline constexpr size_t kOclSimd = 16;

inline bool is_static_dim(const ov::intel_gpu::ext::TensorDesc& t, size_t idx) {
    return t.rank() > idx && !t.is_dynamic(idx);
}

/// Dimension value, -1 (dynamic) when the dimension is unknown or out of range: infer_outputs() propagates the shape it
/// was given and must not throw on a dynamic view (a static_dim() call would).
inline int64_t static_or_dynamic(const ov::intel_gpu::ext::TensorDesc& t, size_t idx) {
    return is_static_dim(t, idx) ? t.static_dim(idx) : -1;
}

/// Dimension value, 0 when dynamic or out of range (mirrors the fork's "best effort" geometry).
inline size_t dim_or_zero(const ov::intel_gpu::ext::TensorDesc& t, size_t idx) {
    return is_static_dim(t, idx) ? static_cast<size_t>(t.static_dim(idx)) : 0;
}

/// Reads an integer scalar (i32 / i64) host value.
inline int64_t host_int(const ov::intel_gpu::ext::HostValue& v) {
    return v.as_scalar<int64_t>();
}

/// Reads a floating point scalar host value (f16 / f32).
inline float host_float(const ov::intel_gpu::ext::HostValue& v) {
    if (v.type == ov::element::f16) {
        OPENVINO_ASSERT(v.bytes.size() >= sizeof(ov::float16), "host value is too small");
        ov::float16 h;
        std::memcpy(&h, v.bytes.data(), sizeof(h));
        return static_cast<float>(h);
    }
    return v.as_scalar<float>();
}

inline const ov::intel_gpu::ext::HostValue& require_host_input(const ov::intel_gpu::ext::RuntimeView& view,
                                                               uint32_t idx) {
    const auto* v = view.host_input(idx);
    OPENVINO_ASSERT(v != nullptr, view.provider_id, ": value of input ", idx, " is not available on the host");
    return *v;
}

}  // namespace ov::op::extension::gpu
