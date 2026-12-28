// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// Helpers shared by the CM kernel providers (pure functions, testable without a GPU).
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

/// Register file size used by all FlashVSR CM kernels.
inline constexpr size_t kCmRegisterFileSize = 256;

inline std::string cm_build_options() {
    return " -Qxcm_register_file_size=" + std::to_string(kCmRegisterFileSize);
}

/// Locale independent float literal with full single precision.
inline std::string format_float(float v) {
    std::ostringstream ss;
    ss.imbue(std::locale::classic());
    ss << std::setprecision(9) << std::showpoint << v << "f";
    return ss.str();
}

/// Float JIT constant for CM sources. CM has no as_float(); 9 significant digits round-trip a float exactly.
inline std::string jit_float(float v) {
    return format_float(v);
}

/// CM kernels need DPAS (systolic arrays) and a CM capable compiler, and CM must be allowed by the plugin config.
inline bool cm_device_supported(const ov::intel_gpu::ext::DeviceCaps& caps) {
    return caps.cm_jit_supported && caps.supports_immad;
}

/// Kernel implementation of a FlashVSR operation.
///   CM       the CM kernels (DPAS, Xe1 / Xe2+)
///   OCL      portable OpenCL C kernels: 16-wide subgroups and fp16 only
///   OCL_XMX  OpenCL C kernels with DPAS (cl_intel_subgroup_matrix_multiply_accumulate, 16-wide): Xe-HPC, Xe2+
enum class KernelImpl { CM, OCL, OCL_XMX };

inline bool ocl_device_supported(const ov::intel_gpu::ext::DeviceCaps& caps) {
    return caps.supports_fp16;
}

inline bool ocl_xmx_supported(const ov::intel_gpu::ext::DeviceCaps& caps) {
    using ov::intel_gpu::ext::GpuArch;
    const auto arch = static_cast<uint32_t>(caps.arch);
    return ocl_device_supported(caps) && caps.supports_immad &&
           (caps.arch == GpuArch::XE_HPC || arch >= static_cast<uint32_t>(GpuArch::XE2));
}

/// CM when it is available, else OCL_XMX, else OCL. The developer variable OV_EXT_GPU_KERNEL_IMPL=cm|ocl|ocl_xmx
/// forces an implementation (A/B comparison); a choice the device cannot run falls back to the default order.
inline KernelImpl select_kernel_impl(const ov::intel_gpu::ext::DeviceCaps& caps) {
    if (const char* env = std::getenv("OV_EXT_GPU_KERNEL_IMPL")) {
        const std::string v(env);
        if (v == "ocl" && ocl_device_supported(caps)) {
            return KernelImpl::OCL;
        }
        if (v == "ocl_xmx" && ocl_xmx_supported(caps)) {
            return KernelImpl::OCL_XMX;
        }
    }
    if (cm_device_supported(caps)) {
        return KernelImpl::CM;
    }
    return ocl_xmx_supported(caps) ? KernelImpl::OCL_XMX : KernelImpl::OCL;
}

inline bool kernel_device_supported(const ov::intel_gpu::ext::DeviceCaps& caps) {
    return cm_device_supported(caps) || ocl_device_supported(caps);
}

/// Content hash suffix of the OV_EXT_GPU_KERNEL_IMPL override: an imported compiled model must have been built with
/// the same kernel implementation (the stage binaries are restored, the dispatch geometry is recomputed).
inline std::string kernel_impl_hash_tag() {
    const char* env = std::getenv("OV_EXT_GPU_KERNEL_IMPL");
    return env ? std::string(";impl=") + env : std::string();
}

/// Subgroup size of every OCL kernel.
inline constexpr size_t kOclSimd = 16;

/// q_step (REG_N of the CM kernels): 16 on Xe2+, 8 on Xe1 (GRF width 512 vs 256 bits).
inline size_t cm_q_step(const ov::intel_gpu::ext::DeviceCaps& caps) {
    const bool xe1 = static_cast<uint32_t>(caps.arch) <= static_cast<uint32_t>(ov::intel_gpu::ext::GpuArch::XE_HPC);
    const size_t cm_grf_width = xe1 ? 256 : 512;
    return cm_grf_width / 32;
}

inline bool is_static_dim(const ov::intel_gpu::ext::TensorDesc& t, size_t idx) {
    return t.dims.size() > idx && t.dims[idx] >= 0;
}

/// Dimension value, 0 when dynamic or out of range (mirrors the fork's "best effort" geometry).
inline size_t dim_or_zero(const ov::intel_gpu::ext::TensorDesc& t, size_t idx) {
    return is_static_dim(t, idx) ? static_cast<size_t>(t.dims[idx]) : 0;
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
