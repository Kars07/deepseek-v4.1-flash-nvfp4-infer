#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace {
__device__ __forceinline__ float rounded_e2m1(float x) {
    float a = fabsf(x);
    float m = a < .25f ? 0.f : a < .75f ? .5f : a < 1.25f ? 1.f :
              a < 1.75f ? 1.5f : a < 2.5f ? 2.f : a < 3.5f ? 3.f :
              a < 5.f ? 4.f : 6.f;
    return x < 0.f ? -m : m;
}

__global__ void quantize_checkpoint(const float* source, __nv_bfloat16* values,
                                    __nv_bfloat16* scales, int groups) {
    int group = blockIdx.x * blockDim.x + threadIdx.x;
    if (group >= groups) return;
    float v[16], maximum = 0.f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        v[i] = source[group * 16 + i];
        maximum = fmaxf(maximum, fabsf(v[i]));
    }
    float scale = __uint_as_float(__float_as_uint(maximum / 6.f) & 0xfff80000u);
    float reciprocal = scale > 0.f ? 1.f / scale : 0.f;
    float xx = 0.f, xy = 0.f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        float normalized = v[i] * reciprocal;
        float q = rounded_e2m1(normalized);
        values[group * 16 + i] = __float2bfloat16(q);
        xx = fmaf(normalized, normalized, xx);
        xy = fmaf(normalized, q, xy);
    }
    float correction = fabsf(xy) < 1e-9f ? 1.f : xx / xy;
    if (correction < .1f || correction > 10.f) correction = 1.f;
    scales[group] = __float2bfloat16(scale * correction);
}
}

std::vector<torch::Tensor> quantize(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kFloat32 &&
                x.is_contiguous() && x.dim() == 2 && x.size(1) % 16 == 0,
                "checkpoint bridge expects contiguous CUDA FP32 [rows, K%16=0]");
    auto values = torch::empty(x.sizes(), x.options().dtype(torch::kBFloat16));
    auto scales = torch::empty({x.size(0), x.size(1) / 16},
                               x.options().dtype(torch::kBFloat16));
    int groups = x.numel() / 16;
    auto stream = c10::cuda::getCurrentCUDAStream(x.get_device()).stream();
    quantize_checkpoint<<<(groups + 255) / 256, 256, 0, stream>>>(
        x.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(values.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(scales.data_ptr()), groups);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {values, scales};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("quantize", &quantize); }
