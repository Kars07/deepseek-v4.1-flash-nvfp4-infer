// Full FlashMLA fusion CUDA kernels for NVFP4-Q x NVFP4-K DeepSeek-V4.1-Flash MLA:
//   1) online_softmax_rescale_bf16: L2-resident fused online softmax + O rescale for
//      tiled SM100 CUTLASS EVT FlashMLA (eliminates [M_q, S_kv] HBM materialization!).
//   2) finalize_normalize_bf16: Final O / l normalization into BF16.
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace {

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

// Block-per-row fused online softmax update + in-place P_ij write + O_i *= alpha rescale.
// scores: [M_q, kv_tile] BF16 (overwritten in-place with unnormalized P_ij = exp(S - m_new))
// out_acc: [M_q, dv] FP32 (rescaled in-place by alpha = exp(m_old - m_new))
__global__ void online_softmax_rescale_bf16_kernel(
    __nv_bfloat16* __restrict__ scores,
    float* __restrict__ running_m,
    float* __restrict__ running_l,
    float* __restrict__ out_acc,
    int64_t m_q, int64_t kv_tile, int64_t dv, bool is_first_tile) {
    int64_t row = blockIdx.x;
    if (row >= m_q) return;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int nwarps = blockDim.x >> 5;
    __shared__ float smem[32];

    // Pass 1: find tile max over kv_tile (8 BF16 elements per 128-bit load)
    int64_t vec_cols = kv_tile >> 3;
    const uint4* s_in = reinterpret_cast<const uint4*>(scores + row * kv_tile);
    float tmax = -INFINITY;
    for (int64_t c = tid; c < vec_cols; c += blockDim.x) {
        uint4 raw = s_in[c];
        const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            __nv_bfloat162 p;
            memcpy(&p, &w[i], sizeof(uint32_t));
            float2 f = __bfloat1622float2(p);
            tmax = fmaxf(tmax, fmaxf(f.x, f.y));
        }
    }
    float wmax = warp_max(tmax);
    if (lane == 0) smem[warp] = wmax;
    __syncthreads();
    if (warp == 0) {
        float v = lane < nwarps ? smem[lane] : -INFINITY;
        v = warp_max(v);
        if (lane == 0) {
            float m_old = is_first_tile ? -INFINITY : running_m[row];
            float m_new = fmaxf(m_old, v);
            float alpha = is_first_tile ? 0.f : __expf(m_old - m_new);
            smem[0] = m_new;
            smem[1] = alpha;
            running_m[row] = m_new;
        }
    }
    __syncthreads();

    float m_new = smem[0];
    float alpha = smem[1];

    // Pass 2: compute P_ij = exp(S_ij - m_new) in-place & accumulate row sum
    uint4* s_io = reinterpret_cast<uint4*>(scores + row * kv_tile);
    float tsum = 0.f;
    for (int64_t c = tid; c < vec_cols; c += blockDim.x) {
        uint4 raw = s_io[c];
        uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            __nv_bfloat162 p;
            memcpy(&p, &w[i], sizeof(uint32_t));
            float2 f = __bfloat1622float2(p);
            float e0 = __expf(f.x - m_new);
            float e1 = __expf(f.y - m_new);
            tsum += (e0 + e1);
            __nv_bfloat162 q = __floats2bfloat162_rn(e0, e1);
            memcpy(&w[i], &q, sizeof(uint32_t));
        }
        s_io[c] = make_uint4(w[0], w[1], w[2], w[3]);
    }
    float wsum = warp_sum(tsum);
    if (lane == 0) smem[warp] = wsum;
    __syncthreads();
    if (warp == 0) {
        float v = lane < nwarps ? smem[lane] : 0.f;
        v = warp_sum(v);
        if (lane == 0) {
            float l_old = is_first_tile ? 0.f : running_l[row];
            running_l[row] = l_old * alpha + v;
        }
    }

    // Pass 3 (fused in same launch!): rescale out_acc[row, 0..dv-1] *= alpha
    if (!is_first_tile) {
        float4* o_ptr = reinterpret_cast<float4*>(out_acc + row * dv);
        int64_t dv4 = dv >> 2;
        for (int64_t d = tid; d < dv4; d += blockDim.x) {
            float4 v = o_ptr[d];
            v.x *= alpha; v.y *= alpha; v.z *= alpha; v.w *= alpha;
            o_ptr[d] = v;
        }
    }
}

__global__ void finalize_normalize_bf16_kernel(
    const float* __restrict__ out_acc,
    const float* __restrict__ running_l,
    __nv_bfloat16* __restrict__ out_bf16,
    int64_t m_q, int64_t dv) {
    int64_t row = blockIdx.x;
    if (row >= m_q) return;
    float inv_l = 1.f / fmaxf(running_l[row], 1e-12f);
    int tid = threadIdx.x;
    const float4* src = reinterpret_cast<const float4*>(out_acc + row * dv);
    uint2* dst = reinterpret_cast<uint2*>(out_bf16 + row * dv);
    int64_t dv4 = dv >> 2;
    for (int64_t d = tid; d < dv4; d += blockDim.x) {
        float4 v = src[d];
        __nv_bfloat162 p0 = __floats2bfloat162_rn(v.x * inv_l, v.y * inv_l);
        __nv_bfloat162 p1 = __floats2bfloat162_rn(v.z * inv_l, v.w * inv_l);
        uint32_t w0, w1;
        memcpy(&w0, &p0, sizeof(uint32_t));
        memcpy(&w1, &p1, sizeof(uint32_t));
        dst[d] = make_uint2(w0, w1);
    }
}
}

void online_softmax_rescale_bf16(
    torch::Tensor scores, torch::Tensor running_m,
    torch::Tensor running_l, torch::Tensor out_acc, bool is_first_tile) {
    TORCH_CHECK(scores.is_cuda() && scores.scalar_type() == torch::kBFloat16 && scores.is_contiguous(),
                "scores must be contiguous CUDA BF16 [M_q, kv_tile]");
    TORCH_CHECK(scores.size(1) % 8 == 0 && out_acc.size(1) % 4 == 0, "alignment required");
    int64_t m_q = scores.size(0), kv_tile = scores.size(1), dv = out_acc.size(1);
    auto stream = c10::cuda::getCurrentCUDAStream(scores.get_device()).stream();
    online_softmax_rescale_bf16_kernel<<<static_cast<unsigned>(m_q), 256, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(scores.data_ptr<at::BFloat16>()),
        running_m.data_ptr<float>(), running_l.data_ptr<float>(),
        out_acc.data_ptr<float>(), m_q, kv_tile, dv, is_first_tile);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

torch::Tensor finalize_normalize_bf16(torch::Tensor out_acc, torch::Tensor running_l) {
    int64_t m_q = out_acc.size(0), dv = out_acc.size(1);
    auto out = torch::empty({m_q, dv}, out_acc.options().dtype(torch::kBFloat16));
    auto stream = c10::cuda::getCurrentCUDAStream(out_acc.get_device()).stream();
    finalize_normalize_bf16_kernel<<<static_cast<unsigned>(m_q), 128, 0, stream>>>(
        out_acc.data_ptr<float>(), running_l.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()), m_q, dv);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("online_softmax_rescale_bf16", &online_softmax_rescale_bf16);
    m.def("finalize_normalize_bf16", &finalize_normalize_bf16);
}
