#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include "nvfp4_math.cuh"
#include "nvfp4_group_quant.cuh"
#include "division_free_tile_raster.cuh"

namespace {
__global__ void quantize_kernel(const float* x, const float* global, unsigned char* data,
                                unsigned char* scales, int groups, bool eden,
                                unsigned long long seed, int groups_per_row, bool row_global) {
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= groups) return;
    unsigned char codes[16], scale;
    recipe::quantize_group(x, global[row_global ? g/groups_per_row : 0], g, eden, seed, codes, &scale);
    scales[g] = scale;
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        data[g * 8 + i] = codes[2*i] | (codes[2*i+1] << 4);
}

__global__ void quantize_bf16_kernel(const __nv_bfloat16* x, const float* global, unsigned char* data,
                                     unsigned char* scales, int groups, bool eden,
                                     unsigned long long seed, int groups_per_row, bool row_global) {
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= groups) return;
    unsigned char codes[16], scale;
    recipe::quantize_group_bf16(x, global[row_global ? g/groups_per_row : 0], g, eden, seed, codes, &scale);
    scales[g] = scale;
    uint64_t packed = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint64_t b = static_cast<uint64_t>(codes[2*i] | (codes[2*i+1] << 4));
        packed |= (b << (8 * i));
    }
    reinterpret_cast<uint64_t*>(data)[g] = packed;
}

__global__ void dequant_kernel(const unsigned char* data, const unsigned char* scales,
                               const float* global, float* out, int groups, int cols, bool row_global) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= groups * 16) return;
    unsigned char packed = data[i / 2];
    unsigned bits = (i & 1) ? packed >> 4 : packed & 15;
    out[i] = recipe::level(bits) * recipe::fp8_value(scales[i / 16]) * global[row_global ? i/cols : 0];
}

__global__ void dequant_bf16_kernel(const unsigned char* data, const unsigned char* scales,
                                    const float* global, __nv_bfloat16* out,
                                    int groups, int groups_per_row, bool row_global) {
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= groups) return;
    float s = recipe::fp8_value(scales[g]) * global[row_global ? g / groups_per_row : 0];
    uint64_t packed = reinterpret_cast<const uint64_t*>(data)[g];
    uint32_t words[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        unsigned byte = static_cast<unsigned>((packed >> (8 * i)) & 0xffu);
        float lo = recipe::level(byte & 15u) * s;
        float hi = recipe::level(byte >> 4) * s;
        __nv_bfloat162 pair = __floats2bfloat162_rn(lo, hi);
        memcpy(&words[i], &pair, sizeof(uint32_t));
    }
    uint4* dst = reinterpret_cast<uint4*>(out + static_cast<int64_t>(g) * 16);
    dst[0] = make_uint4(words[0], words[1], words[2], words[3]);
    dst[1] = make_uint4(words[4], words[5], words[6], words[7]);
}

__global__ void gemm_kernel(const unsigned char* a, const unsigned char* sa, const float* ga,
                            const unsigned char* b, const unsigned char* sb, const float* gb,
                            float* out, int m, int n, int k, bool ga_row, bool gb_row) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y + 1024 * blockIdx.z;
    if (i >= m) return;
    if (j >= n) return;
    float accum = 0.f;
    for (int group = 0; group < k / 16; ++group) {
        float dot = 0.f;
        int abase = i * (k / 2) + group * 8;
        int bbase = j * (k / 2) + group * 8;
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            unsigned char av = a[abase+p], bv = b[bbase+p];
            dot += recipe::level(av & 15) * recipe::level(bv & 15);
            dot += recipe::level(av >> 4) * recipe::level(bv >> 4);
        }
        accum += dot * recipe::fp8_value(sa[i * (k/16) + group])
                     * recipe::fp8_value(sb[j * (k/16) + group]);
    }
    out[i*n+j] = accum * ga[ga_row?i:0] * gb[gb_row?j:0];
}

__device__ __forceinline__ unsigned hash_sign(unsigned long long seed, int column) {
    unsigned long long x = seed ^ (static_cast<unsigned long long>(column) * 0x9e3779b97f4a7c15ULL);
    x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27; x *= 0x94d049bb133111ebULL;
    return (x ^ (x >> 31)) & 1;
}
__global__ void rht_kernel(const float* x, float* out, int rows, int cols,
                           unsigned long long seed) {
    int row = blockIdx.y, panel = blockIdx.x, lane = threadIdx.x;
    __shared__ float tile[128];
    int col = panel * 128 + lane;
    tile[lane] = x[row * cols + col] * (hash_sign(seed, col) ? -1.f : 1.f);
    __syncthreads();
    for (int stride = 1; stride < 128; stride *= 2) {
        float a = tile[lane & ~stride], b = tile[lane | stride];
        __syncthreads();
        tile[lane] = (lane & stride) ? a - b : a + b;
        __syncthreads();
    }
    out[row * cols + col] = tile[lane] * 0.08838834764831845f;
}
__global__ void rht_bf16_kernel(const __nv_bfloat16* x, __nv_bfloat16* out, int rows, int cols,
                                unsigned long long seed) {
    int row = blockIdx.y, panel = blockIdx.x, lane = threadIdx.x;
    __shared__ float tile[128];
    int col = panel * 128 + lane;
    tile[lane] = __bfloat162float(x[static_cast<int64_t>(row) * cols + col]) * (hash_sign(seed, col) ? -1.f : 1.f);
    __syncthreads();
    for (int stride = 1; stride < 128; stride *= 2) {
        float a = tile[lane & ~stride], b = tile[lane | stride];
        __syncthreads();
        tile[lane] = (lane & stride) ? a - b : a + b;
        __syncthreads();
    }
    out[static_cast<int64_t>(row) * cols + col] = __float2bfloat16(tile[lane] * 0.08838834764831845f);
}

// Inverse of rht_bf16_kernel: since rht(x) = x @ (D @ H), inverse is y @ (H @ D).
__global__ void irht_bf16_kernel(const __nv_bfloat16* x, __nv_bfloat16* out, int rows, int cols,
                                 unsigned long long seed) {
    int row = blockIdx.y, panel = blockIdx.x, lane = threadIdx.x;
    __shared__ float tile[128];
    int col = panel * 128 + lane;
    tile[lane] = __bfloat162float(x[static_cast<int64_t>(row) * cols + col]);
    __syncthreads();
    for (int stride = 1; stride < 128; stride *= 2) {
        float a = tile[lane & ~stride], b = tile[lane | stride];
        __syncthreads();
        tile[lane] = (lane & stride) ? a - b : a + b;
        __syncthreads();
    }
    float sign = hash_sign(seed, col) ? -1.f : 1.f;
    out[static_cast<int64_t>(row) * cols + col] = __float2bfloat16(tile[lane] * 0.08838834764831845f * sign);
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
    return v;
}

__device__ __forceinline__ int64_t cutlass_blocked_scale_idx(int64_t row, int64_t col_group, int64_t k) {
    int64_t col_tiles = k >> 6;
    int64_t row_tile = row >> 7;
    int64_t r_in = row & 127;
    int64_t r_sub = r_in >> 5;
    int64_t r_mod = r_in & 31;
    int64_t col_tile = col_group >> 2;
    int64_t c_mod = col_group & 3;
    int64_t tile = row_tile * col_tiles + col_tile;
    return (tile << 9) + (r_mod << 4) + (r_sub << 2) + c_mod;
}

__device__ __forceinline__ void fast_quantize_16_ptx(
    const float vals[16], float gmax, float global_scale,
    uint64_t* packed_out, unsigned char* scale_out) {
    float raw_scale = gmax / (6.f * global_scale);
    unsigned char sbits = static_cast<unsigned char>(
        __nv_cvt_float_to_fp8(fminf(fmaxf(raw_scale, 0.f), 448.f), __NV_SATFINITE, __NV_E4M3));
    float s = recipe::fp8_value(sbits) * global_scale;
    float inv_s = s > 0.f ? (1.f / s) : 0.f;
    uint64_t packed = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float2 pair = make_float2(vals[2 * i] * inv_s, vals[2 * i + 1] * inv_s);
        unsigned char b = static_cast<unsigned char>(
            __nv_cvt_float2_to_fp4x2(pair, __NV_E2M1, cudaRoundNearest));
        packed |= (static_cast<uint64_t>(b) << (8 * i));
    }
    *packed_out = packed;
    *scale_out = sbits;
}

// Single-pass block-per-row fused rowwise-amax + Blackwell PTX e2m1x2 quantizer +
// optional direct CUTLASS blocked-scale writer (1 HBM read of BF16 x, 0 intermediates).
// Requires num_groups = K/16 <= 1024 (K <= 16384).
__global__ void quantize_fast_bf16_row_kernel(
    const __nv_bfloat16* __restrict__ x,
    unsigned char* __restrict__ data,
    unsigned char* __restrict__ scales,
    unsigned char* __restrict__ blocked_scales,
    float* __restrict__ global_out,
    int64_t rows, int64_t k, bool write_scales, bool write_blocked) {
    int64_t row = blockIdx.x;
    if (row >= rows) return;
    int64_t num_groups = k >> 4;
    int tid = threadIdx.x;
    float vals[16];
    float gmax = 0.f;
    if (tid < num_groups) {
        const uint4* vec = reinterpret_cast<const uint4*>(x + row * k + static_cast<int64_t>(tid) * 16);
        uint4 lo = vec[0];
        uint4 hi = vec[1];
        const uint32_t words[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            __nv_bfloat162 p;
            memcpy(&p, &words[i], sizeof(uint32_t));
            float2 f = __bfloat1622float2(p);
            vals[2 * i] = f.x;
            vals[2 * i + 1] = f.y;
            gmax = fmaxf(gmax, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
    }
    float wmax = warp_reduce_max(gmax);
    __shared__ float smax[32];
    int lane = tid & 31;
    int warp = tid >> 5;
    if (lane == 0) smax[warp] = wmax;
    __syncthreads();
    int nwarps = (blockDim.x + 31) >> 5;
    if (warp == 0) {
        float v = lane < nwarps ? smax[lane] : 0.f;
        v = warp_reduce_max(v);
        if (lane == 0) {
            float gs = fmaxf(v / (6.f * 448.f * (16.f / 17.f)), 1.17549435e-38f);
            smax[0] = gs;
            global_out[row] = gs;
        }
    }
    __syncthreads();
    if (tid < num_groups) {
        float gs = smax[0];
        uint64_t packed;
        unsigned char sbits;
        fast_quantize_16_ptx(vals, gmax, gs, &packed, &sbits);
        reinterpret_cast<uint64_t*>(data)[row * num_groups + tid] = packed;
        if (write_scales) scales[row * num_groups + tid] = sbits;
        if (write_blocked) blocked_scales[cutlass_blocked_scale_idx(row, tid, k)] = sbits;
    }
}

// Single-pass fused 128-panel RHT + rowwise-amax + PTX e2m1x2 quantize + CUTLASS blocked scales.
// Designed for MLA Q_nope (K=512, or any K % 128 == 0, K <= 1024).
__global__ void rht_quantize_fast_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    unsigned char* __restrict__ data,
    unsigned char* __restrict__ blocked_scales,
    float* __restrict__ global_out,
    int64_t rows, int64_t k, unsigned long long rht_seed, bool write_blocked) {
    int64_t row = blockIdx.x;
    if (row >= rows) return;
    int col = threadIdx.x;
    int panel = col >> 7;
    int plane = col & 127;
    extern __shared__ float smem[];  // k floats for RHT + 32 floats for warp_max
    float* tile = smem;
    float* smax = smem + k;

    float v = __bfloat162float(x[row * k + col]) * (hash_sign(rht_seed, col) ? -1.f : 1.f);
    tile[col] = v;
    __syncthreads();
    int base = panel << 7;
    for (int stride = 1; stride < 128; stride <<= 1) {
        float a = tile[base + (plane & ~stride)];
        float b = tile[base + (plane | stride)];
        __syncthreads();
        tile[col] = (plane & stride) ? (a - b) : (a + b);
        __syncthreads();
    }
    float rot = tile[col] * 0.08838834764831845f;
    tile[col] = rot;

    float wmax = warp_reduce_max(fabsf(rot));
    int lane = col & 31;
    int warp = col >> 5;
    if (lane == 0) smax[warp] = wmax;
    __syncthreads();
    int nwarps = k >> 5;
    if (warp == 0) {
        float m = lane < nwarps ? smax[lane] : 0.f;
        m = warp_reduce_max(m);
        if (lane == 0) {
            float gs = fmaxf(m / (6.f * 448.f * (16.f / 17.f)), 1.17549435e-38f);
            smax[0] = gs;
            global_out[row] = gs;
        }
    }
    __syncthreads();

    int num_groups = static_cast<int>(k >> 4);
    if (col < num_groups) {
        float vals[16];
        float gmax = 0.f;
        int off = col << 4;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            vals[i] = tile[off + i];
            gmax = fmaxf(gmax, fabsf(vals[i]));
        }
        uint64_t packed;
        unsigned char sbits;
        fast_quantize_16_ptx(vals, gmax, smax[0], &packed, &sbits);
        reinterpret_cast<uint64_t*>(data)[row * num_groups + col] = packed;
        if (write_blocked) blocked_scales[cutlass_blocked_scale_idx(row, col, k)] = sbits;
    }
}

// Single-pass 128-bit vectorized post-GEMM global scale application on BF16 [M, N] (N % 8 == 0).
__global__ void apply_scales_bf16_vec8_kernel(
    __nv_bfloat16* __restrict__ out,
    const float* __restrict__ ga,
    const float* __restrict__ gb,
    int64_t m, int64_t n, bool ga_row, bool gb_row) {
    int64_t vec_cols = n >> 3;
    int64_t total_vecs = m * vec_cols;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_vecs) return;
    int64_t row = idx / vec_cols;
    int64_t col8 = idx % vec_cols;
    int64_t col = col8 << 3;
    float a = ga[ga_row ? row : 0];
    uint4* ptr = reinterpret_cast<uint4*>(out) + idx;
    uint4 raw = *ptr;
    uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
    if (!gb_row) {
        float s = a * gb[0];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            __nv_bfloat162 p;
            memcpy(&p, &words[i], sizeof(uint32_t));
            float2 f = __bfloat1622float2(p);
            __nv_bfloat162 q = __floats2bfloat162_rn(f.x * s, f.y * s);
            memcpy(&words[i], &q, sizeof(uint32_t));
        }
    } else {
        float4 b0 = reinterpret_cast<const float4*>(gb + col)[0];
        float4 b1 = reinterpret_cast<const float4*>(gb + col)[1];
        float bs[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            __nv_bfloat162 p;
            memcpy(&p, &words[i], sizeof(uint32_t));
            float2 f = __bfloat1622float2(p);
            __nv_bfloat162 q = __floats2bfloat162_rn(f.x * (a * bs[2 * i]), f.y * (a * bs[2 * i + 1]));
            memcpy(&words[i], &q, sizeof(uint32_t));
        }
    }
    *ptr = make_uint4(words[0], words[1], words[2], words[3]);
}

// Single-pass 128-bit vectorized MLA epilogue:
// logits[m, n] = (logits[m, n] * ga[m] * gb[n] + rope[m, n]) * scale
__global__ void mla_fuse_scale_rope_bf16_kernel(
    __nv_bfloat16* __restrict__ logits,
    const __nv_bfloat16* __restrict__ rope,
    const float* __restrict__ ga,
    const float* __restrict__ gb,
    float inv_sqrt_d,
    int64_t m, int64_t n, bool ga_row, bool gb_row) {
    int64_t vec_cols = n >> 3;
    int64_t total_vecs = m * vec_cols;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_vecs) return;
    int64_t row = idx / vec_cols;
    int64_t col = (idx % vec_cols) << 3;
    float a_scaled = ga[ga_row ? row : 0] * inv_sqrt_d;
    uint4* lptr = reinterpret_cast<uint4*>(logits) + idx;
    uint4 lraw = *lptr;
    uint4 rraw = reinterpret_cast<const uint4*>(rope)[idx];
    uint32_t lw[4] = {lraw.x, lraw.y, lraw.z, lraw.w};
    uint32_t rw[4] = {rraw.x, rraw.y, rraw.z, rraw.w};
    float bs[8];
    if (gb_row) {
        float4 b0 = reinterpret_cast<const float4*>(gb + col)[0];
        float4 b1 = reinterpret_cast<const float4*>(gb + col)[1];
        bs[0] = b0.x; bs[1] = b0.y; bs[2] = b0.z; bs[3] = b0.w;
        bs[4] = b1.x; bs[5] = b1.y; bs[6] = b1.z; bs[7] = b1.w;
    } else {
        float b = gb[0];
        #pragma unroll
        for (int i = 0; i < 8; ++i) bs[i] = b;
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        __nv_bfloat162 lp, rp;
        memcpy(&lp, &lw[i], sizeof(uint32_t));
        memcpy(&rp, &rw[i], sizeof(uint32_t));
        float2 lf = __bfloat1622float2(lp);
        float2 rf = __bfloat1622float2(rp);
        float o0 = fmaf(lf.x, a_scaled * bs[2 * i], rf.x * inv_sqrt_d);
        float o1 = fmaf(lf.y, a_scaled * bs[2 * i + 1], rf.y * inv_sqrt_d);
        __nv_bfloat162 out_pair = __floats2bfloat162_rn(o0, o1);
        memcpy(&lw[i], &out_pair, sizeof(uint32_t));
    }
    *lptr = make_uint4(lw[0], lw[1], lw[2], lw[3]);
}
}

std::vector<torch::Tensor> quantize(torch::Tensor x, torch::Tensor global, bool eden, int64_t seed) {
    TORCH_CHECK(x.is_cuda() && (x.scalar_type() == torch::kFloat32 || x.scalar_type() == torch::kBFloat16) && x.is_contiguous(),
                "x must be contiguous CUDA float32 or bfloat16");
    TORCH_CHECK(x.dim() == 2 && x.size(1) % 16 == 0, "K must be divisible by 16");
    TORCH_CHECK(global.is_cuda() && global.is_contiguous() && global.scalar_type() == torch::kFloat32 &&
                (global.numel()==1 || global.numel()==x.size(0)), "global scale must be scalar or one CUDA float32 per row");
    int groups = x.numel() / 16;
    auto data = torch::empty({x.size(0), x.size(1)/2}, x.options().dtype(torch::kUInt8));
    auto scales = torch::empty({x.size(0), x.size(1)/16}, x.options().dtype(torch::kUInt8));
    auto stream = c10::cuda::getCurrentCUDAStream(x.get_device()).stream();
    if (x.scalar_type() == torch::kBFloat16) {
        quantize_bf16_kernel<<<(groups+127)/128,128,0,stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
            global.data_ptr<float>(),
            data.data_ptr<unsigned char>(), scales.data_ptr<unsigned char>(),
            groups, eden, seed, x.size(1)/16, global.numel()>1);
    } else {
        quantize_kernel<<<(groups+127)/128,128,0,stream>>>(x.data_ptr<float>(), global.data_ptr<float>(),
            data.data_ptr<unsigned char>(), scales.data_ptr<unsigned char>(), groups, eden, seed,
            x.size(1)/16, global.numel()>1);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {data, scales};
}
torch::Tensor dequantize(torch::Tensor data, torch::Tensor scales, torch::Tensor global) {
    TORCH_CHECK(data.is_cuda() && scales.is_cuda() && global.is_cuda(), "CUDA tensors required");
    TORCH_CHECK(data.scalar_type() == torch::kUInt8 && scales.scalar_type() == torch::kUInt8, "uint8 payload required");
    TORCH_CHECK(data.dim() == 2 && scales.dim() == 2 && data.size(1) % 8 == 0 &&
                scales.size(0) == data.size(0) && scales.size(1) == data.size(1)/8, "invalid packed shape");
    TORCH_CHECK(global.is_contiguous() && global.scalar_type()==torch::kFloat32 &&
                (global.numel()==1 || global.numel()==data.size(0)), "invalid row/global scale shape");
    auto out = torch::empty({data.size(0),data.size(1)*2}, data.options().dtype(torch::kFloat32));
    int groups = scales.numel();
    auto stream = c10::cuda::getCurrentCUDAStream(data.get_device()).stream();
    dequant_kernel<<<(groups*16+255)/256,256,0,stream>>>(data.data_ptr<unsigned char>(), scales.data_ptr<unsigned char>(),
        global.data_ptr<float>(), out.data_ptr<float>(), groups, data.size(1)*2, global.numel()>1);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
torch::Tensor dequantize_bf16(torch::Tensor data, torch::Tensor scales, torch::Tensor global) {
    TORCH_CHECK(data.is_cuda() && scales.is_cuda() && global.is_cuda(), "CUDA tensors required");
    TORCH_CHECK(data.scalar_type() == torch::kUInt8 && scales.scalar_type() == torch::kUInt8 &&
                data.is_contiguous() && scales.is_contiguous(), "contiguous uint8 payload required");
    TORCH_CHECK(data.dim() == 2 && scales.dim() == 2 && data.size(1) % 8 == 0 &&
                scales.size(0) == data.size(0) && scales.size(1) == data.size(1)/8, "invalid packed shape");
    TORCH_CHECK(global.is_contiguous() && global.scalar_type()==torch::kFloat32 &&
                (global.numel()==1 || global.numel()==data.size(0)), "invalid row/global scale shape");
    auto out = torch::empty({data.size(0), data.size(1)*2}, data.options().dtype(torch::kBFloat16));
    int groups = scales.numel();
    auto stream = c10::cuda::getCurrentCUDAStream(data.get_device()).stream();
    dequant_bf16_kernel<<<(groups+127)/128,128,0,stream>>>(
        data.data_ptr<unsigned char>(), scales.data_ptr<unsigned char>(),
        global.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
        groups, scales.size(1), global.numel()>1);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
torch::Tensor gemm(torch::Tensor a, torch::Tensor sa, torch::Tensor ga,
                   torch::Tensor b, torch::Tensor sb, torch::Tensor gb) {
    TORCH_CHECK(a.is_cuda() && b.is_cuda() && a.scalar_type() == torch::kUInt8 && b.scalar_type() == torch::kUInt8, "packed CUDA inputs required");
    TORCH_CHECK(a.dim()==2 && b.dim()==2 && a.size(1)==b.size(1) && a.size(1)%8==0, "packed K mismatch");
    TORCH_CHECK(sa.size(0)==a.size(0) && sb.size(0)==b.size(0) && sa.size(1)==a.size(1)/8 && sb.size(1)==b.size(1)/8, "scale shape mismatch");
    int m=a.size(0), n=b.size(0), k=a.size(1)*2;
    auto out=torch::empty({m,n}, a.options().dtype(torch::kFloat32));
    auto stream=c10::cuda::getCurrentCUDAStream(a.get_device()).stream();
    gemm_kernel<<<nvfp4_tiles::grid((n+127)/128,m),128,0,stream>>>(a.data_ptr<unsigned char>(),sa.data_ptr<unsigned char>(),ga.data_ptr<float>(),
        b.data_ptr<unsigned char>(),sb.data_ptr<unsigned char>(),gb.data_ptr<float>(),out.data_ptr<float>(),m,n,k,
        ga.numel()>1,gb.numel()>1);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
torch::Tensor rht(torch::Tensor x, int64_t seed) {
    TORCH_CHECK(x.is_cuda() && (x.scalar_type()==torch::kFloat32 || x.scalar_type()==torch::kBFloat16) && x.is_contiguous(),
                "contiguous CUDA float32 or bfloat16 required");
    TORCH_CHECK(x.dim()==2 && x.size(1)%128==0, "RHT dimension must be divisible by 128");
    auto out=torch::empty_like(x);
    auto stream=c10::cuda::getCurrentCUDAStream(x.get_device()).stream();
    if (x.scalar_type() == torch::kBFloat16) {
        rht_bf16_kernel<<<dim3(x.size(1)/128,x.size(0)),128,0,stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
            x.size(0),x.size(1),seed);
    } else {
        rht_kernel<<<dim3(x.size(1)/128,x.size(0)),128,0,stream>>>(x.data_ptr<float>(),out.data_ptr<float>(),x.size(0),x.size(1),seed);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

std::vector<torch::Tensor> quantize_fast_bf16(torch::Tensor x, bool want_scales, bool want_blocked) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kBFloat16 && x.is_contiguous(),
                "quantize_fast_bf16 requires contiguous CUDA bfloat16");
    TORCH_CHECK(x.dim() == 2 && x.size(1) % 16 == 0 && x.size(1) <= 16384,
                "K must be divisible by 16 and <= 16384");
    int64_t m = x.size(0), k = x.size(1);
    bool aligned = (m % 128 == 0) && (k % 256 == 0);
    bool do_blocked = want_blocked && aligned;
    auto data = torch::empty({m, k / 2}, x.options().dtype(torch::kUInt8));
    auto scales = want_scales
        ? torch::empty({m, k / 16}, x.options().dtype(torch::kUInt8))
        : torch::empty({0}, x.options().dtype(torch::kUInt8));
    auto blocked = do_blocked
        ? torch::empty({m * (k / 16)}, x.options().dtype(torch::kUInt8))
        : torch::empty({0}, x.options().dtype(torch::kUInt8));
    auto global_out = torch::empty({m}, x.options().dtype(torch::kFloat32));
    int threads = static_cast<int>(((k / 16 + 31) / 32) * 32);
    auto stream = c10::cuda::getCurrentCUDAStream(x.get_device()).stream();
    quantize_fast_bf16_row_kernel<<<static_cast<unsigned>(m), threads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
        data.data_ptr<unsigned char>(),
        want_scales ? scales.data_ptr<unsigned char>() : nullptr,
        do_blocked ? blocked.data_ptr<unsigned char>() : nullptr,
        global_out.data_ptr<float>(),
        m, k, want_scales, do_blocked);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {data, scales, blocked, global_out};
}

std::vector<torch::Tensor> rht_quantize_fast_bf16(torch::Tensor x, int64_t rht_seed) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kBFloat16 && x.is_contiguous(),
                "rht_quantize_fast_bf16 requires contiguous CUDA bfloat16");
    TORCH_CHECK(x.dim() == 2 && x.size(1) % 128 == 0 && x.size(1) <= 1024,
                "K must be divisible by 128 and <= 1024");
    int64_t m = x.size(0), k = x.size(1);
    bool aligned = (m % 128 == 0) && (k % 256 == 0);
    auto data = torch::empty({m, k / 2}, x.options().dtype(torch::kUInt8));
    auto blocked = aligned
        ? torch::empty({m * (k / 16)}, x.options().dtype(torch::kUInt8))
        : torch::empty({0}, x.options().dtype(torch::kUInt8));
    auto global_out = torch::empty({m}, x.options().dtype(torch::kFloat32));
    size_t smem_bytes = static_cast<size_t>(k + 32) * sizeof(float);
    auto stream = c10::cuda::getCurrentCUDAStream(x.get_device()).stream();
    rht_quantize_fast_bf16_kernel<<<static_cast<unsigned>(m), static_cast<unsigned>(k), smem_bytes, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
        data.data_ptr<unsigned char>(),
        aligned ? blocked.data_ptr<unsigned char>() : nullptr,
        global_out.data_ptr<float>(),
        m, k, static_cast<unsigned long long>(rht_seed), aligned);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {data, blocked, global_out};
}

torch::Tensor apply_scales_bf16_inplace(torch::Tensor out, torch::Tensor ga, torch::Tensor gb) {
    TORCH_CHECK(out.is_cuda() && out.scalar_type() == torch::kBFloat16 && out.is_contiguous(),
                "out must be contiguous CUDA bfloat16");
    TORCH_CHECK(out.dim() == 2 && out.size(1) % 8 == 0, "N must be divisible by 8");
    int64_t m = out.size(0), n = out.size(1);
    int64_t total_vecs = m * (n >> 3);
    auto stream = c10::cuda::getCurrentCUDAStream(out.get_device()).stream();
    apply_scales_bf16_vec8_kernel<<<static_cast<unsigned>((total_vecs + 255) / 256), 256, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
        ga.data_ptr<float>(), gb.data_ptr<float>(),
        m, n, ga.numel() > 1, gb.numel() > 1);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

torch::Tensor mla_fuse_scale_rope_bf16(torch::Tensor logits, torch::Tensor rope,
                                       torch::Tensor ga, torch::Tensor gb, double inv_sqrt_d) {
    TORCH_CHECK(logits.is_cuda() && rope.is_cuda() &&
                logits.scalar_type() == torch::kBFloat16 && rope.scalar_type() == torch::kBFloat16 &&
                logits.is_contiguous() && rope.is_contiguous(),
                "logits and rope must be contiguous CUDA bfloat16");
    TORCH_CHECK(logits.dim() == 2 && logits.sizes() == rope.sizes() && logits.size(1) % 8 == 0,
                "shape mismatch or N not divisible by 8");
    int64_t m = logits.size(0), n = logits.size(1);
    int64_t total_vecs = m * (n >> 3);
    auto stream = c10::cuda::getCurrentCUDAStream(logits.get_device()).stream();
    mla_fuse_scale_rope_bf16_kernel<<<static_cast<unsigned>((total_vecs + 255) / 256), 256, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(logits.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(rope.data_ptr<at::BFloat16>()),
        ga.data_ptr<float>(), gb.data_ptr<float>(),
        static_cast<float>(inv_sqrt_d), m, n, ga.numel() > 1, gb.numel() > 1);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return logits;
}

torch::Tensor irht_bf16(torch::Tensor x, int64_t seed) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type()==torch::kBFloat16 && x.is_contiguous(),
                "contiguous CUDA bfloat16 required");
    TORCH_CHECK(x.dim()==2 && x.size(1)%128==0, "iRHT dimension must be divisible by 128");
    auto out=torch::empty_like(x);
    auto stream=c10::cuda::getCurrentCUDAStream(x.get_device()).stream();
    irht_bf16_kernel<<<dim3(x.size(1)/128,x.size(0)),128,0,stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
        x.size(0),x.size(1),seed);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("quantize", &quantize); m.def("dequantize", &dequantize);
    m.def("dequantize_bf16", &dequantize_bf16);
    m.def("quantize_fast_bf16", &quantize_fast_bf16);
    m.def("rht_quantize_fast_bf16", &rht_quantize_fast_bf16);
    m.def("apply_scales_bf16_inplace", &apply_scales_bf16_inplace);
    m.def("mla_fuse_scale_rope_bf16", &mla_fuse_scale_rope_bf16);
    m.def("gemm", &gemm); m.def("rht", &rht); m.def("irht_bf16", &irht_bf16);
}
