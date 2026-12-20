#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include "nvfp4_math.cuh"
#include "division_free_tile_raster.cuh"

static __device__ __forceinline__ bool rht_sign(unsigned long long seed, int column) {
    unsigned long long x = seed ^ (static_cast<unsigned long long>(column) * 0x9e3779b97f4a7c15ULL);
    x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27; x *= 0x94d049bb133111ebULL;
    return (x ^ (x >> 31)) & 1;
}
#include "tma_requant.cuh"
namespace {

template<bool Packed, bool Transpose, bool Prepass>
__global__ void transform_quantize(const float* dense, const unsigned char* data,
                                   const unsigned char* input_scales, const float* input_global,
                                   float* maximum, const float* output_global,
                                   unsigned char* output_data, unsigned char* output_scales,
                                   int source_rows, int source_cols, int output_rows, int output_cols,
                                   unsigned long long rotation_seed, unsigned long long rounding_seed,
                                   bool row_global=false) {
    nvfp4_tiles::Tile tile_index;
    int row = tile_index.row, panel = tile_index.panel, lane = threadIdx.x;
    if (row >= output_rows) return;
    int col = panel * 128 + lane;
    int original_row = Transpose ? col : row;
    int original_col = Transpose ? row : col;
    float value = 0.f;
    if (original_row < source_rows && original_col < source_cols) {
        if constexpr (Packed) {
            int p = original_row * (source_cols / 2) + (original_col >> 1);
            unsigned char byte = data[p];
            unsigned code = (original_col & 1) ? byte >> 4 : byte & 15;
            int s = original_row * (source_cols / 16) + (original_col >> 4);
            value = recipe::level(code) * recipe::fp8_value(input_scales[s]) * input_global[row_global?original_row:0];
        } else {
            value = dense[original_row * source_cols + original_col];
        }
    }
    __shared__ float mma_input[128], scratch[128];
    mma_input[lane] = value * (rht_sign(rotation_seed, col) ? -1.f : 1.f);
    __syncthreads();
    // The first warp executes eight H16 MMAs and keeps all three H8
    // butterfly stages in registers. The remaining warps stage/consume data.
    if (lane < 32) nvfp4_rht::h8_h16_mma(mma_input, scratch);
    __syncthreads();
    if constexpr (Prepass) {
        // The first pass emits only a scalar maximum per tile. The second
        // repeats RHT and hands the accumulator directly to EDEN registers.
        if (lane == 0) {
            float tile_max = 0.f;
            #pragma unroll
            for (int i = 0; i < 128; ++i)
                tile_max = fmaxf(tile_max, fabsf(scratch[i]));
            atomicMax(reinterpret_cast<unsigned*>(maximum), __float_as_uint(tile_max));
        }
    } else if (lane < 8) {
        // Register-local reinterpretation: each lane gathers a complete
        // 16-element microscale group from the transformed CTA accumulator.
        float values[16], amax = 0.f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            values[i] = scratch[lane * 16 + i];
            amax = fmaxf(amax, fabsf(values[i]));
        }
        float global = *output_global;
        float best_error = INFINITY, corrected = 0.f;
        unsigned char code[16];
        // Select the lower-error 6- or 4-based scale before EDEN correction,
        // matching the forward quantizer's complete 4/6 rule.
        #pragma unroll
        for (int trial = 0; trial < 2; ++trial) {
            float divisor = trial == 0 ? 6.f : 4.f;
            float scale = recipe::m3_floor(amax / (divisor * global));
            scale = fmaxf(scale, amax > 0.f ? 0.001953125f : 0.f);
            scale = recipe::fp8_value(recipe::fp8_nearest(scale));
            float xx = 0.f, xy = 0.f, error = 0.f;
            unsigned char candidate[16];
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                candidate[i] = recipe::encode(scale > 0.f ? values[i] / (scale * global) : 0.f);
                float back = recipe::level(candidate[i]) * scale * global;
                float delta = values[i] - back;
                error += delta * delta;
                xx += values[i] * values[i];
                xy += values[i] * back;
            }
            if (error < best_error) {
                best_error = error;
                corrected = xy > 0.f ? scale * (xx / xy) : scale;
                #pragma unroll
                for (int i = 0; i < 16; ++i) code[i] = candidate[i];
            }
        }
        // EDEN's scalar correction preserves the projection of each group.
        int group = row * (output_cols / 16) + panel * 8 + lane;
        if (amax > 0.f)
            corrected = fmaxf(corrected, recipe::fp8_ceil_value(amax/(6.f*global)));
        output_scales[group] = recipe::fp8_stochastic(corrected, rounding_seed, group);
        float output_scale = recipe::fp8_value(output_scales[group]) * global;
        curandStatePhilox4_32_10_t value_rng;
        recipe::init_value_rounding(&value_rng, rounding_seed, group);
        int byte_base = row * (output_cols / 2) + panel * 64 + lane * 8;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            unsigned low = output_scale > 0.f
                ? recipe::encode_stochastic(values[2*i]/output_scale, &value_rng) : code[2*i];
            unsigned high = output_scale > 0.f
                ? recipe::encode_stochastic(values[2*i+1]/output_scale, &value_rng) : code[2*i+1];
            output_data[byte_base+i] = low | (high << 4);
        }
    }
}

__global__ void finish_global(const float* maximum, float* global) {
    global[0] = fmaxf(maximum[0] / (6.f * 448.f * (16.f / 17.f)), 1.17549435e-38f);
}

template<bool Packed, bool Transpose>
std::vector<torch::Tensor> launch(torch::Tensor dense, torch::Tensor data,
                                  torch::Tensor scales, torch::Tensor input_global,
                                  int rows, int cols, int64_t rotation_seed, int64_t rounding_seed) {
    int output_rows = Transpose ? cols : rows;
    int reduction = Transpose ? rows : cols;
    int output_cols = (reduction + 127) & ~127;
    auto opts = (Packed ? data : dense).options();
    auto max = torch::zeros({}, opts.dtype(torch::kFloat32));
    auto global = torch::empty({}, opts.dtype(torch::kFloat32));
    auto out_data = torch::empty({output_rows, output_cols/2}, opts.dtype(torch::kUInt8));
    auto out_scales = torch::empty({output_rows, output_cols/16}, opts.dtype(torch::kUInt8));
    auto stream = c10::cuda::getCurrentCUDAStream((Packed ? data : dense).get_device()).stream();
    dim3 grid = nvfp4_tiles::grid(output_cols/128, output_rows);
    auto d = Packed ? nullptr : dense.data_ptr<float>();
    auto p = Packed ? data.data_ptr<unsigned char>() : nullptr;
    auto s = Packed ? scales.data_ptr<unsigned char>() : nullptr;
    auto g = Packed ? input_global.data_ptr<float>() : nullptr;
    if constexpr (Packed && Transpose) {
        if (cols % 32 == 0) {
            CUtensorMap map=make_fp4_tensor_map(p,rows,cols);
            dim3 row_grid=nvfp4_tiles::row_grid(output_rows);
            tma_requantize_transpose<true><<<row_grid,32,0,stream>>>(map,s,g,max.data_ptr<float>(),nullptr,
                nullptr,nullptr,nullptr,rows,cols,output_rows,output_cols,rotation_seed,rounding_seed,input_global.numel()>1);
        } else {
            transform_quantize<Packed,Transpose,true><<<grid,128,0,stream>>>(d,p,s,g,max.data_ptr<float>(),nullptr,
                nullptr,nullptr,rows,cols,output_rows,output_cols,rotation_seed,rounding_seed,input_global.numel()>1);
        }
    } else {
        transform_quantize<Packed,Transpose,true><<<grid,128,0,stream>>>(d,p,s,g,max.data_ptr<float>(),nullptr,
            nullptr,nullptr,rows,cols,output_rows,output_cols,rotation_seed,rounding_seed);
    }
    finish_global<<<1,1,0,stream>>>(max.data_ptr<float>(),global.data_ptr<float>());
    if constexpr (Packed && Transpose) {
        if (cols % 32 == 0) {
            CUtensorMap map=make_fp4_tensor_map(p,rows,cols);
            dim3 row_grid=nvfp4_tiles::row_grid(output_rows);
            tma_requantize_transpose<false><<<row_grid,32,0,stream>>>(map,s,g,nullptr,global.data_ptr<float>(),
                out_data.data_ptr<unsigned char>(),out_scales.data_ptr<unsigned char>(),nullptr,
                rows,cols,output_rows,output_cols,rotation_seed,rounding_seed,input_global.numel()>1);
        } else {
            transform_quantize<Packed,Transpose,false><<<grid,128,0,stream>>>(d,p,s,g,nullptr,global.data_ptr<float>(),
                out_data.data_ptr<unsigned char>(),out_scales.data_ptr<unsigned char>(),
                rows,cols,output_rows,output_cols,rotation_seed,rounding_seed,input_global.numel()>1);
        }
    } else {
        transform_quantize<Packed,Transpose,false><<<grid,128,0,stream>>>(d,p,s,g,nullptr,global.data_ptr<float>(),
            out_data.data_ptr<unsigned char>(),out_scales.data_ptr<unsigned char>(),
            rows,cols,output_rows,output_cols,rotation_seed,rounding_seed);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out_data,out_scales,global};
}

torch::Tensor debug_packed_transform(torch::Tensor data, torch::Tensor scales,
                                     torch::Tensor global, int64_t rotation_seed) {
    int rows=data.size(0), cols=data.size(1)*2, output_cols=(rows+127)&~127;
    TORCH_CHECK(cols%32==0,"debug TMA transform requires 32-column alignment");
    auto transformed=torch::empty({cols,2*output_cols},global.options());
    auto maximum=torch::zeros({},global.options());
    CUtensorMap map=make_fp4_tensor_map(data.data_ptr<unsigned char>(),rows,cols);
    auto stream=c10::cuda::getCurrentCUDAStream(data.get_device()).stream();
    tma_requantize_transpose<true><<<nvfp4_tiles::row_grid(cols),32,0,stream>>>(
        map,scales.data_ptr<unsigned char>(),global.data_ptr<float>(),
        maximum.data_ptr<float>(),nullptr,nullptr,nullptr,transformed.data_ptr<float>(),
        rows,cols,cols,output_cols,rotation_seed,0,global.numel()>1);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return transformed;
}
}

std::vector<torch::Tensor> from_dense(torch::Tensor x, bool transpose,
                                       int64_t rotation_seed, int64_t rounding_seed) {
    TORCH_CHECK(x.is_cuda() && x.dim()==2 && x.scalar_type()==torch::kFloat32 && x.is_contiguous(),
                "dense RHT requires contiguous CUDA float32 matrix");
    if (transpose)
        return launch<false,true>(x,torch::Tensor(),torch::Tensor(),torch::Tensor(),
                                  x.size(0),x.size(1),rotation_seed,rounding_seed);
    return launch<false,false>(x,torch::Tensor(),torch::Tensor(),torch::Tensor(),
                               x.size(0),x.size(1),rotation_seed,rounding_seed);
}

std::vector<torch::Tensor> from_packed_transpose(torch::Tensor data, torch::Tensor scales,
                                                 torch::Tensor global, int64_t rotation_seed,
                                                 int64_t rounding_seed) {
    TORCH_CHECK(data.is_cuda() && scales.is_cuda() && global.is_cuda() && data.dim()==2 &&
                scales.dim()==2 && data.scalar_type()==torch::kUInt8 && scales.scalar_type()==torch::kUInt8 &&
                data.is_contiguous() && scales.is_contiguous() && data.size(1)%8==0 &&
                scales.size(0)==data.size(0) && scales.size(1)==data.size(1)/8 &&
                global.scalar_type()==torch::kFloat32 && global.is_contiguous() &&
                (global.numel()==1 || global.numel()==data.size(0)),
                "invalid packed input for transpose requantization");
    return launch<true,true>(torch::Tensor(),data,scales,global,
                             data.size(0),data.size(1)*2,rotation_seed,rounding_seed);
}

torch::Tensor packed_transpose_global(torch::Tensor data, torch::Tensor scales,
                                      torch::Tensor input_global, int64_t rotation_seed) {
    TORCH_CHECK(data.is_cuda() && scales.is_cuda() && input_global.is_cuda() &&
                data.dim()==2 && scales.dim()==2 && data.scalar_type()==torch::kUInt8 &&
                scales.scalar_type()==torch::kUInt8 && data.is_contiguous() &&
                scales.is_contiguous() && data.size(1)%8==0 &&
                scales.size(0)==data.size(0) && scales.size(1)==data.size(1)/8 &&
                input_global.scalar_type()==torch::kFloat32 && input_global.is_contiguous() &&
                (input_global.numel()==1 || input_global.numel()==data.size(0)),
                "invalid packed input for RHT global scale");
    int rows=data.size(0), cols=data.size(1)*2;
    int output_rows=cols, output_cols=(rows+127)&~127;
    auto maximum=torch::zeros({},input_global.options());
    auto global=torch::empty({},input_global.options());
    auto stream=c10::cuda::getCurrentCUDAStream(data.get_device()).stream();
    if (cols%32==0) {
        CUtensorMap map=make_fp4_tensor_map(data.data_ptr<unsigned char>(),rows,cols);
        tma_requantize_transpose<true><<<nvfp4_tiles::row_grid(output_rows),32,0,stream>>>(
            map,scales.data_ptr<unsigned char>(),input_global.data_ptr<float>(),
            maximum.data_ptr<float>(),nullptr,nullptr,nullptr,nullptr,
            rows,cols,output_rows,output_cols,rotation_seed,0,input_global.numel()>1);
    } else {
        transform_quantize<true,true,true><<<nvfp4_tiles::grid(output_cols/128,output_rows),128,0,stream>>>(
            nullptr,data.data_ptr<unsigned char>(),scales.data_ptr<unsigned char>(),
            input_global.data_ptr<float>(),maximum.data_ptr<float>(),nullptr,
            nullptr,nullptr,rows,cols,output_rows,output_cols,rotation_seed,0,input_global.numel()>1);
    }
    finish_global<<<1,1,0,stream>>>(maximum.data_ptr<float>(),global.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return global;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("from_dense", &from_dense);
    m.def("from_packed_transpose", &from_packed_transpose);
    m.def("debug_packed_transform", &debug_packed_transform);
    m.def("packed_transpose_global", &packed_transpose_global);
}
