#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include "nvfp4_group_quant.cuh"
#include "h8_h16_mma.cuh"

namespace {
__device__ __forceinline__ bool sign_bit(unsigned long long seed, int column) {
    unsigned long long x=seed^(static_cast<unsigned long long>(column)*0x9e3779b97f4a7c15ULL);
    x^=x>>30; x*=0xbf58476d1ce4e5b9ULL;
    x^=x>>27; x*=0x94d049bb133111ebULL;
    return (x^(x>>31))&1;
}

// One CTA owns one transposed output row and 32 GEMM output rows. It
// dequantizes the saved FP4 operand, runs the eight-MMA H16/H8 transform,
// quantizes each transformed group, and immediately consumes those shared
// FP4 values in the dot product. The transformed operand is never written
// to global memory. A maximum prepass supplies output_global.
__global__ void fused_backward(const unsigned char* a, const unsigned char* sa,
                               const float* ga, const unsigned char* source,
                               const unsigned char* source_scales,
                               const float* source_global,
                               const float* output_global, float* output,
                               int m, int source_rows, int source_cols,
                               int reduction,
                               unsigned long long rotation_seed,
                               unsigned long long rounding_seed) {
    int col=blockIdx.x, row=blockIdx.y*32+threadIdx.x;
    int lane=threadIdx.x;
    __shared__ float input[128], transformed[128];
    __shared__ unsigned char codes[128], scales[8];
    float accum=0.f;
    for (int panel=0;panel<reduction/128;++panel) {
        #pragma unroll
        for (int t=0;t<4;++t) {
            int i=lane+t*32, original_row=panel*128+i;
            float value=0.f;
            if (original_row<source_rows) {
                unsigned char byte=source[original_row*(source_cols/2)+(col>>1)];
                unsigned code=(col&1) ? byte>>4 : byte&15;
                unsigned char scale=source_scales[
                    original_row*(source_cols/16)+(col>>4)];
                value=recipe::level(code)*recipe::fp8_value(scale)*(*source_global);
            }
            input[i]=value*(sign_bit(rotation_seed,original_row) ? -1.f : 1.f);
        }
        __syncwarp();
        nvfp4_rht::h8_h16_mma(input,transformed);
        if (lane<8) {
            unsigned char local[16], scale;
            int group=col*(reduction/16)+panel*8+lane;
            recipe::quantize_group_values(transformed+lane*16,*output_global,
                                          group,true,rounding_seed,local,&scale);
            scales[lane]=scale;
            #pragma unroll
            for (int i=0;i<16;++i) codes[lane*16+i]=local[i];
        }
        __syncwarp();
        if (row<m) {
            #pragma unroll
            for (int group=0;group<8;++group) {
                int a_group=row*(reduction/16)+panel*8+group;
                float dot=0.f;
                #pragma unroll
                for (int i=0;i<8;++i) {
                    unsigned char byte=a[a_group*8+i];
                    dot+=recipe::level(byte&15)*recipe::level(codes[group*16+2*i]);
                    dot+=recipe::level(byte>>4)*recipe::level(codes[group*16+2*i+1]);
                }
                accum+=dot*recipe::fp8_value(sa[a_group])
                          *recipe::fp8_value(scales[group]);
            }
        }
        __syncwarp();
    }
    if (row<m) output[row*source_cols+col]=accum*(*ga)*(*output_global);
}
}

torch::Tensor run(torch::Tensor a, torch::Tensor sa, torch::Tensor ga,
                  torch::Tensor source, torch::Tensor source_scales,
                  torch::Tensor source_global, torch::Tensor output_global,
                  int64_t rotation_seed, int64_t rounding_seed) {
    TORCH_CHECK(a.is_cuda() && sa.is_cuda() && ga.is_cuda() && source.is_cuda() &&
                source_scales.is_cuda() && source_global.is_cuda() && output_global.is_cuda(),
                "fused backward requires CUDA tensors");
    TORCH_CHECK(a.dim()==2 && sa.dim()==2 && source.dim()==2 &&
                source_scales.dim()==2 && a.scalar_type()==torch::kUInt8 &&
                sa.scalar_type()==torch::kUInt8 && source.scalar_type()==torch::kUInt8 &&
                source_scales.scalar_type()==torch::kUInt8 &&
                ga.scalar_type()==torch::kFloat32 && source_global.scalar_type()==torch::kFloat32 &&
                output_global.scalar_type()==torch::kFloat32 &&
                a.is_contiguous() && sa.is_contiguous() && source.is_contiguous() &&
                source_scales.is_contiguous(), "invalid fused backward storage");
    int m=a.size(0), reduction=a.size(1)*2;
    int source_rows=source.size(0), source_cols=source.size(1)*2;
    TORCH_CHECK(m>0 && source_rows>0 && source_cols>0 && source_cols%16==0 &&
                reduction==((source_rows+127)&~127) &&
                sa.size(0)==m && sa.size(1)==reduction/16 &&
                source_scales.size(0)==source_rows &&
                source_scales.size(1)==source_cols/16 &&
                ga.numel()==1 && source_global.numel()==1 && output_global.numel()==1,
                "fused backward shape mismatch");
    TORCH_CHECK(a.get_device()==source.get_device() && a.get_device()==sa.get_device() &&
                a.get_device()==ga.get_device() && a.get_device()==source_scales.get_device() &&
                a.get_device()==source_global.get_device() &&
                a.get_device()==output_global.get_device(), "fused backward device mismatch");
    auto out=torch::empty({m,source_cols},ga.options());
    auto stream=c10::cuda::getCurrentCUDAStream(a.get_device()).stream();
    fused_backward<<<dim3(source_cols,(m+31)/32),32,0,stream>>>(
        a.data_ptr<unsigned char>(),sa.data_ptr<unsigned char>(),ga.data_ptr<float>(),
        source.data_ptr<unsigned char>(),source_scales.data_ptr<unsigned char>(),
        source_global.data_ptr<float>(),output_global.data_ptr<float>(),
        out.data_ptr<float>(),m,source_rows,source_cols,reduction,
        rotation_seed,rounding_seed);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) { m.def("run",&run); }
