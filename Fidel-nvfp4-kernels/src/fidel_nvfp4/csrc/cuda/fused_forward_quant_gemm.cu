#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include "nvfp4_group_quant.cuh"

namespace {
// One CTA owns a 16x16 output tile. Its first 32 lanes quantize the 16
// activation and 16 weight groups once per K group; all output lanes consume
// those FP4 values from shared memory. The first output column/row tile
// writes the packed autograd stash without cross-CTA races.
__global__ void fused_forward(const float* x, const float* w,
                              const float* gx, const float* gw,
                              unsigned char* qx, unsigned char* sx,
                              unsigned char* qw, unsigned char* sw,
                              float* y, int m, int n, int k,
                              unsigned long long seed_x,
                              unsigned long long seed_w) {
    int lane=threadIdx.x;
    int local_row=lane/16, local_col=lane%16;
    int row=blockIdx.y*16+local_row, col=blockIdx.x*16+local_col;
    int groups = k / 16;
    float ax = *gx, aw = *gw, accum = 0.f;
    __shared__ unsigned char xcodes[16][16], wcodes[16][16];
    __shared__ unsigned char xscale[16], wscale[16];
    for (int group = 0; group < groups; ++group) {
        if (lane<16) {
            int source_row=blockIdx.y*16+lane;
            unsigned char codes[16], scale=0;
            if (source_row<m) {
                int logical_group=source_row*groups+group;
                recipe::quantize_group(x,ax,logical_group,true,seed_x,codes,&scale);
                if (blockIdx.x==0) {
                    sx[logical_group]=scale;
                    #pragma unroll
                    for (int i=0;i<8;++i)
                        qx[logical_group*8+i]=codes[2*i]|(codes[2*i+1]<<4);
                }
            } else {
                #pragma unroll
                for (int i=0;i<16;++i) codes[i]=0;
            }
            xscale[lane]=scale;
            #pragma unroll
            for (int i=0;i<16;++i) xcodes[lane][i]=codes[i];
        }
        if (lane>=16 && lane<32) {
            int local=lane-16, source_col=blockIdx.x*16+local;
            unsigned char codes[16], scale=0;
            if (source_col<n) {
                int logical_group=source_col*groups+group;
                recipe::quantize_group(w,aw,logical_group,true,seed_w,codes,&scale);
                if (blockIdx.y==0) {
                    sw[logical_group]=scale;
                    #pragma unroll
                    for (int i=0;i<8;++i)
                        qw[logical_group*8+i]=codes[2*i]|(codes[2*i+1]<<4);
                }
            } else {
                #pragma unroll
                for (int i=0;i<16;++i) codes[i]=0;
            }
            wscale[local]=scale;
            #pragma unroll
            for (int i=0;i<16;++i) wcodes[local][i]=codes[i];
        }
        __syncthreads();
        if (row<m && col<n) {
            float dot=0.f;
            #pragma unroll
            for (int i=0;i<16;++i)
                dot+=recipe::level(xcodes[local_row][i])*recipe::level(wcodes[local_col][i]);
            accum+=dot*recipe::fp8_value(xscale[local_row])
                      *recipe::fp8_value(wscale[local_col]);
        }
        __syncthreads();
    }
    if (row<m && col<n) y[row*n+col]=accum*ax*aw;
}
}

std::vector<torch::Tensor> run(torch::Tensor x, torch::Tensor w,
                               torch::Tensor gx, torch::Tensor gw,
                               int64_t seed_x, int64_t seed_w) {
    TORCH_CHECK(x.is_cuda() && w.is_cuda() && gx.is_cuda() && gw.is_cuda(),
                "fused forward requires CUDA tensors");
    TORCH_CHECK(x.dim()==2 && w.dim()==2 && x.size(1)==w.size(1) &&
                x.size(0)>0 && w.size(0)>0 && x.size(1)%16==0,
                "fused forward shape mismatch");
    TORCH_CHECK(x.scalar_type()==torch::kFloat32 && w.scalar_type()==torch::kFloat32 &&
                gx.scalar_type()==torch::kFloat32 && gw.scalar_type()==torch::kFloat32 &&
                gx.numel()==1 && gw.numel()==1 && x.is_contiguous() && w.is_contiguous(),
                "fused forward requires contiguous FP32 matrices and scalar scales");
    TORCH_CHECK(x.get_device()==w.get_device() && x.get_device()==gx.get_device() &&
                x.get_device()==gw.get_device(), "fused forward device mismatch");
    int m=x.size(0), n=w.size(0), k=x.size(1);
    auto opts=x.options();
    auto y=torch::empty({m,n},opts);
    auto qx=torch::empty({m,k/2},opts.dtype(torch::kUInt8));
    auto sx=torch::empty({m,k/16},opts.dtype(torch::kUInt8));
    auto qw=torch::empty({n,k/2},opts.dtype(torch::kUInt8));
    auto sw=torch::empty({n,k/16},opts.dtype(torch::kUInt8));
    auto stream=c10::cuda::getCurrentCUDAStream(x.get_device()).stream();
    fused_forward<<<dim3((n+15)/16,(m+15)/16),256,0,stream>>>(
        x.data_ptr<float>(),w.data_ptr<float>(),gx.data_ptr<float>(),gw.data_ptr<float>(),
        qx.data_ptr<unsigned char>(),sx.data_ptr<unsigned char>(),
        qw.data_ptr<unsigned char>(),sw.data_ptr<unsigned char>(),y.data_ptr<float>(),
        m,n,k,seed_x,seed_w);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {y,qx,sx,qw,sw};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) { m.def("run",&run); }
