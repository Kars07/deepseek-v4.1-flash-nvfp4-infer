#pragma once
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda/ptx>
#include "h8_h16_mma.cuh"

// Included inside fused_rht_eden.cu's anonymous namespace.
__device__ __forceinline__ void invalidate_mbarrier(cuda::std::uint64_t* b) {
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ < 13)
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(b));
    asm volatile("mbarrier.inval.shared::cta.b64 [%0];\n" :: "r"(addr) : "memory");
#else
    cuda::ptx::mbarrier_inval(b);
#endif
}

__device__ __forceinline__ void prefetch_fp4_tile(
    const CUtensorMap* map, unsigned char* destination, cuda::std::uint64_t* barrier,
    int byte_column, int source_row) {
    int32_t coordinate[2] = {byte_column, source_row};
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ < 13)
    cuda::ptx::cp_async_bulk_tensor(cuda::ptx::space_cluster, cuda::ptx::space_global,
        destination, map, coordinate, barrier);
#else
    cuda::ptx::cp_async_bulk_tensor(cuda::ptx::space_shared, cuda::ptx::space_global,
        destination, map, coordinate, barrier);
#endif
    cuda::ptx::mbarrier_arrive_expect_tx(cuda::ptx::sem_release,
        cuda::ptx::scope_cta, cuda::ptx::space_shared, barrier, 128*32);
}

template<bool Prepass>
__global__ void tma_requantize_transpose(
    const __grid_constant__ CUtensorMap map, const unsigned char* scales,
    const float* input_global, float* maximum, const float* output_global,
    unsigned char* output_data, unsigned char* output_scales, float* debug_transform,
    int source_rows, int source_cols, int output_rows, int output_cols,
    unsigned long long rotation_seed, unsigned long long rounding_seed,
    bool row_global=false) {
    const int lane=threadIdx.x;
    nvfp4_tiles::StridedIterator raster(output_cols/128, output_rows);
    const int row=raster.row;
    if (!raster.valid()) return;
    const int byte_column=row>>1;
    const int tile_x=byte_column & ~31;
    const int local_byte=byte_column & 31;
    __shared__ alignas(256) unsigned char tile[2][128][32];
    __shared__ alignas(8) cuda::std::uint64_t barrier[2];
    __shared__ float input[128], transformed[128];
    if (lane==0) {
        cuda::ptx::mbarrier_init(&barrier[0],1);
        cuda::ptx::mbarrier_init(&barrier[1],1);
    }
    __syncthreads();
    if (lane==0) prefetch_fp4_tile(&map,&tile[0][0][0],&barrier[0],tile_x,0);
    while (raster.valid()) {
        const int p=raster.panel;
        const int slot=p&1;
        if (lane==0 && raster.next_in_row())
            prefetch_fp4_tile(&map,&tile[slot^1][0][0],&barrier[slot^1],tile_x,
                               raster.next_panel*128);
        while (!cuda::ptx::mbarrier_try_wait_parity(&barrier[slot],(p>>1)&1)) {}
        // TMA applies the 32-byte XOR swizzle at 16-byte sector granularity.
        #pragma unroll 4
        for (int i=lane;i<128;i+=32) {
            float value=0.f;
            int original_row=p*128+i;
            if (original_row<source_rows) {
                unsigned char byte=tile[slot][i][nvfp4_tiles::xor_swizzle_32(i,local_byte)];
                unsigned code=(row&1) ? byte>>4 : byte&15;
                unsigned char scale=scales[original_row*(source_cols/16)+(row>>4)];
                value=recipe::level(code)*recipe::fp8_value(scale)*input_global[row_global?original_row:0];
            }
            input[i]=value*(rht_sign(rotation_seed,original_row)?-1.f:1.f);
        }
        __syncwarp();
        nvfp4_rht::h8_h16_mma(input,transformed);
        if (debug_transform) {
            #pragma unroll 4
            for (int i=lane;i<128;i+=32) {
                debug_transform[row*(2*output_cols)+p*128+i]=transformed[i];
                debug_transform[row*(2*output_cols)+output_cols+p*128+i]=input[i];
            }
        }
        if constexpr (Prepass) {
            if (lane==0) {
                float max_value=0.f;
                #pragma unroll
                for (int i=0;i<128;++i) max_value=fmaxf(max_value,fabsf(transformed[i]));
                atomicMax(reinterpret_cast<unsigned*>(maximum),__float_as_uint(max_value));
            }
        } else if (lane<8) {
            float values[16], amax=0.f;
            #pragma unroll
            for (int i=0;i<16;++i) {
                values[i]=transformed[lane*16+i];
                amax=fmaxf(amax,fabsf(values[i]));
            }
            float global=*output_global;
            float best_error=INFINITY,corrected=0.f;
            unsigned char code[16];
            #pragma unroll
            for (int trial=0;trial<2;++trial) {
                float divisor=trial==0 ? 6.f : 4.f;
                float scale=recipe::m3_floor(amax/(divisor*global));
                scale=fmaxf(scale,amax>0.f ? 0.001953125f : 0.f);
                scale=recipe::fp8_value(recipe::fp8_nearest(scale));
                float xx=0.f,xy=0.f,error=0.f;
                unsigned char candidate[16];
                #pragma unroll
                for (int i=0;i<16;++i) {
                    candidate[i]=recipe::encode(scale>0.f ? values[i]/(scale*global) : 0.f);
                    float back=recipe::level(candidate[i])*scale*global;
                    float delta=values[i]-back;
                    error+=delta*delta; xx+=values[i]*values[i]; xy+=values[i]*back;
                }
                if (error<best_error) {
                    best_error=error;
                    corrected=xy>0.f ? scale*(xx/xy) : scale;
                    #pragma unroll
                    for (int i=0;i<16;++i) code[i]=candidate[i];
                }
            }
            int group=row*(output_cols/16)+p*8+lane;
            if (amax>0.f)
                corrected=fmaxf(corrected,recipe::fp8_ceil_value(amax/(6.f*global)));
            output_scales[group]=recipe::fp8_stochastic(corrected,rounding_seed,group);
            float output_scale=recipe::fp8_value(output_scales[group])*global;
            curandStatePhilox4_32_10_t value_rng;
            recipe::init_value_rounding(&value_rng,rounding_seed,group);
            int byte_base=row*(output_cols/2)+p*64+lane*8;
            #pragma unroll
            for (int i=0;i<8;++i) {
                unsigned low=output_scale>0.f
                    ? recipe::encode_stochastic(values[2*i]/output_scale,&value_rng) : code[2*i];
                unsigned high=output_scale>0.f
                    ? recipe::encode_stochastic(values[2*i+1]/output_scale,&value_rng) : code[2*i+1];
                output_data[byte_base+i]=low|(high<<4);
            }
        }
        __syncthreads(); // All consumers release the stage before reuse.
        raster.advance();
    }
    if (lane==0) {
        invalidate_mbarrier(&barrier[0]);
        invalidate_mbarrier(&barrier[1]);
    }
}

inline CUtensorMap make_fp4_tensor_map(const unsigned char* data, int rows, int cols) {
    CUtensorMap map{};
    void* entry=nullptr;
    cudaDriverEntryPointQueryResult status;
    cudaError_t query=cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",&entry,
        12000,cudaEnableDefault,&status);
    TORCH_CHECK(query==cudaSuccess && status==cudaDriverEntryPointSuccess && entry,
        "cuTensorMapEncodeTiled unavailable: ",cudaGetErrorString(query));
    auto encode=reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(entry);
    uint64_t dims[2]={static_cast<uint64_t>(cols/2),static_cast<uint64_t>(rows)};
    uint64_t stride[1]={static_cast<uint64_t>(cols/2)};
    uint32_t box[2]={32,128}, element_stride[2]={1,1};
    CUresult result=encode(&map,CU_TENSOR_MAP_DATA_TYPE_UINT8,2,
        const_cast<unsigned char*>(data),dims,stride,box,element_stride,
        CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_32B,
        CU_TENSOR_MAP_L2_PROMOTION_NONE,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(result==CUDA_SUCCESS,"cuTensorMapEncodeTiled failed: ",int(result));
    return map;
}
