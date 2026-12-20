#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace nvfp4_rht {
__device__ __forceinline__ unsigned pack_bf16(float lo, float hi) {
    unsigned l = __bfloat16_as_ushort(__float2bfloat16_rn(lo));
    unsigned h = __bfloat16_as_ushort(__float2bfloat16_rn(hi));
    return l | (h << 16);
}

// One warp computes H16 for each of the eight strips with eight executions
// of mma.sync.m16n8k16 per panel. The three H8 stages stay in registers.
// The scalar low-part correction restores the FP32 input discarded by BF16.
__device__ __forceinline__ void h8_h16_mma(const float* input, float* output) {
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const float a00 = (__popc(g & (2*t)) & 1) ? -1.f : 1.f;
    const float a01 = (__popc(g & (2*t+1)) & 1) ? -1.f : 1.f;
    const float a10 = (__popc((g+8) & (2*t)) & 1) ? -1.f : 1.f;
    const float a11 = (__popc((g+8) & (2*t+1)) & 1) ? -1.f : 1.f;
    const float a20 = (__popc(g & (2*t+8)) & 1) ? -1.f : 1.f;
    const float a21 = (__popc(g & (2*t+9)) & 1) ? -1.f : 1.f;
    const float a30 = (__popc((g+8) & (2*t+8)) & 1) ? -1.f : 1.f;
    const float a31 = (__popc((g+8) & (2*t+9)) & 1) ? -1.f : 1.f;
    unsigned a0 = pack_bf16(a00,a01), a1 = pack_bf16(a10,a11);
    unsigned a2 = pack_bf16(a20,a21), a3 = pack_bf16(a30,a31);
    float r0[8], r1[8];
    #pragma unroll
    for (int strip=0; strip<8; ++strip) {
        const int k = strip*16 + 2*t;
        unsigned b0 = pack_bf16(input[k], input[k+1]);
        unsigned b1 = pack_bf16(input[k+8], input[k+9]);
        float d0=0.f,d1=0.f,d2=0.f,d3=0.f;
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
            : "=f"(d0),"=f"(d1),"=f"(d2),"=f"(d3)
            : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1),
              "f"(d0),"f"(d1),"f"(d2),"f"(d3));
        if (t == 0) {
            float e0=0.f,e1=0.f;
            #pragma unroll
            for (int j=0;j<16;++j) {
                float high = __bfloat162float(__float2bfloat16_rn(input[strip*16+j]));
                float low = input[strip*16+j]-high;
                e0 += (__popc(g & j)&1) ? -low : low;
                e1 += (__popc((g+8)&j)&1) ? -low : low;
            }
            r0[strip]=d0+e0;
            r1[strip]=d2+e1;
        }
    }
    if (t == 0) {
        #pragma unroll
        for (int stage=0;stage<3;++stage) {
            const int stride=1<<stage;
            #pragma unroll
            for (int base=0;base<8;base+=2*stride) {
                #pragma unroll
                for (int j=0;j<stride;++j) {
                    float x0=r0[base+j], y0=r0[base+j+stride];
                    float x1=r1[base+j], y1=r1[base+j+stride];
                    r0[base+j]=x0+y0; r0[base+j+stride]=x0-y0;
                    r1[base+j]=x1+y1; r1[base+j+stride]=x1-y1;
                }
            }
        }
        #pragma unroll
        for (int s=0;s<8;++s) {
            output[s*16+g] = r0[s] * 0.08838834764831845f;
            output[s*16+g+8] = r1[s] * 0.08838834764831845f;
        }
    }
    __syncwarp();
}
}
