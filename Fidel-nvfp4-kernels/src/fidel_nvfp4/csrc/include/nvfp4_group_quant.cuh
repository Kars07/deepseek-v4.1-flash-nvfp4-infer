#pragma once
#include <cuda_bf16.h>
#include "nvfp4_math.cuh"

namespace recipe {
// One logical 16-value group. The same helper is used by the materialized
// quantizer and by the fused forward GEMM, so Philox keys and 4/6 selection
// cannot diverge between the two paths.
__device__ __forceinline__ void quantize_group_values(const float* input,
                                                       float global,
                                                       int group,
                                                       bool eden,
                                                       unsigned long long seed,
                                                       unsigned char* codes,
                                                       unsigned char* scale_bits) {
    float values[16], maximum = 0.f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        values[i] = input[i];
        maximum = fmaxf(maximum, fabsf(values[i]));
    }
    float candidates[2] = {maximum / (6.f * global), maximum / (4.f * global)};
    float best_error = INFINITY, best_scale = 0.f;
    unsigned char best_codes[16];
    #pragma unroll
    for (int trial = 0; trial < 2; ++trial) {
        float local = m3_floor(candidates[trial]);
        local = fmaxf(local, maximum > 0.f ? 0.001953125f : 0.f);
        float scale = fp8_value(fp8_nearest(local));
        float error = 0.f, xx = 0.f, xy = 0.f;
        unsigned char trial_codes[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            trial_codes[i] = encode(scale > 0.f ? values[i] / (scale * global) : 0.f);
            float back = level(trial_codes[i]) * scale * global;
            float delta = values[i] - back;
            error += delta * delta;
            xx += values[i] * values[i];
            xy += values[i] * back;
        }
        if (error < best_error) {
            best_error = error;
            best_scale = eden && xy > 0.f ? scale * (xx / xy) : scale;
            #pragma unroll
            for (int i = 0; i < 16; ++i) best_codes[i] = trial_codes[i];
        }
    }
    if (eden && maximum > 0.f)
        best_scale = fmaxf(best_scale, fp8_ceil_value(maximum / (6.f * global)));
    *scale_bits = eden ? fp8_stochastic(best_scale, seed, group)
                       : fp8_nearest(best_scale);
    float output_scale = fp8_value(*scale_bits) * global;
    curandStatePhilox4_32_10_t rng;
    if (eden) init_value_rounding(&rng, seed, group);
    #pragma unroll
    for (int i = 0; i < 16; ++i)
        codes[i] = eden && output_scale > 0.f
            ? encode_stochastic(values[i] / output_scale, &rng)
            : best_codes[i];
}
__device__ __forceinline__ void quantize_group(const float* input,
                                                float global,
                                                int group,
                                                bool eden,
                                                unsigned long long seed,
                                                unsigned char* codes,
                                                unsigned char* scale_bits) {
    quantize_group_values(input + group*16, global, group, eden, seed,
                          codes, scale_bits);
}
__device__ __forceinline__ void quantize_group_bf16(const __nv_bfloat16* input,
                                                    float global,
                                                    int group,
                                                    bool eden,
                                                    unsigned long long seed,
                                                    unsigned char* codes,
                                                    unsigned char* scale_bits) {
    // 16 BF16 values = 32 bytes (32B-aligned per group): two 128-bit coalesced loads.
    const uint4* vec = reinterpret_cast<const uint4*>(input + static_cast<int64_t>(group) * 16);
    uint4 lo = vec[0];
    uint4 hi = vec[1];
    float values[16];
    const uint32_t words[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        __nv_bfloat162 pair;
        memcpy(&pair, &words[i], sizeof(uint32_t));
        float2 f = __bfloat1622float2(pair);
        values[2 * i] = f.x;
        values[2 * i + 1] = f.y;
    }
    quantize_group_values(values, global, group, eden, seed, codes, scale_bits);
}
}
