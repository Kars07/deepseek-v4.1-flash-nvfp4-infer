#pragma once
#include <cuda_fp8.h>
#include <curand_kernel.h>
#include <stdint.h>
#include <math.h>

namespace recipe {
__device__ __forceinline__ float level(unsigned c) {
    const float v[8] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    return (c & 8) ? -v[c & 7] : v[c & 7];
}
__device__ __forceinline__ unsigned encode(float x) {
    float a = fabsf(x);
    // Ties go to the even E2M1 code.
    unsigned c = a <= .25f ? 0 : a < .75f ? 1 : a <= 1.25f ? 2 :
                 a < 1.75f ? 3 : a <= 2.5f ? 4 : a < 3.5f ? 5 :
                 a <= 5.f ? 6 : 7;
    return c | ((x < 0.f && c) ? 8 : 0);
}
__device__ __forceinline__ float fp8_value(unsigned char bits) {
    __nv_fp8_e4m3 v;
    v.__x = bits;
    return float(v);
}
__device__ __forceinline__ unsigned char fp8_nearest(float v) {
    __nv_fp8_e4m3 q(fminf(fmaxf(v, 0.f), 448.f));
    return q.__x;
}
__device__ __forceinline__ float fp8_ceil_value(float v) {
    unsigned char bits = fp8_nearest(v);
    float rounded = fp8_value(bits);
    if (rounded < v && bits < 0x7e) rounded = fp8_value(bits + 1);
    return rounded;
}
__device__ __forceinline__ unsigned char fp8_stochastic(float v, unsigned long long seed, int index) {
    v = fminf(fmaxf(v, 0.f), 448.f);
    unsigned char near = fp8_nearest(v);
    float n = fp8_value(near);
    if (n == v) return near;
    unsigned char lo = n < v ? near : near - 1;
    unsigned char hi = n < v ? near + 1 : near;
    float a = fp8_value(lo), b = fp8_value(hi);
    if (b <= a) return near;
    curandStatePhilox4_32_10_t state;
    curand_init(seed, static_cast<unsigned long long>(index), 0, &state);
    return curand_uniform(&state) < (v - a) / (b - a) ? hi : lo;
}
__device__ __forceinline__ float m3_floor(float x) {
    // Sign + exponent + the top three FP32 mantissa bits.
    return __uint_as_float(__float_as_uint(x) & 0xfff00000u);
}
// For normalized x in [-6,6], neighboring E2M1 levels give
// E[level(code)] == x. The caller divides by the selected positive scale.
__device__ __forceinline__ unsigned encode_stochastic(float x,
                                                       curandStatePhilox4_32_10_t* state) {
    float a = fabsf(x);
    if (a == 0.f) return 0;
    if (a >= 6.f) return 7 | (x < 0.f ? 8 : 0);
    const float levels[8] = {0.f,.5f,1.f,1.5f,2.f,3.f,4.f,6.f};
    unsigned lo = 0;
    #pragma unroll
    for (unsigned i = 1; i < 8; ++i) lo += a >= levels[i];
    if (lo == 7 || a == levels[lo]) return lo | (x < 0.f ? 8 : 0);
    float probability = (a - levels[lo]) / (levels[lo+1] - levels[lo]);
    unsigned code = lo + (curand_uniform(state) < probability);
    return code | (x < 0.f ? 8 : 0);
}
__device__ __forceinline__ void init_value_rounding(
    curandStatePhilox4_32_10_t* state, unsigned long long seed, int group) {
    curand_init(seed ^ 0xd1b54a32d192ed03ULL,
                static_cast<unsigned long long>(group), 0, state);
}
}
