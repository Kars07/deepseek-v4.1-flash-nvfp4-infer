#pragma once
#include "nvfp4_group_quant.cuh"
#include "h8_h16_mma.cuh"

// A warp owns one transposed logical row. Each K64 call computes the
// corresponding 128-value RHT panel, quantizes four microscale groups, and
// leaves unpacked FP4 codes plus one packed E4M3 scale word in shared memory.
// The entire warp must call this function, including lanes without stores.
extern "C" __device__ __forceinline__ void fidel_requant_transpose_k64(
    const unsigned char* source, const unsigned char* source_scales,
    const float* source_global, const float* output_global,
    int source_rows, int source_cols, int reduction, int row, int k64,
    unsigned long long rotation_seed, unsigned long long rounding_seed,
    float* warp_input, float* warp_transformed,
    unsigned char* unpacked_codes, unsigned char* scale_bytes,
    unsigned int* scale_words) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int panel = k64 >> 1;
    const int half = k64 & 1;
    float* input = warp_input + warp * 128;
    float* transformed = warp_transformed + warp * 128;
    const int local_row = row & 127;
    unsigned char* row_codes = unpacked_codes + local_row * 64;
    unsigned char* row_scales = scale_bytes + local_row * 4;

    if (row >= source_cols) {
        for (int j = lane; j < 64; j += 32) row_codes[j] = 0;
        if (lane == 0) scale_words[local_row] = 0;
        return;
    }
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        const int original_row = panel * 128 + lane + 32 * t;
        float value = 0.f;
        if (original_row < source_rows) {
            const unsigned char byte = source[
                original_row * (source_cols / 2) + (row >> 1)];
            const unsigned code = (row & 1) ? byte >> 4 : byte & 15;
            const unsigned char scale = source_scales[
                original_row * (source_cols / 16) + (row >> 4)];
            value = recipe::level(code) * recipe::fp8_value(scale) *
                    source_global[0];
        }
        unsigned long long x = rotation_seed ^
            (static_cast<unsigned long long>(original_row) *
             0x9e3779b97f4a7c15ULL);
        x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
        x ^= x >> 27; x *= 0x94d049bb133111ebULL;
        input[lane + 32 * t] = ((x ^ (x >> 31)) & 1) ? -value : value;
    }
    __syncwarp();
    nvfp4_rht::h8_h16_mma(input, transformed);
    if (lane < 4) {
        const int group = row * (reduction / 16) + panel * 8 + half * 4 + lane;
        recipe::quantize_group_values(
            transformed + half * 64 + lane * 16,
            output_global[0], group, true, rounding_seed,
            row_codes + lane * 16, row_scales + lane);
    }
    __syncwarp();
    if (lane == 0) {
        scale_words[local_row] = static_cast<unsigned>(row_scales[0]) |
            (static_cast<unsigned>(row_scales[1]) << 8) |
            (static_cast<unsigned>(row_scales[2]) << 16) |
            (static_cast<unsigned>(row_scales[3]) << 24);
    }
}

// Optimized producer: compute each H8xH16 panel once and emit both K64
// halves. The consumer can issue two K64 tensor-core steps without another
// packed decode or RHT. This retains the exact logical group/Philox keys.
extern "C" __device__ __forceinline__ void fidel_requant_transpose_k128(
    const unsigned char* source, const unsigned char* source_scales,
    const float* source_global, const float* output_global,
    int source_rows, int source_cols, int reduction, int row, int panel,
    unsigned long long rotation_seed, unsigned long long rounding_seed,
    float* warp_input, float* warp_transformed,
    unsigned char* unpacked_codes, unsigned char* scale_bytes,
    unsigned int* scale_words) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int local_row = row & 127;
    float* input = warp_input + warp * 128;
    float* transformed = warp_transformed + warp * 128;
    unsigned char* row_codes = unpacked_codes + local_row * 128;
    unsigned char* row_scales = scale_bytes + local_row * 8;
    unsigned int* row_words = scale_words + local_row * 2;

    if (row >= source_cols) {
        for (int j = lane; j < 128; j += 32) row_codes[j] = 0;
        if (lane == 0) row_words[0] = row_words[1] = 0;
        return;
    }
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        const int original_row = panel * 128 + lane + 32 * t;
        float value = 0.f;
        if (original_row < source_rows) {
            const unsigned char byte = source[
                original_row * (source_cols / 2) + (row >> 1)];
            const unsigned code = (row & 1) ? byte >> 4 : byte & 15;
            const unsigned char scale = source_scales[
                original_row * (source_cols / 16) + (row >> 4)];
            value = recipe::level(code) * recipe::fp8_value(scale) *
                    source_global[0];
        }
        unsigned long long x = rotation_seed ^
            (static_cast<unsigned long long>(original_row) *
             0x9e3779b97f4a7c15ULL);
        x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
        x ^= x >> 27; x *= 0x94d049bb133111ebULL;
        input[lane + 32 * t] = ((x ^ (x >> 31)) & 1) ? -value : value;
    }
    __syncwarp();
    nvfp4_rht::h8_h16_mma(input, transformed);
    if (lane < 8) {
        const int group = row * (reduction / 16) + panel * 8 + lane;
        recipe::quantize_group_values(
            transformed + lane * 16, output_global[0], group, true,
            rounding_seed, row_codes + lane * 16, row_scales + lane);
    }
    __syncwarp();
    if (lane == 0) {
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int g = half * 4;
            row_words[half] = static_cast<unsigned>(row_scales[g]) |
                (static_cast<unsigned>(row_scales[g + 1]) << 8) |
                (static_cast<unsigned>(row_scales[g + 2]) << 16) |
                (static_cast<unsigned>(row_scales[g + 3]) << 24);
        }
    }
}
