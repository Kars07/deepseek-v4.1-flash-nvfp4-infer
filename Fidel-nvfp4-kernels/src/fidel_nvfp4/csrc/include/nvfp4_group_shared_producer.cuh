#pragma once

// One thread owns one K16 group. Four adjacent threads cooperate on one
// logical K64 row, lowering per-thread register pressure compared with the
// row-serial producer. The exact recipe helper retains the logical group key,
// Philox streams, EDEN selection, and E4M3 stochastic scale rounding.
extern "C" __device__ __forceinline__ void fidel_quantize_group_shared(
    const float* source, int rows, int width, int row, int local_row,
    int k64, int group,
    float global, unsigned long long seed, unsigned char* shared_codes,
    unsigned char* shared_scales, unsigned char* packed_stash,
    unsigned char* scale_stash, int write_stash) {
    unsigned char codes[16];
    unsigned char scale = 0;
    const int k0 = k64 * 64 + group * 16;
    if (row < rows && k0 < width) {
        const int key = row * (width / 16) + k0 / 16;
        recipe::quantize_group_values(source + row * width + k0,
                                      global, key, true, seed, codes, &scale);
        if (write_stash) scale_stash[key] = scale;
    } else {
        #pragma unroll
        for (int i = 0; i < 16; ++i) codes[i] = 0;
    }
    shared_scales[local_row * 4 + group] = scale;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const unsigned char byte = codes[2 * i] | (codes[2 * i + 1] << 4);
        shared_codes[fidel_fp4_smem_index(local_row, group * 8 + i)] = byte;
        if (write_stash && row < rows && k0 < width)
            packed_stash[row * (width / 2) + k0 / 2 + i] = byte;
    }
}
