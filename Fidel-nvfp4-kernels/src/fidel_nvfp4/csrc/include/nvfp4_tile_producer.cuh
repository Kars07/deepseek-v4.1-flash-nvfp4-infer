#pragma once
#include "nvfp4_group_quant.cuh"

// Called once per logical row by a TileLang CTA producer. The helper keeps
// the recipe's exact group keys and Philox streams while the caller chooses
// the shared-memory layout used by tcgen05.mma.
extern "C" __device__ __forceinline__ void fidel_quantize_k64(
    const float* source, int rows, int width, int row, int k64,
    float global, unsigned long long seed,
    unsigned char* codes, unsigned int* scale_word,
    unsigned char* packed_stash, unsigned char* scale_stash,
    int write_stash) {
    unsigned int word = 0;
    #pragma unroll
    for (int group = 0; group < 4; ++group) {
        int k0 = k64 * 64 + group * 16;
        unsigned char scale = 0;
        if (row < rows && k0 < width) {
            int key = row * (width / 16) + k0 / 16;
            recipe::quantize_group_values(source + row * width + k0,
                                          global, key, true, seed,
                                          codes + group * 16, &scale);
            if (write_stash) {
                scale_stash[key] = scale;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    packed_stash[row * (width / 2) + k0 / 2 + i] =
                        codes[group * 16 + 2 * i] |
                        (codes[group * 16 + 2 * i + 1] << 4);
                }
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 16; ++i) codes[group * 16 + i] = 0;
        }
        word |= static_cast<unsigned int>(scale) << (8 * group);
    }
    *scale_word = word;
}
