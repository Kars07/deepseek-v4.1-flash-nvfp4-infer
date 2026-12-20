#pragma once

// The SM100 tcgen05 NVFP4 K64 atom consumes 32 packed bytes per row from the
// 64-byte XOR-swizzled shared tile. TileLang's unpacked FP4 tag allocates the
// descriptor-compatible shared shape, but does not make the atom accept one
// nibble per byte. Keep the two FP4 values packed in each byte.
__device__ __forceinline__ int fidel_fp4_smem_index(int row, int column) {
    const int s = row & 7;
    const int phase = s >> 1;
    const int c = column >> 4;
    return (row >> 3) * 512 + (s * 4 + (c ^ phase)) * 16 + (column & 15);
}

extern "C" __device__ __forceinline__ void fidel_stage_unpacked_k64(
    const unsigned char* codes, int source_row_stride, int source_offset,
    unsigned char* shared, int local_row) {
    const unsigned char* source = codes + local_row * source_row_stride +
                                  source_offset;
    #pragma unroll
    for (int j = 0; j < 32; ++j)
        shared[fidel_fp4_smem_index(local_row, j)] =
            (source[2 * j] & 15) | ((source[2 * j + 1] & 15) << 4);
}

extern "C" __device__ __forceinline__ void fidel_load_packed_k64(
    const unsigned char* packed, int width, int global_row, int k64,
    unsigned char* shared, int local_row) {
    const unsigned char* source = packed + global_row * (width / 2) + k64 * 32;
    #pragma unroll
    for (int j = 0; j < 32; ++j) {
        shared[fidel_fp4_smem_index(local_row, j)] = source[j];
    }
}
