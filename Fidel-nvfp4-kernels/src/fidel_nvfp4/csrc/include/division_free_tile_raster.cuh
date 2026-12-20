#pragma once
#include <cuda_runtime.h>

namespace nvfp4_tiles {
// A 3-D launch encodes row and panel directly, avoiding div/mod in the
// per-tile path. Z carries into Y after 1024 rows.
struct Tile {
    int panel;
    int row;
    __device__ explicit Tile() : panel(blockIdx.x), row(blockIdx.y + 1024 * blockIdx.z) {}
};
// The physical raster advances through panels and carries to the next row.
// Neither the initial address nor advance performs integer division/modulo.
struct StridedIterator {
    int row, panel, next_row, next_panel, panels, rows, row_stride;
    __device__ StridedIterator(int panels_, int rows_)
        : row(blockIdx.x + 1024 * blockIdx.y), panel(0),
          panels(panels_), rows(rows_), row_stride(gridDim.x * gridDim.y) {
        lookahead();
    }
    __device__ __forceinline__ bool valid() const { return row < rows; }
    __device__ __forceinline__ bool next_in_row() const {
        return next_row == row && next_row < rows;
    }
    __device__ __forceinline__ void lookahead() {
        const int candidate = panel + 1;
        const int carry = candidate == panels;
        next_panel = candidate - carry * panels;
        next_row = row + carry * row_stride;
    }
    __device__ __forceinline__ void advance() {
        panel = next_panel;
        row = next_row;
        lookahead();
    }
};
__host__ inline dim3 row_grid(int rows) {
    return dim3(rows < 1024 ? rows : 1024, (rows + 1023) / 1024);
}
__host__ inline dim3 grid(int panels, int rows) {
    return dim3(panels, rows < 1024 ? rows : 1024, (rows + 1023) / 1024);
}
// TMA's 32-byte shared-memory swizzle: two 16-byte sectors per row.
__device__ __forceinline__ int xor_swizzle_32(int row, int byte) {
    // A 32-byte line advances the TMA 256-byte swizzle cycle by one
    // 16-byte sector after four rows, then repeats after eight rows.
    return (byte & 15) | ((byte & 16) ^ (((row >> 2) & 1) << 4));
}
}
