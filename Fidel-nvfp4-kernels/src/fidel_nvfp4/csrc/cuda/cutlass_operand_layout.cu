// Pad packed FP4 bytes and write the CUTLASS scale interleave in one launch.
// No floating-point arithmetic or rounding is performed here.
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

namespace {
__global__ void prepare_operand(const uint8_t* data, const uint8_t* scales,
                                uint8_t* padded, uint8_t* blocked,
                                int64_t rows, int64_t k, int64_t rowpad,
                                int64_t kpad) {
    int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t packed_count = rowpad * (kpad / 2);
    int64_t scale_count = rowpad * (kpad / 16);
    if (i < packed_count) {
        int64_t row = i / (kpad / 2), column = i % (kpad / 2);
        padded[i] = row < rows && column < k / 2 ? data[row * (k / 2) + column] : 0;
    }
    if (i < scale_count) {
        // Inverse of [row_tiles,col_tiles,128,4] -> [tiles,32,4,4].
        int64_t tile = i / 512, inner = i % 512;
        int64_t col_tiles = kpad / 64;
        int64_t row = (tile / col_tiles) * 128 + (inner % 16) / 4 * 32 + inner / 16;
        int64_t column = (tile % col_tiles) * 4 + inner % 4;
        blocked[i] = row < rows && column < k / 16 ? scales[row * (k / 16) + column] : 0;
    }
}
__global__ void prepare_scales_only(const uint8_t* scales, uint8_t* blocked,
                                    int64_t rows, int64_t k, int64_t rowpad,
                                    int64_t kpad) {
    int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t scale_count = rowpad * (kpad / 16);
    if (i < scale_count) {
        int64_t tile = i / 512, inner = i % 512;
        int64_t col_tiles = kpad / 64;
        int64_t row = (tile / col_tiles) * 128 + (inner % 16) / 4 * 32 + inner / 16;
        int64_t column = (tile % col_tiles) * 4 + inner % 4;
        blocked[i] = row < rows && column < k / 16 ? scales[row * (k / 16) + column] : 0;
    }
}
}

std::vector<torch::Tensor> prepare(torch::Tensor data, torch::Tensor scales) {
    TORCH_CHECK(data.is_cuda() && scales.is_cuda() && data.get_device()==scales.get_device(),
                "Operand data/scales must be on the same CUDA device");
    TORCH_CHECK(data.scalar_type()==torch::kUInt8 && scales.scalar_type()==torch::kUInt8 &&
                data.dim()==2 && scales.dim()==2 && data.is_contiguous() && scales.is_contiguous(),
                "Operand layout requires contiguous uint8 matrices");
    int64_t rows=data.size(0), k=data.size(1)*2;
    TORCH_CHECK(rows>0 && k>0 && k%16==0 && scales.size(0)==rows && scales.size(1)==k/16,
                "Invalid FP4/scale shapes");
    c10::cuda::CUDAGuard guard(data.device());
    int64_t rowpad=(rows+127)/128*128, kpad=(k+255)/256*256;
    auto blocked=torch::empty({rowpad*kpad/16},scales.options());
    auto stream=c10::cuda::getCurrentCUDAStream(data.get_device()).stream();
    if (rowpad == rows && kpad == k) {
        // Zero-copy fast path for tile-aligned shapes (e.g., 2048, 2304, 5120, 8192).
        int64_t scount = rowpad * (kpad / 16);
        prepare_scales_only<<<(scount+255)/256,256,0,stream>>>(
            scales.data_ptr<uint8_t>(), blocked.data_ptr<uint8_t>(),
            rows, k, rowpad, kpad);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return {data, blocked};
    }
    auto padded=torch::empty({rowpad,kpad/2},data.options());
    int64_t count=rowpad*kpad/2;
    prepare_operand<<<(count+255)/256,256,0,stream>>>(
        data.data_ptr<uint8_t>(),scales.data_ptr<uint8_t>(),
        padded.data_ptr<uint8_t>(),blocked.data_ptr<uint8_t>(),rows,k,rowpad,kpad);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {padded,blocked};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) { m.def("prepare",&prepare); }
