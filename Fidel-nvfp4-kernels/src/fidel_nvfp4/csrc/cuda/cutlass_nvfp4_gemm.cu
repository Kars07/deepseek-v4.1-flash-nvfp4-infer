#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>

#include "cutlass/cutlass.h"
#include "cutlass/bfloat16.h"
#include "cute/tensor.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/util/packed_stride.hpp"

namespace {
using namespace cute;
using ElementA = cutlass::nv_float4_t<cutlass::float_e2m1_t>;
using ElementB = cutlass::nv_float4_t<cutlass::float_e2m1_t>;
using ElementC = float;
using ElementD = float;
using Accumulator = float;
using Arch = cutlass::arch::Sm100;
using Operation = cutlass::arch::OpClassBlockScaledTensorOp;
using Tile = Shape<_128,_128,_256>;
using Cluster = Shape<_1,_1,_1>;

using Epilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
    Arch, Operation, Tile, Cluster,
    cutlass::epilogue::collective::EpilogueTileAuto,
    Accumulator, Accumulator,
    ElementC, cutlass::layout::RowMajor, 4,
    ElementD, cutlass::layout::RowMajor, 4,
    cutlass::epilogue::collective::EpilogueScheduleAuto
>::CollectiveOp;

using Mainloop = typename cutlass::gemm::collective::CollectiveBuilder<
    Arch, Operation,
    ElementA, cutlass::layout::RowMajor, 32,
    ElementB, cutlass::layout::ColumnMajor, 32,
    Accumulator, Tile, Cluster,
    cutlass::gemm::collective::StageCountAutoCarveout<
        static_cast<int>(sizeof(typename Epilogue::SharedStorage))>,
    cutlass::gemm::collective::KernelScheduleAuto
>::CollectiveOp;

using Kernel = cutlass::gemm::kernel::GemmUniversal<
    Shape<int,int,int,int>, Mainloop, Epilogue, void>;
using Gemm = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;
using ScaleLayoutA = typename Kernel::CollectiveMainloop::LayoutSFA;
using ScaleLayoutB = typename Kernel::CollectiveMainloop::LayoutSFB;
using ScaledConfig = typename Kernel::CollectiveMainloop::Sm1xxBlkScaledConfig;

using ElementCBF16 = cutlass::bfloat16_t;
using ElementDBF16 = cutlass::bfloat16_t;
using EpilogueBF16 = typename cutlass::epilogue::collective::CollectiveBuilder<
    Arch, Operation, Tile, Cluster,
    cutlass::epilogue::collective::EpilogueTileAuto,
    Accumulator, Accumulator,
    ElementCBF16, cutlass::layout::RowMajor, 8,
    ElementDBF16, cutlass::layout::RowMajor, 8,
    cutlass::epilogue::collective::EpilogueScheduleAuto
>::CollectiveOp;

using MainloopBF16 = typename cutlass::gemm::collective::CollectiveBuilder<
    Arch, Operation,
    ElementA, cutlass::layout::RowMajor, 32,
    ElementB, cutlass::layout::ColumnMajor, 32,
    Accumulator, Tile, Cluster,
    cutlass::gemm::collective::StageCountAutoCarveout<
        static_cast<int>(sizeof(typename EpilogueBF16::SharedStorage))>,
    cutlass::gemm::collective::KernelScheduleAuto
>::CollectiveOp;

using KernelBF16 = cutlass::gemm::kernel::GemmUniversal<
    Shape<int,int,int,int>, MainloopBF16, EpilogueBF16, void>;
using GemmBF16 = cutlass::gemm::device::GemmUniversalAdapter<KernelBF16>;
using ScaleLayoutABF16 = typename KernelBF16::CollectiveMainloop::LayoutSFA;
using ScaleLayoutBBF16 = typename KernelBF16::CollectiveMainloop::LayoutSFB;
using ScaledConfigBF16 = typename KernelBF16::CollectiveMainloop::Sm1xxBlkScaledConfig;

std::vector<torch::Tensor> run(torch::Tensor a, torch::Tensor scale_a,
                               torch::Tensor b, torch::Tensor scale_b,
                               int64_t m, int64_t n, int64_t k) {
    TORCH_CHECK(a.is_cuda() && b.is_cuda() && scale_a.is_cuda() && scale_b.is_cuda(),
                "CUTLASS NVFP4 operands must be CUDA tensors");
    TORCH_CHECK(a.scalar_type()==torch::kUInt8 && b.scalar_type()==torch::kUInt8 &&
                scale_a.scalar_type()==torch::kUInt8 && scale_b.scalar_type()==torch::kUInt8 &&
                a.is_contiguous() && b.is_contiguous() && scale_a.is_contiguous() &&
                scale_b.is_contiguous(), "CUTLASS NVFP4 operands require contiguous byte storage");
    TORCH_CHECK(m>0 && n>0 && k>=256 && k%256==0 && m%128==0 && n%128==0,
                "CUTLASS NVFP4 padded shape must be 128x128x256 aligned");
    TORCH_CHECK(a.numel()==m*k/2 && b.numel()==n*k/2 &&
                scale_a.numel()==m*k/16 && scale_b.numel()==n*k/16,
                "CUTLASS NVFP4 packed/scale storage has the wrong size");
    TORCH_CHECK(a.get_device()==b.get_device() && a.get_device()==scale_a.get_device() &&
                a.get_device()==scale_b.get_device(), "CUTLASS NVFP4 device mismatch");

    auto out=torch::empty({m,n},a.options().dtype(torch::kFloat32));
    auto stride_a=cutlass::make_cute_packed_stride(typename Kernel::StrideA{},
                                                   {int(m),int(k),1});
    auto stride_b=cutlass::make_cute_packed_stride(typename Kernel::StrideB{},
                                                   {int(n),int(k),1});
    auto stride_c=cutlass::make_cute_packed_stride(typename Kernel::StrideC{},
                                                   {int(m),int(n),1});
    auto stride_d=cutlass::make_cute_packed_stride(typename Kernel::StrideD{},
                                                   {int(m),int(n),1});
    ScaleLayoutA layout_sa=ScaledConfig::tile_atom_to_shape_SFA(
        cute::make_shape(int(m),int(n),int(k),1));
    ScaleLayoutB layout_sb=ScaledConfig::tile_atom_to_shape_SFB(
        cute::make_shape(int(m),int(n),int(k),1));
    TORCH_CHECK(int64_t(size(filter_zeros(layout_sa)))==scale_a.numel() &&
                int64_t(size(filter_zeros(layout_sb)))==scale_b.numel(),
                "CUTLASS scale layout does not match recipe storage");

    using DataA = typename ElementA::DataType;
    using DataB = typename ElementB::DataType;
    using ScaleA = typename ElementA::ScaleFactorType;
    using ScaleB = typename ElementB::ScaleFactorType;
    typename Gemm::Arguments arguments{
        cutlass::gemm::GemmUniversalMode::kGemm,
        {int(m),int(n),int(k),1},
        {reinterpret_cast<DataA const*>(a.data_ptr<uint8_t>()),stride_a,
         reinterpret_cast<DataB const*>(b.data_ptr<uint8_t>()),stride_b,
         reinterpret_cast<ScaleA const*>(scale_a.data_ptr<uint8_t>()),layout_sa,
         reinterpret_cast<ScaleB const*>(scale_b.data_ptr<uint8_t>()),layout_sb},
        {{1.f,0.f},out.data_ptr<float>(),stride_c,out.data_ptr<float>(),stride_d}
    };
    Gemm gemm;
    auto status=gemm.can_implement(arguments);
    TORCH_CHECK(status==cutlass::Status::kSuccess,"CUTLASS NVFP4 cannot implement: ",int(status));
    size_t workspace_bytes=Gemm::get_workspace_size(arguments);
    auto workspace=torch::empty({static_cast<int64_t>(workspace_bytes)},
                                a.options().dtype(torch::kUInt8));
    auto stream=c10::cuda::getCurrentCUDAStream(a.get_device()).stream();
    status=gemm.initialize(arguments,workspace_bytes ? workspace.data_ptr<uint8_t>() : nullptr,stream);
    TORCH_CHECK(status==cutlass::Status::kSuccess,"CUTLASS NVFP4 initialize failed: ",int(status));
    status=gemm.run(stream);
    TORCH_CHECK(status==cutlass::Status::kSuccess,"CUTLASS NVFP4 run failed: ",int(status));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out,workspace};
}

torch::Tensor run_bf16(torch::Tensor a, torch::Tensor scale_a,
                       torch::Tensor b, torch::Tensor scale_b,
                       int64_t m, int64_t n, int64_t k) {
    TORCH_CHECK(a.is_cuda() && b.is_cuda() && scale_a.is_cuda() && scale_b.is_cuda(),
                "CUTLASS NVFP4 operands must be CUDA tensors");
    TORCH_CHECK(a.scalar_type()==torch::kUInt8 && b.scalar_type()==torch::kUInt8 &&
                scale_a.scalar_type()==torch::kUInt8 && scale_b.scalar_type()==torch::kUInt8 &&
                a.is_contiguous() && b.is_contiguous() && scale_a.is_contiguous() &&
                scale_b.is_contiguous(), "CUTLASS NVFP4 operands require contiguous byte storage");
    TORCH_CHECK(m>0 && n>0 && k>=256 && k%256==0 && m%128==0 && n%128==0,
                "CUTLASS NVFP4 padded shape must be 128x128x256 aligned");
    TORCH_CHECK(a.numel()==m*k/2 && b.numel()==n*k/2 &&
                scale_a.numel()==m*k/16 && scale_b.numel()==n*k/16,
                "CUTLASS NVFP4 packed/scale storage has the wrong size");
    TORCH_CHECK(a.get_device()==b.get_device() && a.get_device()==scale_a.get_device() &&
                a.get_device()==scale_b.get_device(), "CUTLASS NVFP4 device mismatch");

    auto out=torch::empty({m,n},a.options().dtype(torch::kBFloat16));
    auto stride_a=cutlass::make_cute_packed_stride(typename KernelBF16::StrideA{},
                                                   {int(m),int(k),1});
    auto stride_b=cutlass::make_cute_packed_stride(typename KernelBF16::StrideB{},
                                                   {int(n),int(k),1});
    auto stride_c=cutlass::make_cute_packed_stride(typename KernelBF16::StrideC{},
                                                   {int(m),int(n),1});
    auto stride_d=cutlass::make_cute_packed_stride(typename KernelBF16::StrideD{},
                                                   {int(m),int(n),1});
    ScaleLayoutABF16 layout_sa=ScaledConfigBF16::tile_atom_to_shape_SFA(
        cute::make_shape(int(m),int(n),int(k),1));
    ScaleLayoutBBF16 layout_sb=ScaledConfigBF16::tile_atom_to_shape_SFB(
        cute::make_shape(int(m),int(n),int(k),1));
    TORCH_CHECK(int64_t(size(filter_zeros(layout_sa)))==scale_a.numel() &&
                int64_t(size(filter_zeros(layout_sb)))==scale_b.numel(),
                "CUTLASS scale layout does not match recipe storage");

    using DataA = typename ElementA::DataType;
    using DataB = typename ElementB::DataType;
    using ScaleA = typename ElementA::ScaleFactorType;
    using ScaleB = typename ElementB::ScaleFactorType;
    auto* out_ptr = reinterpret_cast<ElementDBF16*>(out.data_ptr<at::BFloat16>());
    typename GemmBF16::Arguments arguments{
        cutlass::gemm::GemmUniversalMode::kGemm,
        {int(m),int(n),int(k),1},
        {reinterpret_cast<DataA const*>(a.data_ptr<uint8_t>()),stride_a,
         reinterpret_cast<DataB const*>(b.data_ptr<uint8_t>()),stride_b,
         reinterpret_cast<ScaleA const*>(scale_a.data_ptr<uint8_t>()),layout_sa,
         reinterpret_cast<ScaleB const*>(scale_b.data_ptr<uint8_t>()),layout_sb},
        {{1.f,0.f},out_ptr,stride_c,out_ptr,stride_d}
    };
    GemmBF16 gemm;
    auto status=gemm.can_implement(arguments);
    TORCH_CHECK(status==cutlass::Status::kSuccess,"CUTLASS NVFP4 BF16 cannot implement: ",int(status));
    size_t workspace_bytes=GemmBF16::get_workspace_size(arguments);
    torch::Tensor workspace;
    uint8_t* ws_ptr = nullptr;
    if (workspace_bytes > 0) {
        workspace=torch::empty({static_cast<int64_t>(workspace_bytes)},
                               a.options().dtype(torch::kUInt8));
        ws_ptr = workspace.data_ptr<uint8_t>();
    }
    auto stream=c10::cuda::getCurrentCUDAStream(a.get_device()).stream();
    status=gemm.initialize(arguments,ws_ptr,stream);
    TORCH_CHECK(status==cutlass::Status::kSuccess,"CUTLASS NVFP4 BF16 initialize failed: ",int(status));
    status=gemm.run(stream);
    TORCH_CHECK(status==cutlass::Status::kSuccess,"CUTLASS NVFP4 BF16 run failed: ",int(status));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {
    m.def("run",&run);
    m.def("run_bf16",&run_bf16);
}
