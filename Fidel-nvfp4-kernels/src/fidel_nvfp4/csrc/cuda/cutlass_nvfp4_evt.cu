// SM100 CUTLASS 4.x Epilogue Visitor Tree (EVT) kernels for NVFP4 Linear & MLA.
// Fuses per-row/per-col FP32 global scales (and RoPE C-matrix add) directly inside
// the Blackwell SM100 epilogue to eliminate post-GEMM HBM round-trips.
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>

#include "cutlass/cutlass.h"
#include "cutlass/bfloat16.h"
#include "cute/tensor.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/epilogue/fusion/operations.hpp"
#include "cutlass/epilogue/fusion/sm90_callbacks_tma_warpspecialized.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/util/packed_stride.hpp"

namespace {
using namespace cute;
using ElementA = cutlass::nv_float4_t<cutlass::float_e2m1_t>;
using ElementB = cutlass::nv_float4_t<cutlass::float_e2m1_t>;
using ElementC = cutlass::bfloat16_t;
using ElementD = cutlass::bfloat16_t;
using ElementAccumulator = float;
using ElementCompute = float;
using Arch = cutlass::arch::Sm100;
using Operation = cutlass::arch::OpClassBlockScaledTensorOp;
using Tile = Shape<_128, _128, _256>;
using Cluster = Shape<_1, _1, _1>;

static constexpr auto RoundStyle = cutlass::FloatRoundStyle::round_to_nearest;

// ---------------------------------------------------------------------------
// EVT 1: D[m, n] = ga[m] * acc[m, n]  (StaticNVFP4Linear fast path, no C read)
// ---------------------------------------------------------------------------
using ColScaleNode = cutlass::epilogue::fusion::Sm90ColBroadcast<
    0, Tile, float, float, cute::Stride<cute::_1, cute::_0, cute::_0>>;
using RowScaleNode = cutlass::epilogue::fusion::Sm90RowBroadcast<
    0, Tile, float, float, cute::Stride<cute::_0, cute::_1, cute::_0>>;
using AccNode = cutlass::epilogue::fusion::Sm90AccFetch;
using SrcCNode = cutlass::epilogue::fusion::Sm90SrcFetch<ElementC>;
using ScalarBetaNode = cutlass::epilogue::fusion::Sm90ScalarBroadcast<float>;

using MulF32 = cutlass::epilogue::fusion::Sm90Compute<
    cutlass::multiplies, ElementCompute, ElementCompute, RoundStyle>;
using MulToBF16 = cutlass::epilogue::fusion::Sm90Compute<
    cutlass::multiplies, ElementD, ElementCompute, RoundStyle>;
using FmaToBF16 = cutlass::epilogue::fusion::Sm90Compute<
    cutlass::multiply_add, ElementD, ElementCompute, RoundStyle>;

// Linear EVT: D = ga[m] * acc
using LinearRowScaleEVT = cutlass::epilogue::fusion::Sm90EVT<
    MulToBF16,
    ColScaleNode,
    AccNode
>;

using EpilogueLinearEVT = typename cutlass::epilogue::collective::CollectiveBuilder<
    Arch, Operation, Tile, Cluster,
    cutlass::epilogue::collective::EpilogueTileAuto,
    ElementAccumulator, ElementCompute,
    void, cutlass::layout::RowMajor, 8,
    ElementD, cutlass::layout::RowMajor, 8,
    cutlass::epilogue::collective::EpilogueScheduleAuto,
    LinearRowScaleEVT
>::CollectiveOp;

using MainloopLinearEVT = typename cutlass::gemm::collective::CollectiveBuilder<
    Arch, Operation,
    ElementA, cutlass::layout::RowMajor, 32,
    ElementB, cutlass::layout::ColumnMajor, 32,
    ElementAccumulator, Tile, Cluster,
    cutlass::gemm::collective::StageCountAutoCarveout<
        static_cast<int>(sizeof(typename EpilogueLinearEVT::SharedStorage))>,
    cutlass::gemm::collective::KernelScheduleAuto
>::CollectiveOp;

using KernelLinearEVT = cutlass::gemm::kernel::GemmUniversal<
    Shape<int, int, int, int>, MainloopLinearEVT, EpilogueLinearEVT, void>;
using GemmLinearEVT = cutlass::gemm::device::GemmUniversalAdapter<KernelLinearEVT>;

// ---------------------------------------------------------------------------
// EVT 2: D[m, n] = (ga_scaled[m] * acc[m, n]) * gb[n] + inv_sqrt_d * C_rope[m, n]
// ---------------------------------------------------------------------------
using AccTimesGa = cutlass::epilogue::fusion::Sm90EVT<
    MulF32,
    ColScaleNode,
    AccNode
>;
using AccTimesGaGb = cutlass::epilogue::fusion::Sm90EVT<
    MulF32,
    RowScaleNode,
    AccTimesGa
>;
// FmaToBF16(beta, C, AccTimesGaGb) = beta * C + AccTimesGaGb
using MLAScaleRopeEVT = cutlass::epilogue::fusion::Sm90EVT<
    FmaToBF16,
    ScalarBetaNode,
    SrcCNode,
    AccTimesGaGb
>;

using EpilogueMLAEVT = typename cutlass::epilogue::collective::CollectiveBuilder<
    Arch, Operation, Tile, Cluster,
    cutlass::epilogue::collective::EpilogueTileAuto,
    ElementAccumulator, ElementCompute,
    ElementC, cutlass::layout::RowMajor, 8,
    ElementD, cutlass::layout::RowMajor, 8,
    cutlass::epilogue::collective::EpilogueScheduleAuto,
    MLAScaleRopeEVT
>::CollectiveOp;

using MainloopMLAEVT = typename cutlass::gemm::collective::CollectiveBuilder<
    Arch, Operation,
    ElementA, cutlass::layout::RowMajor, 32,
    ElementB, cutlass::layout::ColumnMajor, 32,
    ElementAccumulator, Tile, Cluster,
    cutlass::gemm::collective::StageCountAutoCarveout<
        static_cast<int>(sizeof(typename EpilogueMLAEVT::SharedStorage))>,
    cutlass::gemm::collective::KernelScheduleAuto
>::CollectiveOp;

using KernelMLAEVT = cutlass::gemm::kernel::GemmUniversal<
    Shape<int, int, int, int>, MainloopMLAEVT, EpilogueMLAEVT, void>;
using GemmMLAEVT = cutlass::gemm::device::GemmUniversalAdapter<KernelMLAEVT>;

torch::Tensor run_bf16_rowscale_evt(
    torch::Tensor a, torch::Tensor scale_a,
    torch::Tensor b, torch::Tensor scale_b,
    torch::Tensor ga_row,
    int64_t m, int64_t n, int64_t k) {
    TORCH_CHECK(a.is_cuda() && b.is_cuda() && scale_a.is_cuda() && scale_b.is_cuda() && ga_row.is_cuda(),
                "CUTLASS EVT operands must be CUDA tensors");
    TORCH_CHECK(m > 0 && n > 0 && k >= 256 && k % 256 == 0 && m % 128 == 0 && n % 128 == 0,
                "CUTLASS EVT shape must be 128x128x256 aligned");
    TORCH_CHECK(ga_row.scalar_type() == torch::kFloat32 && ga_row.is_contiguous() && ga_row.numel() == m,
                "ga_row must be contiguous float32 [m]");

    auto out = torch::empty({m, n}, a.options().dtype(torch::kBFloat16));
    auto stride_a = cutlass::make_cute_packed_stride(typename KernelLinearEVT::StrideA{}, {int(m), int(k), 1});
    auto stride_b = cutlass::make_cute_packed_stride(typename KernelLinearEVT::StrideB{}, {int(n), int(k), 1});
    auto stride_d = cutlass::make_cute_packed_stride(typename KernelLinearEVT::StrideD{}, {int(m), int(n), 1});

    using ScaledCfg = typename KernelLinearEVT::CollectiveMainloop::Sm1xxBlkScaledConfig;
    auto layout_sa = ScaledCfg::tile_atom_to_shape_SFA(cute::make_shape(int(m), int(n), int(k), 1));
    auto layout_sb = ScaledCfg::tile_atom_to_shape_SFB(cute::make_shape(int(m), int(n), int(k), 1));

    using DataA = typename ElementA::DataType;
    using DataB = typename ElementB::DataType;
    using ScaleA = typename ElementA::ScaleFactorType;
    using ScaleB = typename ElementB::ScaleFactorType;
    auto* out_ptr = reinterpret_cast<ElementD*>(out.data_ptr<at::BFloat16>());

    typename LinearRowScaleEVT::Arguments evt_args{
        {ga_row.data_ptr<float>(), float(0.f), {cute::_1{}, cute::_0{}, cute::_0{}}},
        {},
        {}
    };
    typename GemmLinearEVT::Arguments arguments{
        cutlass::gemm::GemmUniversalMode::kGemm,
        {int(m), int(n), int(k), 1},
        {reinterpret_cast<DataA const*>(a.data_ptr<uint8_t>()), stride_a,
         reinterpret_cast<DataB const*>(b.data_ptr<uint8_t>()), stride_b,
         reinterpret_cast<ScaleA const*>(scale_a.data_ptr<uint8_t>()), layout_sa,
         reinterpret_cast<ScaleB const*>(scale_b.data_ptr<uint8_t>()), layout_sb},
        {evt_args, nullptr, {}, out_ptr, stride_d}
    };

    GemmLinearEVT gemm;
    auto status = gemm.can_implement(arguments);
    TORCH_CHECK(status == cutlass::Status::kSuccess, "CUTLASS LinearEVT cannot implement: ", int(status));
    size_t ws_bytes = GemmLinearEVT::get_workspace_size(arguments);
    torch::Tensor ws;
    uint8_t* ws_ptr = nullptr;
    if (ws_bytes > 0) {
        ws = torch::empty({static_cast<int64_t>(ws_bytes)}, a.options().dtype(torch::kUInt8));
        ws_ptr = ws.data_ptr<uint8_t>();
    }
    auto stream = c10::cuda::getCurrentCUDAStream(a.get_device()).stream();
    status = gemm.initialize(arguments, ws_ptr, stream);
    TORCH_CHECK(status == cutlass::Status::kSuccess, "CUTLASS LinearEVT initialize failed: ", int(status));
    status = gemm.run(stream);
    TORCH_CHECK(status == cutlass::Status::kSuccess, "CUTLASS LinearEVT run failed: ", int(status));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

torch::Tensor run_bf16_mla_evt(
    torch::Tensor a, torch::Tensor scale_a,
    torch::Tensor b, torch::Tensor scale_b,
    torch::Tensor c_rope,
    torch::Tensor ga_scaled,
    torch::Tensor gb_col,
    double inv_sqrt_d,
    int64_t m, int64_t n, int64_t k) {
    TORCH_CHECK(a.is_cuda() && b.is_cuda() && c_rope.is_cuda() && ga_scaled.is_cuda() && gb_col.is_cuda(),
                "CUTLASS MLA EVT operands must be CUDA tensors");
    TORCH_CHECK(m > 0 && n > 0 && k >= 256 && k % 256 == 0 && m % 128 == 0 && n % 128 == 0,
                "CUTLASS MLA EVT shape must be 128x128x256 aligned");
    TORCH_CHECK(c_rope.scalar_type() == torch::kBFloat16 && c_rope.is_contiguous() &&
                c_rope.size(0) == m && c_rope.size(1) == n,
                "c_rope must be contiguous BF16 [m, n]");
    TORCH_CHECK(ga_scaled.scalar_type() == torch::kFloat32 && ga_scaled.is_contiguous() && ga_scaled.numel() == m,
                "ga_scaled must be contiguous float32 [m]");
    TORCH_CHECK(gb_col.scalar_type() == torch::kFloat32 && gb_col.is_contiguous() && gb_col.numel() == n,
                "gb_col must be contiguous float32 [n]");

    auto out = torch::empty({m, n}, a.options().dtype(torch::kBFloat16));
    auto stride_a = cutlass::make_cute_packed_stride(typename KernelMLAEVT::StrideA{}, {int(m), int(k), 1});
    auto stride_b = cutlass::make_cute_packed_stride(typename KernelMLAEVT::StrideB{}, {int(n), int(k), 1});
    auto stride_c = cutlass::make_cute_packed_stride(typename KernelMLAEVT::StrideC{}, {int(m), int(n), 1});
    auto stride_d = cutlass::make_cute_packed_stride(typename KernelMLAEVT::StrideD{}, {int(m), int(n), 1});

    using ScaledCfg = typename KernelMLAEVT::CollectiveMainloop::Sm1xxBlkScaledConfig;
    auto layout_sa = ScaledCfg::tile_atom_to_shape_SFA(cute::make_shape(int(m), int(n), int(k), 1));
    auto layout_sb = ScaledCfg::tile_atom_to_shape_SFB(cute::make_shape(int(m), int(n), int(k), 1));

    using DataA = typename ElementA::DataType;
    using DataB = typename ElementB::DataType;
    using ScaleA = typename ElementA::ScaleFactorType;
    using ScaleB = typename ElementB::ScaleFactorType;
    auto* c_ptr = reinterpret_cast<ElementC const*>(c_rope.data_ptr<at::BFloat16>());
    auto* out_ptr = reinterpret_cast<ElementD*>(out.data_ptr<at::BFloat16>());

    float beta_val = static_cast<float>(inv_sqrt_d);
    typename AccTimesGa::Arguments acc_ga_args{
        {ga_scaled.data_ptr<float>(), float(0.f), {cute::_1{}, cute::_0{}, cute::_0{}}},
        {},
        {}
    };
    typename AccTimesGaGb::Arguments acc_gagb_args{
        {gb_col.data_ptr<float>(), float(0.f), {cute::_0{}, cute::_1{}, cute::_0{}}},
        acc_ga_args,
        {}
    };
    typename MLAScaleRopeEVT::Arguments evt_args{
        {{beta_val}},
        {},
        acc_gagb_args,
        {}
    };

    typename GemmMLAEVT::Arguments arguments{
        cutlass::gemm::GemmUniversalMode::kGemm,
        {int(m), int(n), int(k), 1},
        {reinterpret_cast<DataA const*>(a.data_ptr<uint8_t>()), stride_a,
         reinterpret_cast<DataB const*>(b.data_ptr<uint8_t>()), stride_b,
         reinterpret_cast<ScaleA const*>(scale_a.data_ptr<uint8_t>()), layout_sa,
         reinterpret_cast<ScaleB const*>(scale_b.data_ptr<uint8_t>()), layout_sb},
        {evt_args, c_ptr, stride_c, out_ptr, stride_d}
    };

    GemmMLAEVT gemm;
    auto status = gemm.can_implement(arguments);
    TORCH_CHECK(status == cutlass::Status::kSuccess, "CUTLASS MLA EVT cannot implement: ", int(status));
    size_t ws_bytes = GemmMLAEVT::get_workspace_size(arguments);
    torch::Tensor ws;
    uint8_t* ws_ptr = nullptr;
    if (ws_bytes > 0) {
        ws = torch::empty({static_cast<int64_t>(ws_bytes)}, a.options().dtype(torch::kUInt8));
        ws_ptr = ws.data_ptr<uint8_t>();
    }
    auto stream = c10::cuda::getCurrentCUDAStream(a.get_device()).stream();
    status = gemm.initialize(arguments, ws_ptr, stream);
    TORCH_CHECK(status == cutlass::Status::kSuccess, "CUTLASS MLA EVT initialize failed: ", int(status));
    status = gemm.run(stream);
    TORCH_CHECK(status == cutlass::Status::kSuccess, "CUTLASS MLA EVT run failed: ", int(status));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("run_bf16_rowscale_evt", &run_bf16_rowscale_evt);
    m.def("run_bf16_mla_evt", &run_bf16_mla_evt);
}
