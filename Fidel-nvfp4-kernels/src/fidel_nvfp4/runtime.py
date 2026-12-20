"""Quartet style training with CUDA quantization and native B200 FP4 GEMM."""
from dataclasses import dataclass
from itertools import count
from ._build import load_cuda
import os

import torch
from torch import nn
from torch.nn import functional as F

_extension = None
_fused_extension = None
_bridge_extension = None
_cutlass_extension = None
_cutlass_evt_extension = None
_flashmla_extension = None
_forward_fused_extension = None
_backward_fused_extension = None
_forward_blend = 1.0
_fused_dispatch = False
_tensorcore_dispatch = False
_rounding_sequence = count()
_causal_runtime = False
_rounding_epoch = 0
CAUSAL_RUNTIME_CONTRACT = "row_global_fixed_cutlass_tiles_token_order_epoch_philox_v2"


def set_causal_runtime(enabled=True):
    global _causal_runtime
    _causal_runtime = bool(enabled)


def causal_runtime():
    return _causal_runtime


def set_rounding_epoch(value):
    """Fresh independent microbatch streams; reproducible teacher/prefix tests."""
    global _rounding_epoch
    if int(value) < 0:
        raise ValueError("Negative rounding epoch")
    _rounding_epoch = int(value)


def rounding_epoch():
    return _rounding_epoch


def _call_seed(seed):
    salt = _rounding_epoch if _causal_runtime else next(_rounding_sequence)
    return (int(seed) + salt * 0x9e3779b9) & ((1 << 62) - 1)


def stable_native_linear(x, weight, bias=None, *, seed=0, checkpoint_quantized=False, row_offset=0):
    """Stable bridge row tiles; one quantization and CUTLASS GEMM per recipe operand.

    CUTLASS has a fixed 128-row tensor-core tile. Row-local global scales and
    Philox addresses preserve existing rows when more such tiles are added.
    The checkpoint bridge needs explicit fixed-size Torch GEMMs as well.
    """
    shape = x.shape
    rows = x.reshape(-1, shape[-1])
    recipe_value = None
    if not (checkpoint_quantized and _forward_blend == 0.0):
        padded_rows = F.pad(rows,(0,0,0,(-rows.shape[0]) % 128))
        recipe_value = linear(padded_rows.float(),weight.float(),
                              None if bias is None else bias.float(),
                              seed=seed + row_offset * 0x85ebca6b)[:rows.shape[0]].to(x.dtype)
        if _forward_blend == 1.0:
            return recipe_value.reshape(*shape[:-1],weight.shape[0])
    outputs = []
    for start in range(0, rows.shape[0], 128):
        block = rows[start:start + 128]
        live = block.shape[0]
        padded = F.pad(block, (0, 0, 0, 128 - live))
        if checkpoint_quantized and _forward_blend == 0.0:
            outputs.append(checkpoint_bridge_linear(padded, weight, bias)[:live])
            continue
        tile_recipe = recipe_value[start:start+live]
        if checkpoint_quantized:
            baseline = checkpoint_bridge_linear(padded, weight, bias)[:live]
            value = (1 - _forward_blend) * baseline + _forward_blend * tile_recipe
        else:
            baseline = (F.linear(padded, weight, bias) if padded.dtype == weight.dtype else
                        F.linear(padded.float(), weight.float(),
                                 None if bias is None else bias.float()).to(x.dtype))
            value = blend_reference(baseline[:live], tile_recipe)
        outputs.append(value)
    return torch.cat(outputs).reshape(*shape[:-1], weight.shape[0])
_operand_layout_extension = None
_native_operand_layout = True
BRIDGE_GRADIENT_MODE = "checkpoint_quantized_row_ste_bf16_recombine_v2"


def set_native_operand_layout(enabled):
    global _native_operand_layout
    _native_operand_layout = bool(enabled)


def prepare_cutlass_operand(packed):
    global _operand_layout_extension
    if _operand_layout_extension is None:
        _operand_layout_extension = load_cuda("operand_layout", "cutlass_operand_layout.cu")
    return _operand_layout_extension.prepare(packed.data, packed.scales)


def set_forward_blend(value: float):
    """0 keeps checkpoint forward values; 1 uses recipe forward values."""
    global _forward_blend
    if not 0.0 <= value <= 1.0:
        raise ValueError("forward blend must be in [0, 1]")
    _forward_blend = float(value)


def forward_blend() -> float:
    return _forward_blend


def set_fused_dispatch(enabled: bool):
    """Opt in to the validated CUDA-core fused path for diagnostics."""
    global _fused_dispatch
    _fused_dispatch = bool(enabled)


def set_tensorcore_dispatch(enabled: bool):
    """Opt in to the parity-tested SM100 fused path for diagnostics."""
    global _tensorcore_dispatch
    _tensorcore_dispatch = bool(enabled)


def blend_reference(reference: torch.Tensor, recipe: torch.Tensor):
    """Reference-valued straight-through start with recipe-only derivative."""
    if _forward_blend == 1.0:
        return recipe
    reference = reference.to(recipe.dtype).detach()
    return reference + (recipe - recipe.detach()) + _forward_blend * (recipe.detach() - reference)


def _ext():
    global _extension
    if _extension is None:
        _extension = load_cuda("quantize", "nvfp4_quant_gemm.cu")
    return _extension


def _fused_ext():
    global _fused_extension
    if _fused_extension is None:
        _fused_extension = load_cuda("rht_eden", "fused_rht_eden.cu")
    return _fused_extension


def _bridge_ext():
    global _bridge_extension
    if _bridge_extension is None:
        _bridge_extension = load_cuda("legacy_bridge", "checkpoint_nvfp4_bridge.cu")
    return _bridge_extension


def _cutlass_ext():
    global _cutlass_extension
    if _cutlass_extension is None:
        _cutlass_extension = load_cuda("cutlass", "cutlass_nvfp4_gemm.cu", cutlass=True)
    return _cutlass_extension


def _cutlass_evt_ext():
    global _cutlass_evt_extension
    if _cutlass_evt_extension is None:
        _cutlass_evt_extension = load_cuda("cutlass_evt", "cutlass_nvfp4_evt.cu", cutlass=True)
    return _cutlass_evt_extension


def _flashmla_ext():
    global _flashmla_extension
    if _flashmla_extension is None:
        _flashmla_extension = load_cuda("flashmla", "flashmla_nvfp4.cu")
    return _flashmla_extension


def _forward_fused_ext():
    global _forward_fused_extension
    if _forward_fused_extension is None:
        _forward_fused_extension = load_cuda("fused_forward", "fused_forward_quant_gemm.cu")
    return _forward_fused_extension


def _backward_fused_ext():
    global _backward_fused_extension
    if _backward_fused_extension is None:
        _backward_fused_extension = load_cuda("fused_backward", "fused_backward_requant_gemm.cu")
    return _backward_fused_extension


class _CheckpointBridgeLinear(torch.autograd.Function):
    """Checkpoint value with an STE matched to its effective quantized rows.

    The checkpoint's deterministic E2M1 rounding has no useful classical
    derivative. Holding its selected codes and row-mean scales fixed gives a
    local linear surrogate tied to the *checkpoint* value rather than the
    different block-scaled recipe. This surrogate is not claimed unbiased.
    """

    @staticmethod
    def forward(ctx, x, weight, bias):
        shape = x.shape
        rows = x.reshape(-1, shape[-1]).float().contiguous()
        qx, sx = _bridge_ext().quantize(rows)
        qw, sw = _bridge_ext().quantize(weight.float().contiguous())
        dot = (qx @ qw.T).to(torch.bfloat16)
        ax = sx.mean(dim=1, keepdim=True)
        aw = sw.mean(dim=1, keepdim=True)
        if x.dtype == torch.bfloat16:
            output = (dot * ax) * aw.T
        else:
            output = dot.float() * ax.float() * aw.T.float()
        ctx.save_for_backward(qx, ax, qw, aw)
        ctx.x_shape = shape
        ctx.x_dtype = x.dtype
        ctx.weight_dtype = weight.dtype
        ctx.bias_dtype = None if bias is None else bias.dtype
        output = output.reshape(*shape[:-1], weight.shape[0])
        return output + bias.to(output.dtype) if bias is not None else output

    @staticmethod
    def backward(ctx, grad_output):
        qx, ax, qw, aw = ctx.saved_tensors
        g = grad_output.reshape(-1, qw.shape[0]).float()
        dx = dw = db = None
        if ctx.needs_input_grad[0]:
            effective_weight = qw.float() * aw.float()
            dx = (g @ effective_weight).reshape(ctx.x_shape).to(ctx.x_dtype)
        if ctx.needs_input_grad[1]:
            effective_input = qx.float() * ax.float()
            dw_fp32 = g.T @ effective_input
            if os.environ.get("FIDEL_NVFP4_DEBUG_GRADIENTS") == "1":
                maximum = float(dw_fp32.abs().max())
                if not bool(torch.isfinite(dw_fp32).all()) or maximum > 1e10:
                    print("BRIDGE_GRADIENT_DIAGNOSTIC " + str({
                        "weight_shape": list(qw.shape),
                        "upstream_finite": bool(torch.isfinite(g).all()),
                        "input_finite": bool(torch.isfinite(effective_input).all()),
                        "dw_max_abs": maximum,
                        "dw_nonfinite": int((~torch.isfinite(dw_fp32)).sum())
                    }), flush=True)
            dw = dw_fp32.to(ctx.weight_dtype)
        if ctx.needs_input_grad[2]:
            db = g.sum(0).to(ctx.bias_dtype)
        return dx, dw, db


def checkpoint_bridge_linear(x, weight, bias=None):
    """Native checkpoint forward with its own matched local STE."""
    return _CheckpointBridgeLinear.apply(x, weight, bias)


def blended_native_linear(x, weight, bias=None, *, seed=0,
                          checkpoint_quantized=False):
    """Ramp checkpoint and recipe values together with their own gradients."""
    if _causal_runtime:
        return stable_native_linear(x, weight, bias, seed=seed,
                                    checkpoint_quantized=checkpoint_quantized)
    if checkpoint_quantized and _forward_blend == 0.0:
        return checkpoint_bridge_linear(x, weight, bias)
    recipe = linear(x.float(), weight.float(),
                    None if bias is None else bias.float(), seed=seed).to(x.dtype)
    if _forward_blend == 1.0:
        return recipe
    if checkpoint_quantized:
        baseline = checkpoint_bridge_linear(x, weight, bias)
        return (1.0 - _forward_blend) * baseline + _forward_blend * recipe
    else:
        with torch.no_grad():
            baseline = F.linear(x, weight, bias)
    return blend_reference(baseline, recipe)


@dataclass(frozen=True)
class Packed:
    data: torch.Tensor
    scales: torch.Tensor
    global_scale: torch.Tensor

    @property
    def shape(self):
        return self.data.shape[0], self.data.shape[1] * 2

    def dequantize(self, *, dtype=torch.float32):
        if dtype == torch.bfloat16:
            return _ext().dequantize_bf16(self.data, self.scales, self.global_scale)
        return _ext().dequantize(self.data, self.scales, self.global_scale)


@dataclass(frozen=True)
class PreparedPacked:
    """Pre-packed, CUTLASS-swizzled static NVFP4 operand for zero-overhead inference."""
    data: torch.Tensor
    blocked_scales: torch.Tensor
    global_scale: torch.Tensor
    logical_shape: tuple
    padded_shape: tuple

    @property
    def shape(self):
        return self.logical_shape


def _require_matrix(x):
    if not x.is_cuda or x.ndim != 2 or x.shape[1] % 16:
        raise ValueError("recipe requires a CUDA matrix with K divisible by 16")
    if not x.is_floating_point():
        raise TypeError("recipe inputs must be floating point")


def _amax_no_alloc(x: torch.Tensor, *, rowwise: bool) -> torch.Tensor:
    """Compute abs-max without allocating an [M, K] x.abs() intermediate."""
    if rowwise:
        hi = x.amax(dim=1).float()
        lo = x.amin(dim=1).float()
        return torch.maximum(hi.abs(), lo.abs())
    return torch.maximum(x.amax().float().abs(), x.amin().float().abs())


def quantize(x, *, eden=False, seed=0, rowwise=False):
    _require_matrix(x)
    if x.dtype == torch.bfloat16:
        x_in = x.contiguous()
        if rowwise and not eden and x_in.shape[1] <= 16384:
            data, scales, _, global_scale = _ext().quantize_fast_bf16(x_in, True, False)
            return Packed(data, scales, global_scale)
    else:
        x_in = x.float().contiguous()
    # Global scales stay on device; per-token / causal activations use one per row.
    maximum = _amax_no_alloc(x_in, rowwise=rowwise)
    global_scale = (maximum / (6 * 448 * (16 / 17))).clamp_min(torch.finfo(torch.float32).tiny).contiguous()
    data, scales = _ext().quantize(x_in, global_scale, bool(eden), int(seed))
    return Packed(data, scales, global_scale)


def quantize_fast_prepared(x: torch.Tensor, *, want_scales: bool = False):
    """Single-launch fused rowwise-amax + SM100 PTX e2m1x2 quantize + CUTLASS blocked scales.

    Returns (Packed | None, PreparedPacked). When shapes are tile-aligned (M%128==0, K%256==0)
    and BF16 with K<=16384, avoids amax/amin and prepare_cutlass_operand completely.
    """
    _require_matrix(x)
    x_in = x.contiguous()
    m, k = x_in.shape
    if x_in.dtype == torch.bfloat16 and k <= 16384 and (m % 128 == 0) and (k % 256 == 0):
        data, scales, blocked, global_scale = _ext().quantize_fast_bf16(x_in, bool(want_scales), True)
        packed = Packed(data, scales, global_scale) if want_scales else None
        prepared = PreparedPacked(
            data=data,
            blocked_scales=blocked,
            global_scale=global_scale,
            logical_shape=(m, k),
            padded_shape=(m, k),
        )
        return packed, prepared
    packed = quantize(x_in, eden=False, seed=0, rowwise=True)
    ap, sa = prepare_cutlass_operand(packed)
    prepared = PreparedPacked(
        data=ap,
        blocked_scales=sa,
        global_scale=packed.global_scale,
        logical_shape=packed.shape,
        padded_shape=(ap.shape[0], ap.shape[1] * 2),
    )
    return (packed if want_scales else None), prepared


def rht_quantize_fast_prepared(x: torch.Tensor, rht_seed: int) -> PreparedPacked:
    """Single-launch fused 128-panel RHT + rowwise-amax + SM100 PTX quantize + CUTLASS blocked scales."""
    _require_matrix(x)
    x_in = x.contiguous()
    m, k = x_in.shape
    if x_in.dtype == torch.bfloat16 and (k % 128 == 0) and k <= 1024 and (m % 128 == 0) and (k % 256 == 0):
        data, blocked, global_scale = _ext().rht_quantize_fast_bf16(x_in, int(rht_seed))
        return PreparedPacked(
            data=data,
            blocked_scales=blocked,
            global_scale=global_scale,
            logical_shape=(m, k),
            padded_shape=(m, k),
        )
    rot = rht(x_in, rht_seed)
    _, prep = quantize_fast_prepared(rot, want_scales=False)
    return prep


def prepare_static_weight(weight: torch.Tensor, *, eden=False, seed=0, rowwise=False) -> PreparedPacked:
    """Quantize and CUTLASS-swizzle a static weight matrix once for inference/rollout."""
    if rowwise and not eden and weight.dtype == torch.bfloat16:
        _, prep = quantize_fast_prepared(weight, want_scales=False)
        return prep
    packed = quantize(weight, eden=eden, seed=seed, rowwise=rowwise)
    bp, sb = prepare_cutlass_operand(packed)
    return PreparedPacked(
        data=bp,
        blocked_scales=sb,
        global_scale=packed.global_scale,
        logical_shape=packed.shape,
        padded_shape=(bp.shape[0], bp.shape[1] * 2),
    )


def prepare_from_nvfp4_checkpoint(
    weight_uint8: torch.Tensor,
    weight_scale_uint8: torch.Tensor,
    weight_scale_2: torch.Tensor,
) -> PreparedPacked:
    """Wrap pre-quantized ModelOpt/NVIDIA NVFP4 checkpoint tensors directly for CUTLASS."""
    packed = Packed(
        data=weight_uint8.contiguous(),
        scales=weight_scale_uint8.view(torch.uint8).contiguous(),
        global_scale=weight_scale_2.float().contiguous(),
    )
    bp, sb = prepare_cutlass_operand(packed)
    return PreparedPacked(
        data=bp,
        blocked_scales=sb,
        global_scale=packed.global_scale,
        logical_shape=packed.shape,
        padded_shape=(bp.shape[0], bp.shape[1] * 2),
    )


def fused_forward_quant_gemm(x, weight, *, seed_x=0, seed_w=1):
    """Single CUDA launch after global-scale reductions; returns packed stash."""
    _require_matrix(x)
    _require_matrix(weight)
    if x.shape[1] != weight.shape[1]:
        raise ValueError("linear input/weight mismatch")
    x = x.float().contiguous()
    weight = weight.float().contiguous()
    gx = (x.abs().amax() / (6 * 448 * (16 / 17))).clamp_min(torch.finfo(torch.float32).tiny)
    gw = (weight.abs().amax() / (6 * 448 * (16 / 17))).clamp_min(torch.finfo(torch.float32).tiny)
    y, xd, xs, wd, ws = _forward_fused_ext().run(x, weight, gx, gw,
                                                  int(seed_x), int(seed_w))
    return y, Packed(xd, xs, gx), Packed(wd, ws, gw)


def gemm_scalar(a: Packed, b: Packed):
    if a.shape[1] != b.shape[1]:
        raise ValueError("GEMM reduction dimensions differ")
    return _ext().gemm(a.data, a.scales, a.global_scale,
                       b.data, b.scales, b.global_scale)


def _blocked_scales(scales):
    """cuBLAS 128-row by 4-group scale tile, interleaved as 32x16."""
    rows, cols = scales.shape
    row_tiles, col_tiles = (rows + 127) // 128, (cols + 3) // 4
    padded = torch.zeros((row_tiles * 128, col_tiles * 4),
                         dtype=scales.dtype, device=scales.device)
    padded[:rows, :cols] = scales
    tiles = padded.view(row_tiles, 128, col_tiles, 4).permute(0, 2, 1, 3)
    return tiles.reshape(-1, 4, 32, 4).transpose(1, 2).reshape(-1, 32, 16).flatten()


def _pad_native(packed, rows, k):
    kpad = (k + 63) // 64 * 64
    rowpad = (rows + 15) // 16 * 16
    return (F.pad(packed.data, (0, (kpad - k)//2, 0, rowpad - rows)),
            F.pad(packed.scales, (0, (kpad - k)//16, 0, rowpad - rows)))


def _pad_cutlass(packed, rows, k):
    kpad = (k + 255) // 256 * 256
    rowpad = (rows + 127) // 128 * 128
    return (F.pad(packed.data, (0, (kpad-k)//2, 0, rowpad-rows)),
            F.pad(packed.scales, (0, (kpad-k)//16, 0, rowpad-rows)))


def _apply_global_scales_inplace_bf16(out: torch.Tensor, ga: torch.Tensor, gb: torch.Tensor) -> torch.Tensor:
    """Apply FP32 global scales to BF16 CUTLASS output in a single 128-bit vectorized pass."""
    if out.is_contiguous() and out.ndim == 2 and (out.shape[1] % 8 == 0):
        return _ext().apply_scales_bf16_inplace(out, ga.contiguous(), gb.contiguous())
    ga_1d = ga.numel() > 1
    gb_1d = gb.numel() > 1
    if not ga_1d and not gb_1d:
        out.mul_((ga * gb).to(torch.bfloat16))
    elif ga_1d and not gb_1d:
        out.mul_((ga.reshape(-1, 1) * gb).to(torch.bfloat16))
    elif not ga_1d and gb_1d:
        out.mul_((gb.reshape(1, -1) * ga).to(torch.bfloat16))
    else:
        out.mul_(ga.reshape(-1, 1).to(torch.bfloat16))
        out.mul_(gb.reshape(1, -1).to(torch.bfloat16))
    return out


def gemm_both_prepared(
    a: PreparedPacked,
    b: PreparedPacked,
    *,
    out_dtype=torch.bfloat16,
    apply_scales: bool = True,
) -> torch.Tensor:
    """SM100 CUTLASS NVFP4 GEMM on two pre-prepared operands (zero operand re-layout)."""
    if a.logical_shape[1] != b.logical_shape[1]:
        raise ValueError("GEMM reduction dimensions differ")
    m = a.logical_shape[0]
    n = b.logical_shape[0]
    mp, kp = a.padded_shape
    np = b.padded_shape[0]
    if out_dtype == torch.bfloat16:
        result = _cutlass_ext().run_bf16(a.data, a.blocked_scales, b.data, b.blocked_scales, mp, np, kp)
        if m != mp or n != np:
            result = result[:m, :n].contiguous()
        if apply_scales:
            return _apply_global_scales_inplace_bf16(result, a.global_scale, b.global_scale)
        return result
    result, _ = _cutlass_ext().run(a.data, a.blocked_scales, b.data, b.blocked_scales, mp, np, kp)
    result = result[:m, :n]
    if not apply_scales:
        return result
    ga = a.global_scale.reshape(-1, 1) if a.global_scale.numel() > 1 else a.global_scale
    gb = b.global_scale.reshape(1, -1) if b.global_scale.numel() > 1 else b.global_scale
    return result * ga * gb


def gemm_cutlass(a: Packed, b: Packed, *, out_dtype=torch.float32):
    """SM100 CUTLASS 3.x CollectiveBuilder block-scaled E2M1 GEMM."""
    if a.shape[1] != b.shape[1]:
        raise ValueError("GEMM reduction dimensions differ")
    m, k = a.shape
    n = b.shape[0]
    if _native_operand_layout:
        ap, sa = prepare_cutlass_operand(a)
        bp, sb = prepare_cutlass_operand(b)
    else:
        ap, asp = _pad_cutlass(a, m, k)
        bp, bsp = _pad_cutlass(b, n, k)
        sa = _blocked_scales(asp.view(torch.float8_e4m3fn)).view(torch.uint8)
        sb = _blocked_scales(bsp.view(torch.float8_e4m3fn)).view(torch.uint8)
    mp, kp, np = ap.shape[0], ap.shape[1]*2, bp.shape[0]
    if out_dtype == torch.bfloat16:
        result = _cutlass_ext().run_bf16(ap, sa, bp, sb, mp, np, kp)[:m, :n]
        return _apply_global_scales_inplace_bf16(result, a.global_scale, b.global_scale)
    result, workspace = _cutlass_ext().run(ap, sa, bp, sb, mp, np, kp)
    ga = a.global_scale.reshape(-1, 1) if a.global_scale.numel()>1 else a.global_scale
    gb = b.global_scale.reshape(1, -1) if b.global_scale.numel()>1 else b.global_scale
    return result[:m, :n] * ga * gb


def gemm_prepared(a: Packed, b: PreparedPacked, *, out_dtype=torch.bfloat16):
    """SM100 CUTLASS NVFP4 GEMM against a pre-packed static weight (zero weight re-layout)."""
    if a.shape[1] != b.logical_shape[1]:
        raise ValueError("GEMM reduction dimensions differ")
    m, k = a.shape
    n = b.logical_shape[0]
    ap, sa = prepare_cutlass_operand(a)
    mp, kp = ap.shape[0], ap.shape[1] * 2
    np = b.padded_shape[0]
    if out_dtype == torch.bfloat16:
        result = _cutlass_ext().run_bf16(ap, sa, b.data, b.blocked_scales, mp, np, kp)[:m, :n]
        return _apply_global_scales_inplace_bf16(result, a.global_scale, b.global_scale)
    result, _ = _cutlass_ext().run(ap, sa, b.data, b.blocked_scales, mp, np, kp)
    ga = a.global_scale.reshape(-1, 1) if a.global_scale.numel() > 1 else a.global_scale
    gb = b.global_scale.reshape(1, -1) if b.global_scale.numel() > 1 else b.global_scale
    return result[:m, :n] * ga * gb


def gemm_both_prepared_evt(a: PreparedPacked, b: PreparedPacked) -> torch.Tensor:
    """SM100 CUTLASS EVT GEMM fusing rowwise ga * scalar gb inside the epilogue (zero post-op pass)."""
    if a.logical_shape[1] != b.logical_shape[1]:
        raise ValueError("GEMM reduction dimensions differ")
    m = a.logical_shape[0]
    n = b.logical_shape[0]
    mp, kp = a.padded_shape
    np = b.padded_shape[0]
    if b.global_scale.numel() == 1 and a.global_scale.numel() == mp:
        ga_eff = (a.global_scale * b.global_scale).contiguous()
        out = _cutlass_evt_ext().run_bf16_rowscale_evt(
            a.data, a.blocked_scales, b.data, b.blocked_scales, ga_eff, mp, np, kp
        )
        return out[:m, :n] if (m != mp or n != np) else out
    return gemm_both_prepared(a, b, out_dtype=torch.bfloat16, apply_scales=True)


def gemm_cublas(a: Packed, b: Packed):
    """Diagnostic B200 E2M1 GEMM used for CUTLASS parity tests."""
    if a.shape[1] != b.shape[1]:
        raise ValueError("GEMM reduction dimensions differ")
    if not hasattr(torch, "float4_e2m1fn_x2") or torch.cuda.get_device_capability(a.data.device)[0] < 10:
        raise RuntimeError("Native NVFP4 GEMM requires Blackwell and PyTorch float4_e2m1fn_x2")
    m, k = a.shape
    n = b.shape[0]
    ad, asc = _pad_native(a, m, k)
    bd, bsc = _pad_native(b, n, k)
    sa = _blocked_scales(asc.view(torch.float8_e4m3fn))
    sb = _blocked_scales(bsc.view(torch.float8_e4m3fn))
    result = torch._scaled_mm(ad.view(torch.float4_e2m1fn_x2),
                              bd.T.view(torch.float4_e2m1fn_x2),
                              sa, sb, out_dtype=torch.float32)
    ga = a.global_scale.reshape(-1, 1) if a.global_scale.numel()>1 else a.global_scale
    gb = b.global_scale.reshape(1, -1) if b.global_scale.numel()>1 else b.global_scale
    return result[:m, :n] * ga * gb


def gemm(a: Packed, b: Packed, *, out_dtype=torch.float32):
    """Active SM100 CUTLASS 3.x NVFP4 CollectiveBuilder GEMM."""
    return gemm_cutlass(a, b, out_dtype=out_dtype)


def rht(x, seed):
    _require_matrix(x)
    if x.shape[1] % 128:
        raise ValueError("RHT dimension must be divisible by 128")
    x_in = x.contiguous() if x.dtype == torch.bfloat16 else x.float().contiguous()
    return _ext().rht(x_in, int(seed))


def rht_eden_dense(x, *, transpose=False, rotation_seed=0, rounding_seed=1):
    if not x.is_cuda or x.ndim != 2 or not x.is_floating_point():
        raise ValueError("RHT-EDEN requires a CUDA floating-point matrix")
    tensors = _fused_ext().from_dense(x.float().contiguous(), bool(transpose),
                                      int(rotation_seed), int(rounding_seed))
    return Packed(*tensors)


def requantize_transpose(packed: Packed, *, rotation_seed=0, rounding_seed=1):
    """Dequantize/transpose/RHT/MS-EDEN in shared memory and registers."""
    tensors = _fused_ext().from_packed_transpose(
        packed.data, packed.scales, packed.global_scale,
        int(rotation_seed), int(rounding_seed))
    return Packed(*tensors)


def fused_backward_requant_gemm(gradient: Packed, saved: Packed, *,
                                rotation_seed=0, rounding_seed=1):
    """Fuse packed transpose/RHT/requantization with its GEMM consumer.

    The exact post-RHT global scale is computed by a separate maximum
    prepass. The fused CUDA launch never materializes the requantized
    operand in global memory.
    """
    if gradient.shape[1] != (saved.shape[0] + 127) // 128 * 128:
        raise ValueError("gradient reduction does not match padded saved rows")
    global_scale = _fused_ext().packed_transpose_global(
        saved.data, saved.scales, saved.global_scale, int(rotation_seed))
    return _backward_fused_ext().run(
        gradient.data, gradient.scales, gradient.global_scale,
        saved.data, saved.scales, saved.global_scale, global_scale,
        int(rotation_seed), int(rounding_seed))


def _rotated_pair(grad, packed, seed, *, transpose_grad=False):
    common = grad.shape[0] if transpose_grad else grad.shape[1]
    if common != packed.shape[0]:
        raise ValueError("paired RHT operands need a common reduction axis")
    return (rht_eden_dense(grad, transpose=transpose_grad,
                           rotation_seed=seed, rounding_seed=seed + 1),
            requantize_transpose(packed, rotation_seed=seed,
                                 rounding_seed=seed + 2))


class _RecipeLinearFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, seed):
        if x.shape[-1] != weight.shape[1]:
            raise ValueError("linear input/weight mismatch")
        shape = x.shape
        xf = x.reshape(-1, shape[-1])
        # Use independent Philox streams for the two operands, and fresh
        # streams at each call. A fixed stream would freeze scale-rounding
        # errors across optimizer steps.
        call_seed = _call_seed(seed)
        qx = quantize(xf, eden=True, seed=call_seed, rowwise=_causal_runtime)
        qw = quantize(weight, eden=True, seed=call_seed + 1)
        y = gemm(qx, qw).to(x.dtype).reshape(*shape[:-1], weight.shape[0])
        ctx.save_for_backward(qx.data, qx.scales, qx.global_scale,
                              qw.data, qw.scales, qw.global_scale)
        ctx.seed = call_seed + 2
        ctx.x_shape = shape
        ctx.weight_shape = weight.shape
        ctx.x_dtype = x.dtype
        ctx.w_dtype = weight.dtype
        return y + bias if bias is not None else y

    @staticmethod
    def backward(ctx, grad_output):
        xd, xs, xg, wd, ws, wg = ctx.saved_tensors
        qx, qw = Packed(xd, xs, xg), Packed(wd, ws, wg)
        g = grad_output.reshape(-1, ctx.weight_shape[0]).float().contiguous()
        dx = dw = db = None
        if ctx.needs_input_grad[0]:
            # dX = (G H_N) (W.T H_N). The weight starts from the forward
            # packed representation, then transposes and requantizes.
            qg, qwt = _rotated_pair(g, qw, ctx.seed)
            dx = gemm(qg, qwt).to(ctx.x_dtype).reshape(ctx.x_shape)
        if ctx.needs_input_grad[1]:
            # dW = (G.T H_M) (X.T H_M). Both operands share the same signs.
            qgt, qxt = _rotated_pair(g, qx, ctx.seed + 17, transpose_grad=True)
            dw_fp32 = gemm(qgt, qxt)
            if os.environ.get("FIDEL_NVFP4_DEBUG_GRADIENTS") == "1":
                maximum = float(dw_fp32.abs().max())
                if not bool(torch.isfinite(dw_fp32).all()) or maximum > 1e10:
                    import json
                    def _summary(tensor):
                        values = tensor.float()
                        finite = torch.isfinite(values)
                        return {"shape": list(tensor.shape),
                                "nonfinite": int((~finite).sum()),
                                "finite_max_abs": float(values[finite].abs().max())
                                if bool(finite.any()) else None}
                    print("RECIPE_NONFINITE_DW " + json.dumps({
                        "x_shape": list(ctx.x_shape),
                        "weight_shape": list(ctx.weight_shape),
                        "seed": ctx.seed,
                        "upstream": _summary(g),
                        "rotated_gradient_scales": _summary(qgt.scales),
                        "rotated_activation_scales": _summary(qxt.scales),
                        "rotated_gradient_global": _summary(qgt.global_scale),
                        "rotated_activation_global": _summary(qxt.global_scale),
                        "dw": _summary(dw_fp32),
                        "dw_max_abs": maximum}), flush=True)
            dw = dw_fp32.to(ctx.w_dtype)
        if ctx.needs_input_grad[2]:
            db = g.sum(0).to(grad_output.dtype)
        return dx, dw, db, None


class _FusedLinearFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, seed):
        if x.shape[-1] != weight.shape[1]:
            raise ValueError("linear input/weight mismatch")
        shape = x.shape
        xf = x.reshape(-1, shape[-1])
        call_seed = (int(seed) + next(_rounding_sequence) * 0x9e3779b9) & ((1 << 62) - 1)
        ctx.tensorcore = _tensorcore_dispatch
        if ctx.tensorcore:
            from .backends.tensorcore_forward_quant_gemm import fused_tensorcore_forward
            forward_gemm = fused_tensorcore_forward
        else:
            forward_gemm = fused_forward_quant_gemm
        y, qx, qw = forward_gemm(
            xf, weight, seed_x=call_seed, seed_w=call_seed+1)
        ctx.save_for_backward(qx.data, qx.scales, qx.global_scale,
                              qw.data, qw.scales, qw.global_scale)
        ctx.seed = call_seed+2
        ctx.x_shape = shape
        ctx.weight_shape = weight.shape
        ctx.x_dtype = x.dtype
        ctx.w_dtype = weight.dtype
        y = y.to(x.dtype).reshape(*shape[:-1], weight.shape[0])
        return y+bias if bias is not None else y

    @staticmethod
    def backward(ctx, grad_output):
        if ctx.tensorcore:
            from .backends.tensorcore_backward_requant_gemm import fused_tensorcore_backward_requant
            backward_gemm = fused_tensorcore_backward_requant
        else:
            backward_gemm = fused_backward_requant_gemm
        xd,xs,xg,wd,ws,wg = ctx.saved_tensors
        qx,qw = Packed(xd,xs,xg),Packed(wd,ws,wg)
        g=grad_output.reshape(-1,ctx.weight_shape[0]).float().contiguous()
        dx=dw=db=None
        if ctx.needs_input_grad[0]:
            qg=rht_eden_dense(g,rotation_seed=ctx.seed,rounding_seed=ctx.seed+1)
            dx=backward_gemm(
                qg,qw,rotation_seed=ctx.seed,rounding_seed=ctx.seed+2)
            dx=dx.to(ctx.x_dtype).reshape(ctx.x_shape)
        if ctx.needs_input_grad[1]:
            qgt=rht_eden_dense(g,transpose=True,rotation_seed=ctx.seed+17,
                                rounding_seed=ctx.seed+18)
            dw=backward_gemm(
                qgt,qx,rotation_seed=ctx.seed+17,rounding_seed=ctx.seed+19)
            dw=dw.to(ctx.w_dtype)
        if ctx.needs_input_grad[2]:
            db=g.sum(0).to(grad_output.dtype)
        return dx,dw,db,None


def linear(x, weight, bias=None, *, seed=0):
    if _causal_runtime and (_fused_dispatch or _tensorcore_dispatch):
        raise RuntimeError("Causal row-global contract requires separate quantization plus CUTLASS GEMM")
    return (_FusedLinearFunction if _fused_dispatch or _tensorcore_dispatch
            else _RecipeLinearFunction).apply(
        x, weight, bias, seed)


class _NVFP4HighPrecisionBwdFunction(torch.autograd.Function):
    """Per-token NVFP4 forward (SM100 PTX fast quant + BF16 epilogue) + high-precision BF16 backward."""

    @staticmethod
    def forward(ctx, x, weight, bias, seed, rowwise, eden):
        if x.shape[-1] != weight.shape[1]:
            raise ValueError("linear input/weight mismatch")
        shape = x.shape
        xf = x.reshape(-1, shape[-1])
        out_dtype = torch.bfloat16 if x.dtype == torch.bfloat16 else torch.float32
        if rowwise and not eden and x.dtype == torch.bfloat16 and weight.dtype == torch.bfloat16:
            _, qx_prep = quantize_fast_prepared(xf, want_scales=False)
            _, qw_prep = quantize_fast_prepared(weight, want_scales=False)
            y = gemm_both_prepared(qx_prep, qw_prep, out_dtype=out_dtype, apply_scales=True)
        else:
            call_seed = _call_seed(seed)
            qx = quantize(xf, eden=eden, seed=call_seed, rowwise=rowwise)
            qw = quantize(weight, eden=eden, seed=call_seed + 1, rowwise=False)
            y = gemm_cutlass(qx, qw, out_dtype=out_dtype)
        if y.dtype != x.dtype:
            y = y.to(x.dtype)
        y = y.reshape(*shape[:-1], weight.shape[0])
        ctx.save_for_backward(x, weight)
        ctx.has_bias = bias is not None
        return y + bias if bias is not None else y

    @staticmethod
    def backward(ctx, grad_output):
        x, weight = ctx.saved_tensors
        g = grad_output.reshape(-1, weight.shape[0])
        xf = x.reshape(-1, weight.shape[1])
        dx = dw = db = None
        if ctx.needs_input_grad[0]:
            w_bwd = weight if weight.dtype == g.dtype else weight.to(g.dtype)
            dx = (g @ w_bwd).reshape(x.shape).to(x.dtype)
        if ctx.needs_input_grad[1]:
            x_bwd = xf if xf.dtype == g.dtype else xf.to(g.dtype)
            dw = (g.T @ x_bwd).to(weight.dtype)
        if ctx.has_bias and ctx.needs_input_grad[2]:
            db = g.sum(0)
        return dx, dw, db, None, None, None


class _NVFP4DequantizedBwdFunction(torch.autograd.Function):
    """Per-token NVFP4 forward (SM100 PTX fast quant + BF16 epilogue) + dequantized-NVFP4 BF16 backward.

    Saves only compact packed NVFP4 activations & weights, then dequantizes them
    sequentially into BF16 during backward so the backward operator matches the
    exact quantized forward operator (mitigating high-precision backward spikes).
    """

    @staticmethod
    def forward(ctx, x, weight, bias, seed, rowwise, eden):
        if x.shape[-1] != weight.shape[1]:
            raise ValueError("linear input/weight mismatch")
        shape = x.shape
        xf = x.reshape(-1, shape[-1])
        out_dtype = torch.bfloat16 if x.dtype == torch.bfloat16 else torch.float32
        if rowwise and not eden and x.dtype == torch.bfloat16 and weight.dtype == torch.bfloat16:
            qx, qx_prep = quantize_fast_prepared(xf, want_scales=True)
            qw, qw_prep = quantize_fast_prepared(weight, want_scales=True)
            y = gemm_both_prepared(qx_prep, qw_prep, out_dtype=out_dtype, apply_scales=True)
        else:
            call_seed = _call_seed(seed)
            qx = quantize(xf, eden=eden, seed=call_seed, rowwise=rowwise)
            qw = quantize(weight, eden=eden, seed=call_seed + 1, rowwise=False)
            y = gemm_cutlass(qx, qw, out_dtype=out_dtype)
        if y.dtype != x.dtype:
            y = y.to(x.dtype)
        y = y.reshape(*shape[:-1], weight.shape[0])
        ctx.save_for_backward(qx.data, qx.scales, qx.global_scale,
                              qw.data, qw.scales, qw.global_scale)
        ctx.x_shape = shape
        ctx.x_dtype = x.dtype
        ctx.w_dtype = weight.dtype
        ctx.has_bias = bias is not None
        return y + bias if bias is not None else y

    @staticmethod
    def backward(ctx, grad_output):
        xd, xs, xg, wd, ws, wg = ctx.saved_tensors
        g = grad_output.reshape(-1, wd.shape[0])
        deq_dtype = torch.bfloat16 if g.dtype == torch.bfloat16 else torch.float32
        dx = dw = db = None
        if ctx.needs_input_grad[0]:
            w_deq = Packed(wd, ws, wg).dequantize(dtype=deq_dtype)
            dx = (g @ w_deq).reshape(ctx.x_shape).to(ctx.x_dtype)
            del w_deq
        if ctx.needs_input_grad[1]:
            x_deq = Packed(xd, xs, xg).dequantize(dtype=deq_dtype)
            dw = (g.T @ x_deq).to(ctx.w_dtype)
            del x_deq
        if ctx.has_bias and ctx.needs_input_grad[2]:
            db = g.sum(0)
        return dx, dw, db, None, None, None


def nvfp4_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    mode: str = "default",
    seed: int = 0,
    rowwise: bool = True,
    eden: bool = False,
) -> torch.Tensor:
    """Unified NVFP4 linear supporting default (NVFP4 bwd), high_precision, and dequantized modes."""
    if mode == "default":
        prev = _causal_runtime
        if rowwise != prev:
            set_causal_runtime(rowwise)
        try:
            return linear(x, weight, bias, seed=seed)
        finally:
            if rowwise != prev:
                set_causal_runtime(prev)
    if mode == "high_precision":
        return _NVFP4HighPrecisionBwdFunction.apply(x, weight, bias, seed, bool(rowwise), bool(eden))
    if mode == "dequantized":
        return _NVFP4DequantizedBwdFunction.apply(x, weight, bias, seed, bool(rowwise), bool(eden))
    raise ValueError(f"Unknown NVFP4 linear mode: {mode!r} (expected 'default', 'high_precision', or 'dequantized')")


class StaticNVFP4Linear(nn.Module):
    """Inference / RL rollout linear layer with pre-packed static NVFP4 weights."""

    def __init__(self, prepared: PreparedPacked, bias: torch.Tensor | None = None, *, rowwise: bool = True):
        super().__init__()
        self.prepared = prepared
        self.rowwise = bool(rowwise)
        if bias is not None:
            self.register_buffer("bias", bias)
        else:
            self.bias = None

    @classmethod
    def from_dense(cls, weight: torch.Tensor, bias: torch.Tensor | None = None, *, rowwise: bool = True, rowwise_weight: bool = False, seed: int = 0):
        return cls(prepare_static_weight(weight, eden=False, seed=seed, rowwise=rowwise_weight), bias=bias, rowwise=rowwise)

    @classmethod
    def from_checkpoint(
        cls,
        weight_uint8: torch.Tensor,
        weight_scale_uint8: torch.Tensor,
        weight_scale_2: torch.Tensor,
        bias: torch.Tensor | None = None,
        *,
        rowwise: bool = True,
    ):
        return cls(
            prepare_from_nvfp4_checkpoint(weight_uint8, weight_scale_uint8, weight_scale_2),
            bias=bias,
            rowwise=rowwise,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        xf = x.reshape(-1, shape[-1])
        out_dtype = torch.bfloat16 if x.dtype == torch.bfloat16 else torch.float32
        if self.rowwise and x.dtype == torch.bfloat16:
            _, qx_prep = quantize_fast_prepared(xf, want_scales=False)
            y = gemm_both_prepared_evt(qx_prep, self.prepared)
        else:
            qx = quantize(xf, eden=False, seed=0, rowwise=self.rowwise)
            y = gemm_prepared(qx, self.prepared, out_dtype=out_dtype)
        y = y.reshape(*shape[:-1], self.prepared.logical_shape[0])
        return y + self.bias if self.bias is not None else y


class _BlockwiseCrossEntropy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, target, block_size):
        if hidden.ndim != 2 or target.numel() != hidden.shape[0]:
            raise ValueError("expected flattened hidden states and targets")
        n, vocab = hidden.shape[0], weight.shape[0]
        target = target.reshape(-1)
        valid = target != -100
        max_logit = torch.full((n,), -torch.inf, device=hidden.device)
        sum_exp = torch.zeros(n, device=hidden.device)
        target_logit = torch.zeros(n, device=hidden.device)
        for start in range(0, vocab, block_size):
            stop = min(start + block_size, vocab)
            logits = linear(hidden, weight[start:stop], seed=start).float()
            block_max = logits.max(-1).values
            new_max = torch.maximum(max_logit, block_max)
            sum_exp = sum_exp * torch.exp(max_logit - new_max).nan_to_num(nan=0) + \
                      torch.exp(logits - new_max[:, None]).sum(-1)
            max_logit = new_max
            in_block = (target >= start) & (target < stop)
            index = (target - start).clamp(0, stop - start - 1)
            selected = logits.gather(1, index[:, None]).squeeze(1)
            target_logit = torch.where(in_block, selected, target_logit)
        lse = max_logit + sum_exp.log()
        losses = torch.where(valid, lse - target_logit, 0)
        ctx.save_for_backward(hidden, weight, target, lse)
        ctx.block_size = block_size
        ctx.mark_non_differentiable(losses)
        return losses.sum() / valid.sum().clamp_min(1), losses

    @staticmethod
    def backward(ctx, grad_loss, _grad_losses):
        hidden, weight, target, lse = ctx.saved_tensors
        valid = target != -100
        scale = grad_loss / valid.sum().clamp_min(1)
        grad_hidden = torch.zeros_like(hidden)
        grad_weight = torch.zeros_like(weight)
        for start in range(0, weight.shape[0], ctx.block_size):
            stop = min(start + ctx.block_size, weight.shape[0])
            with torch.enable_grad():
                h = hidden.detach().requires_grad_(True)
                w = weight[start:stop].detach().requires_grad_(True)
                logits = linear(h, w, seed=start).float()
                probs = torch.exp(logits.detach() - lse[:, None])
                in_block = (target >= start) & (target < stop)
                index = (target - start).clamp(0, stop - start - 1)
                probs.scatter_add_(1, index[:, None], -in_block.to(probs.dtype)[:, None])
                probs = torch.where(valid[:, None], probs, 0) * scale
                dh, dw = torch.autograd.grad(logits, (h, w), probs)
            grad_hidden += dh
            grad_weight[start:stop] = dw
        return grad_hidden, grad_weight, None, None


def blockwise_cross_entropy(hidden, weight, targets, *, block_size=2048):
    return _BlockwiseCrossEntropy.apply(hidden, weight, targets, block_size)


class RecipeLinear(nn.Linear):
    """Drop-in nn.Linear with FP32 master weights and packed activation stash."""
    def __init__(self, in_features, out_features, bias=True, *, seed=0, device=None):
        if in_features % 16:
            raise ValueError("in_features must be divisible by 16")
        super().__init__(in_features, out_features, bias=bias, device=device, dtype=torch.float32)
        self.seed = seed

    def forward(self, x):
        if _causal_runtime:
            return stable_native_linear(x, self.weight, self.bias, seed=self.seed)
        recipe = linear(x, self.weight, self.bias, seed=self.seed)
        if _forward_blend == 1.0:
            return recipe
        with torch.no_grad():
            reference = F.linear(x, self.weight, self.bias)
        return blend_reference(reference, recipe)


def install_recipe_linears(model, *, seed=0):
    """Replace ordinary linear modules, keeping parameter objects and names.

    Call before optimizer construction. Custom native MoE matrices are not
    ordinary nn.Linear modules and require their own integration.
    """
    replaced = []
    def walk(parent, prefix=""):
        for name, child in list(parent.named_children()):
            path = f"{prefix}.{name}" if prefix else name
            if isinstance(child, nn.Linear) and not isinstance(child, RecipeLinear):
                if child.in_features % 16:
                    continue
                new = RecipeLinear(child.in_features, child.out_features,
                                   child.bias is not None, seed=seed + len(replaced),
                                   device=child.weight.device)
                new.weight = child.weight
                new.bias = child.bias
                setattr(parent, name, new)
                replaced.append(path)
            else:
                walk(child, path)
    walk(model)
    return replaced
