"""Inference reference for the *saved quantized operator*, not dense weights.

Decode the actual native Packed operands before a FP32 matmul. Keep micro
scales inside the reduction and global scales outside it. The legacy bridge
has a different mean-scale/BF16 epilogue and must remain a separate operator.
Native quantizers are deliberately shared: this checks GEMM/epilogue parity,
not independent correctness of EDEN, Philox, RHT or the backward estimator.
"""
from collections import Counter
from contextlib import contextmanager

import torch


REFERENCE_CONTRACT = "captured_quantized_operands_fp32_gemm_saved_epilogues_v1"
_FP4_LEVELS = (0., .5, 1., 1.5, 2., 3., 4., 6.)


def decode_e2m1(data):
    """Unpack low nibble first, including the sign bit and signed zero."""
    if data.dtype != torch.uint8 or data.ndim != 2:
        raise ValueError("Expected packed uint8 [rows, K/2]")
    codes = torch.stack((data & 15, data >> 4), dim=-1).flatten(-2).long()
    levels = torch.tensor(_FP4_LEVELS, device=data.device, dtype=torch.float32)
    values = levels[codes & 7]
    return torch.where((codes & 8) != 0, -values, values)


def decode_micro_scales(scales):
    """Decode unsigned finite E4M3FN bytes without a CUDA FP8 conversion."""
    if scales.dtype != torch.uint8 or scales.ndim != 2:
        raise ValueError("Expected raw E4M3FN uint8 [rows, K/16]")
    if bool((scales > 126).any()):
        raise ValueError("Micro scales must be nonnegative finite E4M3FN")
    exponent = (scales >> 3).int()
    fraction = (scales & 7).float()
    return torch.where(exponent == 0, fraction / 512.,
                       torch.exp2((exponent - 7).float()) * (1. + fraction / 8.))


def _global_scale(packed, *, left):
    scale = packed.global_scale
    rows = packed.data.shape[0]
    if (scale.dtype != torch.float32 or scale.device != packed.data.device
            or scale.numel() not in (1, rows)):
        raise ValueError("Expected FP32 scalar or one global scale per row on the operand device")
    if not bool(torch.isfinite(scale).all()) or not bool((scale > 0).all()):
        raise ValueError("Global scales must be positive and finite")
    if scale.numel() == 1:
        return scale.reshape(())
    return scale.reshape(-1, 1) if left else scale.reshape(1, -1)


def local_scaled_values(packed):
    """Decode codes times 16-wide micro scales, without applying globals."""
    values = decode_e2m1(packed.data)
    rows, k = values.shape
    if not rows or not k or k % 16:
        raise ValueError("Expected nonempty rows and K divisible by 16")
    if packed.scales.device != packed.data.device or packed.scales.shape != (rows, k // 16):
        raise ValueError("Packed scale layout does not match [rows, K/16]")
    scales = decode_micro_scales(packed.scales)
    return (values.reshape(rows, k // 16, 16) * scales.unsqueeze(-1)).reshape(rows, k)


@contextmanager
def fp32_matmul_precision():
    """Avoid TF32 and autocast; restore process math settings even on failure."""
    previous_tf32 = torch.backends.cuda.matmul.allow_tf32
    previous_precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        with torch.autocast("cpu", enabled=False), torch.autocast("cuda", enabled=False):
            yield
    finally:
        torch.set_float32_matmul_precision(previous_precision)
        torch.backends.cuda.matmul.allow_tf32 = previous_tf32


def packed_gemm_reference(a, b):
    """A @ B.T on the native quantized operands with the CUTLASS epilogue.

    E2M1 times E4M3 is exactly representable in FP32. FP32 reduction order
    can differ from tensor cores, so output parity is tolerance based. Global
    multiplication order is (FP32 GEMM * A global) * B global, as in runtime.
    Logical inputs have no CUTLASS padding/swizzle; zero padding is immaterial.
    """
    av, bv = local_scaled_values(a), local_scaled_values(b)
    if av.shape[1] != bv.shape[1] or av.device != bv.device:
        raise ValueError("GEMM reduction dimensions or operand devices differ")
    ga, gb = _global_scale(a, left=True), _global_scale(b, left=False)
    with fp32_matmul_precision():
        return ((av @ bv.T) * ga) * gb


def legacy_gemm_reference(qx, sx, qw, sw, *, activation_dtype):
    """Preserve the checkpoint's mean scales and separate BF16 round points.

    Inputs are the *captured native* unpacked codes and BF16 group scales.
    Do not substitute a per-group dequantized matmul here. Non-BF16 native
    activations finish in FP32, even if the incoming dtype is FP16.
    """
    if qx.ndim != 2 or qw.ndim != 2 or qx.shape[1] != qw.shape[1] or qx.shape[1] % 16:
        raise ValueError("Legacy GEMM expects [M,K], [N,K], K divisible by 16")
    for values, scales in ((qx, sx), (qw, sw)):
        if (values.dtype != torch.bfloat16 or scales.dtype != torch.bfloat16
                or scales.shape != (values.shape[0], values.shape[1] // 16)
                or scales.device != values.device):
            raise ValueError("Expected native BF16 codes and BF16 [rows,K/16] scales")
        if not bool(torch.isfinite(values).all()) or not bool(torch.isfinite(scales).all()):
            raise ValueError("Nonfinite legacy operand")
    if qx.device != qw.device:
        raise ValueError("Legacy operands must share a device")
    with fp32_matmul_precision():
        dot = (qx.float() @ qw.float().T).to(torch.bfloat16)
        ax, aw = sx.mean(1, keepdim=True), sw.mean(1, keepdim=True)
        if activation_dtype == torch.bfloat16:
            return (dot * ax) * aw.T
        return (dot.float() * ax.float()) * aw.T.float()


def difference_metrics(reference, actual):
    """Small, JSON-safe comparison; never store full model tensors in logs."""
    if reference.shape != actual.shape:
        raise ValueError("Comparison shapes differ")
    r, a = reference.detach().float(), actual.detach().float()
    finite = bool(torch.isfinite(r).all() and torch.isfinite(a).all())
    if not finite:
        return dict(finite=False)
    error = a - r
    rms = float(error.square().mean().sqrt())
    norm = float(r.square().mean().sqrt())
    return dict(finite=True, max_abs=float(error.abs().max()), rms=rms,
                relative_rms=rms / max(norm, 1e-30), exact=bool(torch.equal(reference, actual)))


@contextmanager
def matched_projection_reference(*, audit_native=False, rtol=2e-4, atol=2e-4):
    """Evaluation-only replacement at GEMM boundaries, preserving all producers.

    Use within torch.no_grad(), with the causal separate-launch runtime. The
    existing orchestration controls seeds, row padding, dtype casts, biases
    and blend. RHT/EDEN/Philox and training functions are not replaced. With
    audit_native=True, compute both consumers on identical operands and fail
    on a discrepancy. Legacy audit reruns its deterministic native quantizer.
    Process-global patch: use in a single inference worker, never concurrently
    with training or another reference context.
    """
    from . import runtime
    if torch.is_grad_enabled():
        raise RuntimeError("The matched reference is inference only; enter torch.no_grad() first")
    if not runtime.causal_runtime() or runtime._fused_dispatch or runtime._tensorcore_dispatch:
        raise RuntimeError("The matched reference requires the causal separate-launch runtime")
    if getattr(runtime.gemm, "_matched_projection_reference", False):
        raise RuntimeError("Nested matched projection contexts are unsupported")
    original_gemm, original_bridge = runtime.gemm, runtime.checkpoint_bridge_linear
    report = dict(contract=REFERENCE_CONTRACT, audit_native=audit_native,
                  shared_native_quantizers=True, independent_quantizer_validation=False,
                  bit_exact_tensorcore_parity_claimed=False, counts=Counter(), worst={})

    def guard():
        if torch.is_grad_enabled():
            raise RuntimeError("Reference calls cannot be used for training")

    def audit(kind, ref, native):
        metrics = difference_metrics(ref, native)
        if not metrics['finite']:
            raise FloatingPointError("Nonfinite " + kind + " comparison")
        prior = report['worst'].get(kind)
        if prior is None or metrics['max_abs'] > prior['max_abs']:
            report['worst'][kind] = metrics
        report['counts'][kind + '_native_audits'] += 1
        torch.testing.assert_close(ref, native, rtol=rtol, atol=atol, check_dtype=True)

    def matched_gemm(a, b):
        guard()
        report['counts']['recipe_gemms'] += 1
        value = packed_gemm_reference(a, b)
        if audit_native:
            audit('recipe', value, original_gemm(a, b))
        return value

    def matched_bridge(x, weight, bias=None):
        guard()
        report['counts']['legacy_gemms'] += 1
        rows = x.reshape(-1, x.shape[-1]).float().contiguous()
        qx, sx = runtime._bridge_ext().quantize(rows)
        qw, sw = runtime._bridge_ext().quantize(weight.float().contiguous())
        value = legacy_gemm_reference(qx, sx, qw, sw, activation_dtype=x.dtype)
        value = value.reshape(*x.shape[:-1], weight.shape[0])
        if bias is not None:
            value = value + bias.to(value.dtype)
        if audit_native:
            audit('legacy', value, original_bridge(x, weight, bias))
        return value

    matched_gemm._matched_projection_reference = True
    runtime.gemm, runtime.checkpoint_bridge_linear = matched_gemm, matched_bridge
    try:
        with fp32_matmul_precision():
            yield report
    finally:
        runtime.gemm, runtime.checkpoint_bridge_linear = original_gemm, original_bridge


def compare_causal_logits(model, probes, *, epoch=0, rtol=1e-3, atol=2e-3,
                         require_recipe=True, require_legacy=True):
    """Fixed-prefix native/reference gate; no independent generation or optimizer.

    Each probe is {name, input_ids: tensor, prompt_length: int}. The caller
    uses the same frozen checkpoint, native full-prefix model.logits dispatch,
    tokenizer and token IDs. Reuse one epoch for each paired call. Only a
    complete passing report supports a full-model parity statement on these
    tested prefixes. It does not establish behavioral quality or backward parity.
    """
    from . import runtime
    if not probes:
        raise ValueError("At least one fixed-prefix probe is required")
    previous_epoch = runtime.rounding_epoch()
    versions = {name: p._version for name, p in model.named_parameters()}
    report = dict(contract=REFERENCE_CONTRACT, status='running', probes=[],
                  recipe_blend=runtime.forward_blend(), epoch=epoch,
                  logit_tolerances=dict(rtol=rtol, atol=atol), counts=Counter(),
                  shared_native_quantizers=True, backward_parity_tested=False)
    try:
        with torch.no_grad(), fp32_matmul_precision():
            for probe in probes:
                runtime.set_rounding_epoch(epoch)
                native = model.logits(probe['input_ids'], probe['prompt_length']).detach().float().clone()
                runtime.set_rounding_epoch(epoch)
                with matched_projection_reference(audit_native=True) as audit:
                    reference = model.logits(probe['input_ids'], probe['prompt_length']).detach().float()
                metrics = difference_metrics(reference, native)
                if not metrics['finite']:
                    raise FloatingPointError("Nonfinite logits")
                top = reference.argmax(-1) == native.argmax(-1)
                report['probes'].append(dict(name=probe['name'], **metrics,
                    top_token_agreement_fraction=float(top.float().mean()),
                    projection_audit=audit))
                report['counts'].update(audit['counts'])
                torch.testing.assert_close(reference, native, rtol=rtol, atol=atol)
            if require_recipe and not report['counts']['recipe_gemms']:
                raise RuntimeError("No recipe GEMM was exercised")
            if require_legacy and not report['counts']['legacy_gemms']:
                raise RuntimeError("No legacy GEMM was exercised")
        report['status'] = 'passed'
    except (AssertionError, RuntimeError, FloatingPointError) as error:
        report.update(status='failed', error_type=type(error).__name__, error=str(error))
    finally:
        runtime.set_rounding_epoch(previous_epoch)
        report['parameter_versions_unchanged'] = versions == {
            name: p._version for name, p in model.named_parameters()}
        if not report['parameter_versions_unchanged']:
            report.update(status='failed', error='An inference call modified model parameters')
    return report
