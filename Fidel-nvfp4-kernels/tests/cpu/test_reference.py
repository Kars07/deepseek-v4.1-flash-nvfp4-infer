"""CPU checks of decoding, epilogues and unchanged native orchestration.

Synthetic producers below exercise dispatch; they do not validate CUDA
quantization. Actual B200 parity is in test_quantized_projection_cuda.py.
"""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from fidel_nvfp4.reference import (
    compare_causal_logits, decode_e2m1, decode_micro_scales, legacy_gemm_reference,
    matched_projection_reference, packed_gemm_reference,
)
from fidel_nvfp4 import runtime


def operand(data, scales, global_scale):
    return runtime.Packed(torch.tensor(data, dtype=torch.uint8),
                          torch.tensor(scales, dtype=torch.uint8),
                          torch.tensor(global_scale, dtype=torch.float32))


def numpy_oracle(a, b):
    """Independent FP64 group-dot formula with scalar/per-row globals."""
    def unpack(p):
        raw = p.data.cpu().numpy()
        codes = np.empty((raw.shape[0], raw.shape[1] * 2), dtype=np.uint8)
        codes[:, 0::2], codes[:, 1::2] = raw & 15, raw >> 4
        levels = np.array([0., .5, 1., 1.5, 2., 3., 4., 6.])
        values = levels[codes & 7] * np.where(codes & 8, -1., 1.)
        byte = p.scales.cpu().numpy().astype(np.int32)
        e, m = byte // 8, byte % 8
        scale = np.where(e == 0, m / 512., (1. + m / 8.) * 2. ** (e - 7))
        return values.reshape(values.shape[0], -1, 16), scale
    av, sa = unpack(a)
    bv, sb = unpack(b)
    out = np.zeros((av.shape[0], bv.shape[0]))
    for group in range(av.shape[1]):
        dot = av[:, group] @ bv[:, group].T
        out += dot * sa[:, group, None] * sb[None, :, group]
    # Match the actual FP32 store and two separate global multiplications.
    out = torch.tensor(out, dtype=torch.float32)
    ga = a.global_scale.reshape(-1, 1) if a.global_scale.numel() > 1 else a.global_scale
    gb = b.global_scale.reshape(1, -1) if b.global_scale.numel() > 1 else b.global_scale
    return (out * ga) * gb


def test_every_fp4_code_and_nibble_order():
    raw = torch.tensor([[i | ((15 - i) << 4) for i in range(16)]], dtype=torch.uint8)
    levels = [0., .5, 1., 1.5, 2., 3., 4., 6.]
    codes = [c for i in range(16) for c in (i, 15 - i)]
    expected = torch.tensor([[levels[c & 7] * (-1 if c & 8 else 1) for c in codes]])
    actual = decode_e2m1(raw)
    assert torch.equal(actual, expected)
    assert torch.equal(torch.signbit(actual), torch.signbit(expected))


def test_every_finite_positive_fp8_scale_against_torch():
    raw = torch.arange(127, dtype=torch.uint8).reshape(1, -1)
    assert torch.equal(decode_micro_scales(raw), raw.view(torch.float8_e4m3fn).float())
    assert decode_micro_scales(raw)[0, 1] == 1 / 512
    assert decode_micro_scales(raw)[0, 126] == 448


@pytest.mark.parametrize('bad', [127, 128, 255])
def test_reject_invalid_scale_bytes(bad):
    with pytest.raises(ValueError, match='finite'):
        decode_micro_scales(torch.tensor([[bad]], dtype=torch.uint8))


@pytest.mark.parametrize('row_globals', [False, True])
def test_group_scales_global_broadcast_and_weight_transpose(row_globals):
    a = operand([[0x31] * 8 + [0xD2] * 8, [0xE4] * 8 + [0x17] * 8],
                [[56, 64], [48, 72]], [.3, 1.7] if row_globals else .7)
    b = operand([[0x26] * 8 + [0x3C] * 8, [0x51] * 16, [0x92] * 16],
                [[40, 72], [64, 48], [80, 32]], [1.1, .2, 2.3] if row_globals else .9)
    assert torch.equal(packed_gemm_reference(a, b), numpy_oracle(a, b))


def test_recipe_does_not_replace_group_scales_with_means():
    a = operand([[0x22] * 16], [[56, 64]], 1.)
    b = operand([[0x22] * 16], [[64, 56]], 1.)
    actual = packed_gemm_reference(a, b)
    assert actual.item() == 64.  # 16*(1*2) + 16*(2*1)
    assert actual.item() != 32 * 1.5 * 1.5


def test_zero_padding_and_extreme_global_rounding_order():
    a = operand([[0x22] * 8], [[56]], 1e-30)
    b = operand([[0x22] * 8], [[56]], 1e30)
    actual = packed_gemm_reference(a, b)
    expected = numpy_oracle(a, b)
    assert torch.equal(actual, expected) and torch.isfinite(actual).all()
    az = runtime.Packed(torch.nn.functional.pad(a.data, (0, 8, 0, 1)),
                        torch.nn.functional.pad(a.scales, (0, 1, 0, 1)), a.global_scale)
    bz = runtime.Packed(torch.nn.functional.pad(b.data, (0, 8, 0, 2)),
                        torch.nn.functional.pad(b.scales, (0, 1, 0, 2)), b.global_scale)
    padded = packed_gemm_reference(az, bz)
    assert torch.equal(actual, padded[:1, :1])
    assert not padded[1:].count_nonzero() and not padded[:, 1:].count_nonzero()


@pytest.mark.parametrize('field,value', [
    ('scales', torch.zeros(1, 2, dtype=torch.uint8)),
    ('global_scale', torch.tensor(0., dtype=torch.float32)),
    ('global_scale', torch.tensor(float('nan'))),
    ('global_scale', torch.ones(3)),
    ('global_scale', torch.ones(1, dtype=torch.float64)),
])
def test_invalid_operand_contract(field, value):
    a = operand([[0x22] * 8], [[56]], 1.)
    bad = SimpleNamespace(**{**vars(a), field: value})
    with pytest.raises(ValueError):
        packed_gemm_reference(bad, a)


def test_legacy_mean_scaling_is_not_recipe_block_scaling():
    q = torch.ones(1, 32, dtype=torch.bfloat16)
    sx = torch.tensor([[1., 3.]], dtype=torch.bfloat16)
    sw = torch.tensor([[4., 2.]], dtype=torch.bfloat16)
    actual = legacy_gemm_reference(q, sx, q, sw, activation_dtype=torch.bfloat16)
    assert actual.item() == 192. and actual.dtype == torch.bfloat16
    assert actual.item() != 16 * (1 * 4 + 3 * 2)


@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float32, torch.float16])
def test_legacy_native_epilogue_rounding(dtype):
    qx = torch.full((1, 256), 1.5, dtype=torch.bfloat16)
    qw = torch.full((1, 256), .5, dtype=torch.bfloat16)
    sx = torch.full((1, 16), .333984375, dtype=torch.bfloat16)
    sw = torch.full((1, 16), .52734375, dtype=torch.bfloat16)
    dot = (qx @ qw.T).to(torch.bfloat16)
    if dtype == torch.bfloat16:
        expected = (dot * sx.mean(1, keepdim=True)) * sw.mean(1, keepdim=True).T
    else:
        expected = (dot.float() * sx.mean(1, keepdim=True).float()) * sw.mean(1, keepdim=True).T.float()
    actual = legacy_gemm_reference(qx, sx, qw, sw, activation_dtype=dtype)
    assert torch.equal(actual, expected) and actual.dtype == expected.dtype


@pytest.fixture
def synthetic_runtime(monkeypatch):
    calls = []
    monkeypatch.setattr(runtime, '_causal_runtime', True)
    monkeypatch.setattr(runtime, '_fused_dispatch', False)
    monkeypatch.setattr(runtime, '_tensorcore_dispatch', False)
    monkeypatch.setattr(runtime, '_forward_blend', .25)
    monkeypatch.setattr(runtime, '_rounding_epoch', 9)
    def quantize(x, *, eden=False, seed=0, rowwise=False):
        calls.append((tuple(x.shape), eden, seed, rowwise))
        # Synthetic quantizer, deliberately non-dense and seed dependent.
        codes = x.abs().floor().long().clamp(0, 7)
        codes = codes | ((x < 0).long() << 3)
        data = (codes[:, ::2] | (codes[:, 1::2] << 4)).to(torch.uint8)
        scales = torch.full((x.shape[0], x.shape[1] // 16), 48 + seed % 16, dtype=torch.uint8)
        peak = x.abs().amax(1) if rowwise else x.abs().amax()
        return runtime.Packed(data, scales, (peak / 8).clamp_min(.125).float())
    def bridge_quantize(x):
        values = (x.round().clamp(-4, 4) * .5).to(torch.bfloat16)
        scales = (x.reshape(x.shape[0], -1, 16).abs().amax(-1) / 6).clamp_min(.125).to(torch.bfloat16)
        return values, scales
    monkeypatch.setattr(runtime, 'quantize', quantize)
    monkeypatch.setattr(runtime, 'gemm', numpy_oracle)
    monkeypatch.setattr(runtime, '_bridge_ext', lambda: SimpleNamespace(quantize=bridge_quantize))
    return calls


@pytest.mark.parametrize('rows', [127, 128, 129, 257])
@pytest.mark.parametrize('blend', [0., .25, 1.])
@pytest.mark.parametrize('checkpoint_quantized', [False, True])
def test_same_producers_seeds_bias_tiles_and_blend(synthetic_runtime, rows, blend, checkpoint_quantized):
    runtime.set_forward_blend(blend)
    gen = torch.Generator().manual_seed(7)
    x = (torch.randn(rows, 16, generator=gen) * 2).to(torch.bfloat16)
    w = (torch.randn(4, 16, generator=gen) * 2).to(torch.bfloat16)
    bias = torch.tensor([.1, .2, .3, .4], dtype=torch.bfloat16)
    with torch.no_grad():
        native = runtime.stable_native_linear(x, w, bias, seed=35, checkpoint_quantized=checkpoint_quantized, row_offset=128)
        calls_before = list(synthetic_runtime)
        synthetic_runtime.clear()
        with matched_projection_reference(audit_native=True) as report:
            actual = runtime.stable_native_linear(x, w, bias, seed=35, checkpoint_quantized=checkpoint_quantized, row_offset=128)
    assert torch.equal(native, actual)
    assert calls_before == synthetic_runtime
    assert report['counts']['recipe_gemms'] == int(blend != 0 or not checkpoint_quantized)
    assert report['counts']['legacy_gemms'] == ((rows + 127) // 128 if blend != 1 and checkpoint_quantized else 0)


def test_context_rejects_training_and_restores_functions_on_error(synthetic_runtime):
    originals = runtime.gemm, runtime.checkpoint_bridge_linear
    with pytest.raises(RuntimeError, match='inference only'):
        with matched_projection_reference():
            pass
    with torch.no_grad(), pytest.raises(ValueError, match='planned'):
        with matched_projection_reference():
            raise ValueError('planned')
    assert (runtime.gemm, runtime.checkpoint_bridge_linear) == originals
    with torch.no_grad(), matched_projection_reference():
        with torch.enable_grad(), pytest.raises(RuntimeError, match='training'):
            runtime.gemm(None, None)
    assert (runtime.gemm, runtime.checkpoint_bridge_linear) == originals


def test_audit_detects_wrong_native_group_scaling(synthetic_runtime, monkeypatch):
    monkeypatch.setattr(runtime, 'gemm', lambda a, b: numpy_oracle(a, b) * 2)
    a = operand([[0x22] * 8], [[56]], 1.)
    with torch.no_grad(), pytest.raises(AssertionError):
        with matched_projection_reference(audit_native=True):
            runtime.gemm(a, a)


def test_logits_gate_restores_epoch_and_detects_missing_dispatch(synthetic_runtime):
    class ToyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.arange(64).reshape(4, 16).float() / 9)
        def logits(self, input_ids, prompt_length):
            x = input_ids.float().unsqueeze(-1).expand(*input_ids.shape, 16).to(torch.bfloat16)
            return runtime.stable_native_linear(x, self.weight, seed=23, checkpoint_quantized=True)
    model = ToyModel()
    probes = [dict(name='row_boundary', input_ids=torch.arange(129).reshape(1, -1), prompt_length=1)]
    result = compare_causal_logits(model, probes, epoch=37)
    assert result['status'] == 'passed' and result['parameter_versions_unchanged']
    assert result['counts']['recipe_gemms'] and result['counts']['legacy_gemms']
    assert runtime.rounding_epoch() == 9
    runtime.set_forward_blend(0.)
    result = compare_causal_logits(model, probes)
    assert result['status'] == 'failed' and 'No recipe GEMM' in result['error']
    assert runtime.rounding_epoch() == 9
