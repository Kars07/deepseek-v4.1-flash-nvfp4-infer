import torch
import pytest

from fidel_nvfp4.runtime import (
    Packed, RecipeLinear, gemm, gemm_scalar, linear, quantize, rht,
    rht_eden_dense, requantize_transpose,
)


def check():
    assert torch.cuda.is_available()
    torch.manual_seed(13)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    device = "cuda"
    properties = torch.cuda.get_device_properties(0)
    assert properties.major >= 10, properties.name
    x = torch.randn(9, 128, device=device, dtype=torch.float32)
    w = torch.randn(7, 128, device=device, dtype=torch.float32)
    x[:, :16] *= .1
    x[:, 64:80] *= 10
    for eden in (False, True):
        q = quantize(x, eden=eden, seed=91)
        assert q.data.shape == (9, 64) and q.scales.shape == (9, 8)
        reconstructed = q.dequantize()
        assert torch.isfinite(reconstructed).all()
        assert (reconstructed - x).square().mean() < x.square().mean() * .12
        q2 = quantize(x, eden=eden, seed=91)
        assert torch.equal(q.data, q2.data) and torch.equal(q.scales, q2.scales)
        if eden:
            chosen = q.scales.view(torch.float8_e4m3fn).float() * q.global_scale
            peak = x.reshape(9, -1, 16).abs().amax(-1)
            assert torch.all(6 * chosen >= peak * (1 - 1e-6))
    qa, qb = quantize(x), quantize(w)
    actual = gemm(qa, qb)
    expected = qa.dequantize() @ qb.dequantize().T
    torch.testing.assert_close(actual, expected, atol=2e-4, rtol=2e-4)
    torch.testing.assert_close(actual, gemm_scalar(qa, qb), atol=2e-4, rtol=2e-4)
    assert torch.isfinite(actual).all()
    big_a = quantize(torch.randn(128, 128, device=device))
    big_b = quantize(torch.randn(128, 128, device=device))
    big_actual = gemm(big_a, big_b)
    big_expected = big_a.dequantize() @ big_b.dequantize().T
    big_scalar = gemm_scalar(big_a, big_b)
    native_rms_relative = (big_actual - big_scalar).square().mean().sqrt() / big_scalar.square().mean().sqrt()
    print({"native_scalar_max_abs": (big_actual-big_scalar).abs().max().item(),
           "native_scalar_rms_relative": native_rms_relative.item(),
           "scalar_float_max_abs": (big_scalar-big_expected).abs().max().item()}, flush=True)
    assert native_rms_relative < .001

    rotated_x, rotated_w = rht(x, 42), rht(w, 42)
    torch.testing.assert_close(rotated_x @ rotated_w.T, x @ w.T, atol=8e-4, rtol=8e-4)
    fused = rht_eden_dense(x, rotation_seed=42, rounding_seed=101)
    assert fused.shape == x.shape
    assert torch.isfinite(fused.dequantize()).all()
    dense_scale = fused.scales.view(torch.float8_e4m3fn).float() * fused.global_scale
    assert torch.all(6 * dense_scale >= rotated_x.reshape(9, -1, 16).abs().amax(-1) * (1 - 1e-5))
    requant = requantize_transpose(qa, rotation_seed=42, rounding_seed=102)
    assert requant.shape == (128, 128)
    reference_transpose = torch.nn.functional.pad(qa.dequantize().T.contiguous(), (0, 119))
    transformed_transpose = rht(reference_transpose, 42)
    from fidel_nvfp4.runtime import _fused_ext
    debug = _fused_ext().debug_packed_transform(qa.data, qa.scales, qa.global_scale, 42)
    raw, staged = debug[:,:128], debug[:,128:]
    torch.testing.assert_close(staged.abs(), reference_transpose.abs(), atol=0, rtol=0)
    torch.testing.assert_close(raw, transformed_transpose, atol=2e-5, rtol=2e-5)
    assert (requant.dequantize() - transformed_transpose).square().mean() < transformed_transpose.square().mean() * .25

    # Three RHT panels force both TMA stages to be reused, including the
    # phase flip on stage 0 and the partial source tail in panel 2.
    wide = quantize(torch.randn(257, 256, device=device), eden=True, seed=1024)
    wide_reference = torch.nn.functional.pad(wide.dequantize().T.contiguous(), (0, 127))
    wide_expected = rht(wide_reference, 73)
    wide_debug = _fused_ext().debug_packed_transform(wide.data, wide.scales,
                                                      wide.global_scale, 73)
    wide_raw, wide_staged = wide_debug[:, :384], wide_debug[:, 384:]
    torch.testing.assert_close(wide_staged.abs(), wide_reference.abs(), atol=0, rtol=0)
    torch.testing.assert_close(wide_raw, wide_expected, atol=5e-5, rtol=2e-5)
    wide_requant = requantize_transpose(wide, rotation_seed=73, rounding_seed=2024)
    wide_again = requantize_transpose(wide, rotation_seed=73, rounding_seed=2024)
    assert torch.equal(wide_requant.data, wide_again.data)
    assert torch.equal(wide_requant.scales, wide_again.scales)
    packed_scale = (wide_requant.scales.view(torch.float8_e4m3fn).float()
                    * wide_requant.global_scale)
    assert torch.all(6 * packed_scale >= wide_expected.reshape(256, -1, 16).abs().amax(-1)
                     * (1 - 1e-5))
    wide_mse = (wide_requant.dequantize()-wide_expected).square().mean()
    assert wide_mse < wide_expected.square().mean() * .25
    # EDEN's corrected scale is rounded with a fresh Philox stream. Verify
    # its projection expectation on the same TMA/MMA path used in backward.
    packed_projection = torch.stack([
        (wide_raw * requantize_transpose(wide, rotation_seed=73,
                                         rounding_seed=4000+seed).dequantize()).sum()
        for seed in range(64)
    ]).mean()
    packed_projection_error = ((packed_projection-wide_raw.square().sum()).abs()
                               / wide_raw.square().sum())
    assert packed_projection_error < .02
    # Philox scale and value rounding must reproduce the group projection
    # in expectation. Test with distinct seeds for both rounding stages.
    true_projection = x.square().sum()
    samples = []
    for seed in range(128):
        sample = rht_eden_dense(x, rotation_seed=42, rounding_seed=1000 + seed)
        samples.append((rotated_x * sample.dequantize()).sum())
    mean_projection = torch.stack(samples).mean()
    assert ((mean_projection - true_projection).abs() / true_projection) < .02
    forward_samples = []
    for seed in range(128):
        sample = quantize(x, eden=True, seed=2000 + seed)
        forward_samples.append((x * sample.dequantize()).sum())
    forward_projection = torch.stack(forward_samples).mean()
    forward_projection_error = ((forward_projection - true_projection).abs() / true_projection)
    assert forward_projection_error < .02
    zeros = torch.zeros(2, 128, device=device)
    torch.testing.assert_close(quantize(zeros, eden=True).dequantize(), zeros)

    weight = torch.nn.Parameter(torch.randn(32, 128, device=device))
    inp = torch.randn(4, 128, device=device, requires_grad=True)
    out = linear(inp, weight, seed=7)
    assert out.shape == (4, 32) and torch.isfinite(out).all()
    out.square().mean().backward()
    assert torch.isfinite(inp.grad).all() and torch.isfinite(weight.grad).all()
    assert inp.grad.abs().sum() > 0 and weight.grad.abs().sum() > 0
    before = weight.detach().clone()
    layer = RecipeLinear(128, 32, device=device)
    assert layer(inp.detach()).shape == (4, 32)
    print({"gpu": properties.name, "sm": properties.major,
           "gemm_max_abs_error": (actual - expected).abs().max().item(),
           "rht_max_abs_error": ((rotated_x @ rotated_w.T) - x @ w.T).abs().max().item(),
           "eden_projection_relative_error": ((mean_projection - true_projection).abs() / true_projection).item(),
           "forward_eden_projection_relative_error": forward_projection_error.item(),
           "packed_requant_projection_relative_error": packed_projection_error.item(),
           "packed_requant_relative_mse": (wide_mse/wide_expected.square().mean()).item(),
           "forward_mse": (out.detach() - inp.detach() @ before.T).square().mean().item(),
           "passed": True}, flush=True)


@pytest.mark.gpu
def test_recipe_end_to_end():
    check()
