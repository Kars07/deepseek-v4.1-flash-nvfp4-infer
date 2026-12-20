"""Local native parity for opt-in fused implementations."""
import pytest
import torch

from fidel_nvfp4 import runtime

pytestmark = pytest.mark.gpu


@pytest.mark.parametrize("rows,outputs", [(16, 32), (129, 137)])
def test_cuda_fused_forward_preserves_quantized_operands(rows, outputs):
    torch.manual_seed(101)
    x = torch.randn(rows, 256, device="cuda")
    w = torch.randn(outputs, 256, device="cuda")
    expected_x = runtime.quantize(x, eden=True, seed=71)
    expected_w = runtime.quantize(w, eden=True, seed=73)
    actual, qx, qw = runtime.fused_forward_quant_gemm(x, w, seed_x=71, seed_w=73)
    for left, right in ((qx, expected_x), (qw, expected_w)):
        assert torch.equal(left.data, right.data)
        assert torch.equal(left.scales, right.scales)
        assert torch.equal(left.global_scale, right.global_scale)
    torch.testing.assert_close(actual, runtime.gemm(expected_x, expected_w),
                               rtol=3e-4, atol=3e-4)


def test_cuda_fused_backward_matches_saved_operand_requantization():
    torch.manual_seed(107)
    saved = runtime.quantize(torch.randn(129, 256, device="cuda"), eden=True, seed=79)
    gradient = runtime.quantize(torch.randn(137, 256, device="cuda"), eden=True, seed=83)
    staged = runtime.requantize_transpose(saved, rotation_seed=89, rounding_seed=97)
    actual = runtime.fused_backward_requant_gemm(gradient, saved,
                                                rotation_seed=89, rounding_seed=97)
    torch.testing.assert_close(actual, runtime.gemm(gradient, staged), rtol=3e-4, atol=3e-4)


@pytest.mark.experimental
def test_tilelang_forward_and_backward_against_cutlass():
    # The compatibility patch is opt-in even when the dependency is installed.
    from fidel_nvfp4.backends.tensorcore_packed_gemm import gemm_packed_tensorcore
    from fidel_nvfp4.backends.tensorcore_forward_quant_gemm import fused_tensorcore_forward
    from fidel_nvfp4.backends.tensorcore_backward_requant_gemm import fused_tensorcore_backward_requant

    torch.manual_seed(211)
    x = torch.randn(129, 256, device="cuda")
    w = torch.randn(137, 256, device="cuda")
    a, b = runtime.quantize(x, eden=True, seed=71), runtime.quantize(w, eden=True, seed=73)
    expected = runtime.gemm(a, b)
    torch.testing.assert_close(gemm_packed_tensorcore(a, b), expected, rtol=3e-4, atol=3e-4)
    actual, qa, qb = fused_tensorcore_forward(x, w, seed_x=71, seed_w=73)
    assert torch.equal(qa.data, a.data) and torch.equal(qa.scales, a.scales)
    assert torch.equal(qb.data, b.data) and torch.equal(qb.scales, b.scales)
    torch.testing.assert_close(actual, expected, rtol=3e-4, atol=3e-4)
    gradient = runtime.quantize(torch.randn(137, 256, device="cuda"), eden=True, seed=83)
    staged = runtime.requantize_transpose(a, rotation_seed=89, rounding_seed=97)
    actual_backward = fused_tensorcore_backward_requant(gradient, a,
                                                        rotation_seed=89, rounding_seed=97)
    torch.testing.assert_close(actual_backward, runtime.gemm(gradient, staged), rtol=3e-4, atol=3e-4)
