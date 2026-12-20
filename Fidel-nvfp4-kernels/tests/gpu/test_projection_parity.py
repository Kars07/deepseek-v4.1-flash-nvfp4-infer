"""Prepared B200 forward parity gates. Run only when compute is available.

These tests compile/use native kernels; importing this file does not launch
Modal. CPU orchestration tests cannot substitute for a passing result here.
"""
import pytest
import torch

from fidel_nvfp4 import runtime
from fidel_nvfp4.reference import (
    fp32_matmul_precision, matched_projection_reference, packed_gemm_reference,
)


@pytest.fixture
def b200_runtime():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10:
        pytest.skip('Native SM100 NVFP4 parity requires a Blackwell GPU')
    previous = (runtime._causal_runtime, runtime._forward_blend,
                runtime._fused_dispatch, runtime._tensorcore_dispatch, runtime._rounding_epoch)
    runtime.set_causal_runtime(True)
    runtime.set_fused_dispatch(False)
    runtime.set_tensorcore_dispatch(False)
    runtime.set_rounding_epoch(43)
    try:
        with torch.no_grad(), fp32_matmul_precision():
            yield
    finally:
        (runtime._causal_runtime, runtime._forward_blend, runtime._fused_dispatch,
         runtime._tensorcore_dispatch, runtime._rounding_epoch) = previous


@pytest.mark.parametrize('seed', [0, 17, 2**32 + 11])
def test_captured_eden_operands_match_cutlass_with_tail_padding(b200_runtime, seed):
    generator = torch.Generator(device='cuda').manual_seed(777)
    x = torch.randn(129, 272, generator=generator, device='cuda')
    w = torch.randn(7, 272, generator=generator, device='cuda')
    x[:, :16] = 0
    x[:, 32:48] *= 100
    w[:, 128:144] *= .01
    qa = runtime.quantize(x, eden=True, seed=seed, rowwise=True)
    qb = runtime.quantize(w, eden=True, seed=seed + 1)
    # The very same bytes/scales feed both GEMMs: never quantize again here.
    native = runtime.gemm(qa, qb)
    reference = packed_gemm_reference(qa, qb)
    torch.testing.assert_close(native, reference, rtol=2e-4, atol=2e-4)


@pytest.mark.parametrize('blend', [0., .25, 1.])
@pytest.mark.parametrize('rows', [129, 257])
def test_native_projection_and_exact_prefix_boundaries(b200_runtime, blend, rows):
    runtime.set_forward_blend(blend)
    generator = torch.Generator(device='cuda').manual_seed(784)
    x = torch.randn(rows, 128, generator=generator, device='cuda').to(torch.bfloat16)
    w = torch.randn(256, 128, generator=generator, device='cuda').to(torch.bfloat16)
    bias = torch.randn(256, generator=generator, device='cuda').to(torch.bfloat16)
    native = runtime.stable_native_linear(x, w, bias, seed=93, checkpoint_quantized=True)
    with matched_projection_reference(audit_native=True) as report:
        reference = runtime.stable_native_linear(x, w, bias, seed=93, checkpoint_quantized=True)
        for length in (1, 127, 128, 129):
            prefix = runtime.stable_native_linear(x[:length], w, bias,
                                                  seed=93, checkpoint_quantized=True)
            torch.testing.assert_close(prefix, reference[:length], rtol=2e-4, atol=2e-4)
    torch.testing.assert_close(native, reference, rtol=2e-4, atol=2e-4)
    assert report['counts']['recipe_gemms'] == (5 if blend else 0)
    assert bool(report['counts']['legacy_gemms']) == (blend != 1.)

pytestmark = pytest.mark.gpu
