"""Run locally on SM100 after configuring CUTLASS_PATH; no hosted compute."""
import torch

from fidel_nvfp4 import gemm, linear, quantize
from fidel_nvfp4.reference import packed_gemm_reference


def main():
    torch.manual_seed(71)
    torch.set_float32_matmul_precision("highest")
    x = torch.randn(128, 256, device="cuda", requires_grad=True)
    weight = torch.randn(128, 256, device="cuda", requires_grad=True)
    a = quantize(x.detach(), eden=True, seed=71)
    b = quantize(weight.detach(), eden=True, seed=73)
    output = gemm(a, b)
    torch.testing.assert_close(output, packed_gemm_reference(a, b), rtol=2e-4, atol=2e-4)
    linear(x, weight, seed=71).square().mean().backward()
    assert torch.isfinite(x.grad).all() and torch.isfinite(weight.grad).all()
    print({"shape": list(output.shape), "packed_reference_parity": True,
           "finite_input_and_weight_gradients": True})


if __name__ == "__main__":
    main()
