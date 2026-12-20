from itertools import count

import pytest
import torch

from fidel_nvfp4 import runtime


@pytest.fixture(autouse=True)
def native_gpu_environment(request):
    """CPU tests never compile kernels; GPU tests require the exact target."""
    if request.node.get_closest_marker("gpu") is None:
        yield
        return
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0):
        pytest.skip("Requires NVIDIA SM100 (B200/GB200); CPU tests remain available")
    names = ("_causal_runtime", "_forward_blend", "_fused_dispatch", "_tensorcore_dispatch",
             "_rounding_epoch", "_rounding_sequence", "_native_operand_layout")
    previous = {name: getattr(runtime, name) for name in names}
    precision = torch.get_float32_matmul_precision()
    tf32 = torch.backends.cuda.matmul.allow_tf32
    runtime.set_causal_runtime(False)
    runtime.set_forward_blend(1.0)
    runtime.set_fused_dispatch(False)
    runtime.set_tensorcore_dispatch(False)
    runtime.set_rounding_epoch(0)
    runtime._rounding_sequence = count()
    try:
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            yield
    finally:
        for name, value in previous.items():
            setattr(runtime, name, value)
        torch.set_float32_matmul_precision(precision)
        torch.backends.cuda.matmul.allow_tf32 = tf32
