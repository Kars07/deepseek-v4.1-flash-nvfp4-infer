"""GPU utilization, memory table, and roofline telemetry helpers for B200 runs."""
from __future__ import annotations

import json
import statistics
import threading
import time
from dataclasses import dataclass, field, asdict
from typing import Any, Callable, Dict, List, Optional

import torch

# NVIDIA B200 SXM reference peaks (single GPU)
B200_HBM_BW_GBS = 8000.0        # ~8.0 TB/s HBM3e
B200_BF16_TFLOPS = 2250.0       # ~2.25 PFLOP/s dense BF16
B200_FP8_TFLOPS = 4500.0        # ~4.5 PFLOP/s dense FP8
B200_FP4_TFLOPS = 9000.0        # ~9.0 PFLOP/s dense NVFP4


@dataclass
class GPUSample:
    timestamp: float
    gpu_index: int
    gpu_util_pct: float
    mem_ctrl_util_pct: float
    mem_used_mib: float
    mem_total_mib: float
    power_w: float
    sm_clock_mhz: float
    mem_clock_mhz: float
    temp_c: float


class NVMLMonitor:
    """Background per-GPU hardware telemetry sampler across 1..N B200s."""

    def __init__(self, interval_s: float = 0.1):
        self.interval_s = interval_s
        self.samples: List[GPUSample] = []
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._nvml = None
        self._handles: List[Any] = []

    def __enter__(self) -> "NVMLMonitor":
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.stop()

    def start(self) -> None:
        try:
            import pynvml
            pynvml.nvmlInit()
            self._nvml = pynvml
            count = pynvml.nvmlDeviceGetCount()
            self._handles = [pynvml.nvmlDeviceGetHandleByIndex(i) for i in range(count)]
        except Exception as exc:
            print(f"[telemetry] NVML unavailable ({exc}); hardware sampling disabled.", flush=True)
            self._nvml = None
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        nvml = self._nvml
        while not self._stop.is_set():
            now = time.perf_counter()
            for idx, handle in enumerate(self._handles):
                try:
                    util = nvml.nvmlDeviceGetUtilizationRates(handle)
                    mem = nvml.nvmlDeviceGetMemoryInfo(handle)
                    power_mw = nvml.nvmlDeviceGetPowerUsage(handle)
                    sm_clk = nvml.nvmlDeviceGetClockInfo(handle, nvml.NVML_CLOCK_SM)
                    mem_clk = nvml.nvmlDeviceGetClockInfo(handle, nvml.NVML_CLOCK_MEM)
                    temp = nvml.nvmlDeviceGetTemperature(handle, nvml.NVML_TEMPERATURE_GPU)
                    self.samples.append(
                        GPUSample(
                            timestamp=now,
                            gpu_index=idx,
                            gpu_util_pct=float(util.gpu),
                            mem_ctrl_util_pct=float(util.memory),
                            mem_used_mib=mem.used / (1024 ** 2),
                            mem_total_mib=mem.total / (1024 ** 2),
                            power_w=power_mw / 1000.0,
                            sm_clock_mhz=float(sm_clk),
                            mem_clock_mhz=float(mem_clk),
                            temp_c=float(temp),
                        )
                    )
                except Exception:
                    pass
            self._stop.wait(self.interval_s)

    def stop(self) -> None:
        if self._thread is not None:
            self._stop.set()
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._nvml is not None:
            try:
                self._nvml.nvmlShutdown()
            except Exception:
                pass
            self._nvml = None

    def summary(self) -> Dict[str, Any]:
        if not self.samples:
            return {"num_gpus": 0, "num_samples": 0, "per_gpu": {}}
        by_gpu: Dict[int, List[GPUSample]] = {}
        for s in self.samples:
            by_gpu.setdefault(s.gpu_index, []).append(s)
        per_gpu: Dict[str, Any] = {}
        for idx, rows in sorted(by_gpu.items()):
            per_gpu[f"gpu_{idx}"] = {
                "samples": len(rows),
                "gpu_util_mean_pct": round(statistics.mean(r.gpu_util_pct for r in rows), 1),
                "gpu_util_max_pct": round(max(r.gpu_util_pct for r in rows), 1),
                "mem_ctrl_util_mean_pct": round(statistics.mean(r.mem_ctrl_util_pct for r in rows), 1),
                "mem_ctrl_util_max_pct": round(max(r.mem_ctrl_util_pct for r in rows), 1),
                "hbm_peak_gib": round(max(r.mem_used_mib for r in rows) / 1024.0, 2),
                "hbm_total_gib": round(rows[0].mem_total_mib / 1024.0, 2),
                "power_mean_w": round(statistics.mean(r.power_w for r in rows), 1),
                "power_max_w": round(max(r.power_w for r in rows), 1),
                "sm_clock_mean_mhz": round(statistics.mean(r.sm_clock_mhz for r in rows), 0),
                "temp_max_c": round(max(r.temp_c for r in rows), 1),
            }
        return {
            "num_gpus": len(by_gpu),
            "num_samples": len(self.samples),
            "per_gpu": per_gpu,
        }

    def format_table(self) -> str:
        summ = self.summary()
        if not summ["per_gpu"]:
            return "[telemetry] No NVML samples collected."
        lines = [
            "GPU   | SM Util (avg/max) | MemCtrl (avg/max) | HBM Peak / Total   | Power (avg/max) | SM Clk  | Temp",
            "------+-------------------+-------------------+--------------------+-----------------+---------+-----",
        ]
        for k, v in summ["per_gpu"].items():
            lines.append(
                f"{k:<5} | {v['gpu_util_mean_pct']:5.1f}% / {v['gpu_util_max_pct']:5.1f}%   "
                f"| {v['mem_ctrl_util_mean_pct']:5.1f}% / {v['mem_ctrl_util_max_pct']:5.1f}%   "
                f"| {v['hbm_peak_gib']:6.2f} / {v['hbm_total_gib']:6.2f} GiB "
                f"| {v['power_mean_w']:5.1f} / {v['power_max_w']:5.1f} W "
                f"| {v['sm_clock_mean_mhz']:5.0f}MHz | {v['temp_max_c']:4.0f}C"
            )
        return "\n".join(lines)


@dataclass
class LinearMemoryRow:
    mode: str
    fwd_alloc: float
    bwd_alloc: float
    e2e_alloc: float
    fwd_resrv: float
    bwd_resrv: float
    e2e_resrv: float
    fwd_ms: float = 0.0
    bwd_ms: float = 0.0
    e2e_ms: float = 0.0
    fwd_tflops: float = 0.0
    bwd_tflops: float = 0.0
    e2e_tflops: float = 0.0


def measure_linear_memory_and_perf(
    mode: str,
    forward_fn: Callable[[torch.Tensor], torch.Tensor],
    x_template: torch.Tensor,
    grad_out_template: torch.Tensor,
    warmup: int = 5,
    iters: int = 20,
    zero_grad_fn: Optional[Callable[[], None]] = None,
) -> LinearMemoryRow:
    """Measure fwd/bwd/e2e peak allocated & reserved MB + CUDA event latency & TFLOP/s."""
    M, K = x_template.shape
    N = grad_out_template.shape[1]
    fwd_flops = 2.0 * M * N * K
    bwd_flops = 4.0 * M * N * K  # dX + dW

    # Warmup (populates allocator caches + compiles extensions)
    for _ in range(warmup):
        x = x_template.detach().clone().requires_grad_(True)
        if zero_grad_fn:
            zero_grad_fn()
        y = forward_fn(x)
        y.backward(grad_out_template)
        del x, y
    torch.cuda.synchronize()

    # Memory pass (isolated forward, backward, and e2e peak relative to pre-step baseline)
    torch.cuda.synchronize()
    base_alloc = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    x = x_template.detach().clone().requires_grad_(True)
    if zero_grad_fn:
        zero_grad_fn()
    torch.cuda.reset_peak_memory_stats()
    y = forward_fn(x)
    torch.cuda.synchronize()
    fwd_alloc = (torch.cuda.max_memory_allocated() - base_alloc) / (1024 ** 2)
    fwd_resrv = torch.cuda.max_memory_reserved() / (1024 ** 2)

    bwd_base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    y.backward(grad_out_template)
    torch.cuda.synchronize()
    bwd_alloc = (torch.cuda.max_memory_allocated() - base_alloc) / (1024 ** 2)
    bwd_resrv = torch.cuda.max_memory_reserved() / (1024 ** 2)
    del x, y
    torch.cuda.synchronize()

    # E2E peak across full fwd + bwd
    base_e2e = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    x = x_template.detach().clone().requires_grad_(True)
    if zero_grad_fn:
        zero_grad_fn()
    y = forward_fn(x)
    y.backward(grad_out_template)
    torch.cuda.synchronize()
    e2e_alloc = (torch.cuda.max_memory_allocated() - base_e2e) / (1024 ** 2)
    e2e_resrv = torch.cuda.max_memory_reserved() / (1024 ** 2)
    del x, y
    torch.cuda.synchronize()

    # Latency pass using CUDA events
    fwd_times: List[float] = []
    bwd_times: List[float] = []
    for _ in range(iters):
        x = x_template.detach().clone().requires_grad_(True)
        if zero_grad_fn:
            zero_grad_fn()
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e2 = torch.cuda.Event(enable_timing=True)
        e0.record()
        y = forward_fn(x)
        e1.record()
        y.backward(grad_out_template)
        e2.record()
        torch.cuda.synchronize()
        fwd_times.append(e0.elapsed_time(e1))
        bwd_times.append(e1.elapsed_time(e2))
        del x, y

    fwd_ms = statistics.median(fwd_times)
    bwd_ms = statistics.median(bwd_times)
    e2e_ms = fwd_ms + bwd_ms

    return LinearMemoryRow(
        mode=mode,
        fwd_alloc=round(fwd_alloc, 2),
        bwd_alloc=round(bwd_alloc, 2),
        e2e_alloc=round(e2e_alloc, 2),
        fwd_resrv=round(fwd_resrv, 2),
        bwd_resrv=round(bwd_resrv, 2),
        e2e_resrv=round(e2e_resrv, 2),
        fwd_ms=round(fwd_ms, 4),
        bwd_ms=round(bwd_ms, 4),
        e2e_ms=round(e2e_ms, 4),
        fwd_tflops=round((fwd_flops / (fwd_ms * 1e-3)) / 1e12, 1) if fwd_ms > 0 else 0.0,
        bwd_tflops=round((bwd_flops / (bwd_ms * 1e-3)) / 1e12, 1) if bwd_ms > 0 else 0.0,
        e2e_tflops=round(((fwd_flops + bwd_flops) / (e2e_ms * 1e-3)) / 1e12, 1) if e2e_ms > 0 else 0.0,
    )


def format_memory_table(rows: List[LinearMemoryRow], baseline_mode: str = "default") -> str:
    base = next((r for r in rows if r.mode == baseline_mode), rows[0])

    def _delta(val: float, ref: float) -> str:
        d = val - ref
        pct = (d / ref * 100.0) if ref > 0 else 0.0
        return f"{d:+.2f} ({pct:+.2f}%)"

    header = (
        f"{'mode':<18} | {'fwd_alloc':>9} | {'bwd_alloc':>9} | {'e2e_alloc':>9} | "
        f"{'fwd_resrv':>9} | {'bwd_resrv':>9} | {'e2e_resrv':>9} | "
        f"{'delta_fwd':>16} | {'delta_bwd':>16} | {'delta_e2e':>16} | "
        f"{'fwd_ms':>7} | {'bwd_ms':>7} | {'e2e_TF/s':>8}"
    )
    sep = "-" * len(header)
    lines = [header, sep]
    for r in rows:
        lines.append(
            f"{r.mode:<18} | {r.fwd_alloc:9.2f} | {r.bwd_alloc:9.2f} | {r.e2e_alloc:9.2f} | "
            f"{r.fwd_resrv:9.2f} | {r.bwd_resrv:9.2f} | {r.e2e_resrv:9.2f} | "
            f"{_delta(r.fwd_alloc, base.fwd_alloc):>16} | "
            f"{_delta(r.bwd_alloc, base.bwd_alloc):>16} | "
            f"{_delta(r.e2e_alloc, base.e2e_alloc):>16} | "
            f"{r.fwd_ms:7.3f} | {r.bwd_ms:7.3f} | {r.e2e_tflops:8.1f}"
        )
    return "\n".join(lines)


def profile_top_kernels(fn: Callable[[], None], top_k: int = 15) -> str:
    """Run a short torch.profiler trace and return top CUDA kernels by self CUDA time."""
    from torch.profiler import ProfilerActivity, profile

    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True) as prof:
        fn()
        torch.cuda.synchronize()
    return prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=top_k)
