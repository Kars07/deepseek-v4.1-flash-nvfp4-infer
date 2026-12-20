"""Modal Phase 0 infrastructure for DeepSeek-V4.1-Flash-NVFP4 on B200 (profile: kars07).

Usage (always pin profile kars07):
  $env:MODAL_PROFILE = "kars07"
  modal run modal_infra/modal_setup.py --action download
  modal run modal_infra/modal_setup.py --action probe
"""
from __future__ import annotations

import os
from pathlib import Path

import modal

APP_NAME = "deepseek-v41-flash-nvfp4-lab"
VOLUME_NAME = "deepseek-v41-flash-nvfp4-cache"
MODEL_ID = "nvidia/DeepSeek-V4.1-Flash-NVFP4"
MODEL_MOUNT = "/models"
MODEL_DIR = f"{MODEL_MOUNT}/nvidia--DeepSeek-V4.1-Flash-NVFP4"
KERNEL_CACHE_DIR = f"{MODEL_MOUNT}/cache"

REPO_ROOT = Path(__file__).resolve().parent.parent
FIDEL_KERNELS_DIR = REPO_ROOT / "Fidel-nvfp4-kernels"
MODAL_INFRA_DIR = REPO_ROOT / "modal_infra"
BENCHMARKS_DIR = REPO_ROOT / "benchmarks"

app = modal.App(APP_NAME)
model_volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

# 1) Lightweight CPU image for fast 429 GB Hugging Face model download into Modal Volume
download_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("huggingface_hub>=0.27.0", "hf_transfer>=0.1.8")
    .env(
        {
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "HF_HOME": f"{MODEL_MOUNT}/hf_home",
        }
    )
)

# 2) B200 SM100 CUDA devel image for Phase 1 kernel optimization & memory/Q-quantization benchmarks
kernel_b200_image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.8.1-devel-ubuntu22.04",
        add_python="3.11",
    )
    .apt_install("git", "ninja-build", "build-essential", "cmake", "curl")
    .run_commands(
        "git clone --depth 1 --branch v4.5.0 https://github.com/NVIDIA/cutlass.git /opt/cutlass",
        "pip install --upgrade pip setuptools wheel",
        "pip install --pre torch --index-url https://download.pytorch.org/whl/cu128",
        "pip install nvidia-cudnn-frontend pynvml numpy tabulate",
    )
    .env(
        {
            "CUTLASS_PATH": "/opt/cutlass",
            "TORCH_CUDA_ARCH_LIST": "10.0a",
            "TORCH_EXTENSIONS_DIR": f"{KERNEL_CACHE_DIR}/torch_ext_cu128",
            "CUDA_HOME": "/usr/local/cuda",
            "PYTHONPATH": "/workspace:/workspace/Fidel-nvfp4-kernels/src",
        }
    )
    .add_local_dir(
        FIDEL_KERNELS_DIR,
        remote_path="/workspace/Fidel-nvfp4-kernels",
        ignore=[".git", "**/__pycache__", "*.egg-info", "build", "dist"],
    )
    .add_local_dir(
        MODAL_INFRA_DIR,
        remote_path="/workspace/modal_infra",
        ignore=["**/__pycache__"],
    )
    .add_local_dir(
        BENCHMARKS_DIR,
        remote_path="/workspace/benchmarks",
        ignore=["**/__pycache__"],
    )
)

# 3) 4x B200 vLLM + FlashInfer image for Phase 2 & Phase 3 DeepSeek-V4.1-Flash-NVFP4 rollouts & RL
vllm_b200_image = (
    modal.Image.from_registry(
        "vllm/vllm-openai:v0.31.0",
        setup_dockerfile_commands=[
            "ENTRYPOINT []",
            "RUN ln -sf $(which python3) /usr/local/bin/python || true",
        ],
    )
    .entrypoint([])
    .apt_install("git", "ninja-build")
    .run_commands(
        "git clone --depth 1 --branch v4.5.0 https://github.com/NVIDIA/cutlass.git /opt/cutlass",
        "pip install --no-cache-dir nvidia-ml-py pynvml nvidia-cudnn-frontend tabulate",
    )
    .env(
        {
            "CUTLASS_PATH": "/opt/cutlass",
            "TORCH_CUDA_ARCH_LIST": "10.0a",
            "TORCH_EXTENSIONS_DIR": f"{KERNEL_CACHE_DIR}/torch_ext_vllm",
            "FLASHINFER_WORKSPACE_BASE": f"{KERNEL_CACHE_DIR}/flashinfer",
            "HF_HOME": f"{MODEL_MOUNT}/hf_home",
            "VLLM_USE_RUST_FRONTEND": "1",
            "VLLM_ENGINE_READY_TIMEOUT_S": "3600",
            "PYTHONPATH": "/workspace:/workspace/Fidel-nvfp4-kernels/src",
        }
    )
    .add_local_dir(
        FIDEL_KERNELS_DIR,
        remote_path="/workspace/Fidel-nvfp4-kernels",
        ignore=[".git", "**/__pycache__", "*.egg-info", "build", "dist"],
    )
    .add_local_dir(
        MODAL_INFRA_DIR,
        remote_path="/workspace/modal_infra",
        ignore=["**/__pycache__"],
    )
    .add_local_dir(
        BENCHMARKS_DIR,
        remote_path="/workspace/benchmarks",
        ignore=["**/__pycache__"],
    )
)


@app.function(
    image=download_image,
    cpu=8.0,
    memory=32768,
    timeout=7200,
    volumes={MODEL_MOUNT: model_volume},
)
def download_model() -> dict:
    """Download nvidia/DeepSeek-V4.1-Flash-NVFP4 (429 GB) once into the persistent Modal Volume."""
    import time
    from huggingface_hub import snapshot_download

    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(KERNEL_CACHE_DIR, exist_ok=True)
    t0 = time.perf_counter()
    print(f"[download] Pulling {MODEL_ID} -> {MODEL_DIR} (hf_transfer=1)...", flush=True)
    local_path = snapshot_download(
        repo_id=MODEL_ID,
        local_dir=MODEL_DIR,
        max_workers=16,
    )
    elapsed = time.perf_counter() - t0
    total_bytes = 0
    file_count = 0
    for root, _, files in os.walk(local_path):
        for fname in files:
            fpath = os.path.join(root, fname)
            if not os.path.islink(fpath):
                total_bytes += os.path.getsize(fpath)
                file_count += 1
    model_volume.commit()
    gb = total_bytes / 1e9
    gbps = gb / max(elapsed, 1e-6)
    result = {
        "model_id": MODEL_ID,
        "local_path": local_path,
        "file_count": file_count,
        "total_gb": round(gb, 2),
        "elapsed_s": round(elapsed, 1),
        "avg_gb_per_s": round(gbps, 2),
    }
    print(f"[download] Done: {result}", flush=True)
    return result


@app.function(
    image=kernel_b200_image,
    gpu="B200:1",
    cpu=8.0,
    memory=65536,
    timeout=900,
    volumes={MODEL_MOUNT: model_volume},
)
def probe_kernel_env() -> dict:
    """Verify 1x B200 SM100 environment, CUDA/CUTLASS/PyTorch/cuDNN/NVML readiness."""
    import subprocess
    import torch
    from modal_infra.telemetry import NVMLMonitor

    nvcc_out = subprocess.check_output(["nvcc", "--version"], text=True).strip()
    props = torch.cuda.get_device_properties(0)
    with NVMLMonitor(interval_s=0.1) as mon:
        x = torch.randn(2048, 2048, device="cuda", dtype=torch.bfloat16)
        _ = x @ x.T
        torch.cuda.synchronize()

    cudnn_ver = None
    try:
        import cudnn
        cudnn_ver = getattr(cudnn, "__version__", "installed")
    except Exception as exc:
        cudnn_ver = f"unavailable: {exc}"

    info = {
        "device_name": props.name,
        "compute_capability": f"{props.major}.{props.minor}",
        "total_memory_gib": round(props.total_memory / (1024 ** 3), 2),
        "multi_processor_count": props.multi_processor_count,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "has_float4_e2m1fn_x2": hasattr(torch, "float4_e2m1fn_x2"),
        "cutlass_exists": os.path.isdir("/opt/cutlass/include/cutlass"),
        "cudnn_frontend": cudnn_ver,
        "nvcc": nvcc_out.splitlines()[-1] if nvcc_out else "",
        "model_dir_present": os.path.isdir(MODEL_DIR),
        "nvml_summary": mon.summary(),
    }
    print(mon.format_table(), flush=True)
    print(info, flush=True)
    return info


@app.function(
    image=kernel_b200_image,
    gpu="B200:1",
    cpu=8.0,
    memory=65536,
    timeout=1800,
    volumes={MODEL_MOUNT: model_volume},
)
def run_phase1_benchmarks() -> dict:
    """Run Phase 1 NVFP4 linear memory table + NVFP4-Q MLA attention benchmarks on 1x B200."""
    import json
    from benchmarks import bench_nvfp4_linear_memory, bench_nvfp4_q_mla

    os.makedirs(f"{KERNEL_CACHE_DIR}/torch_ext_cu128", exist_ok=True)
    os.makedirs(f"{MODEL_MOUNT}/results", exist_ok=True)

    linear_res = bench_nvfp4_linear_memory.main()
    mla_res = bench_nvfp4_q_mla.main()

    out = {"linear": linear_res, "mla_q_nvfp4": mla_res}
    with open(f"{MODEL_MOUNT}/results/phase1_b200.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    model_volume.commit()
    return out


@app.function(
    image=kernel_b200_image,
    gpu="B200:1",
    cpu=8.0,
    memory=65536,
    timeout=1800,
    volumes={MODEL_MOUNT: model_volume},
)
def run_phase1_evt_flashmla() -> dict:
    """Benchmark CUTLASS SM100 EVT + Full FlashMLA fusion on 1x B200."""
    import json
    from benchmarks import bench_evt_flashmla

    os.makedirs(f"{KERNEL_CACHE_DIR}/torch_ext_cu128", exist_ok=True)
    os.makedirs(f"{MODEL_MOUNT}/results", exist_ok=True)
    out = bench_evt_flashmla.main()
    with open(f"{MODEL_MOUNT}/results/phase1_evt_flashmla_b200.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    model_volume.commit()
    return out


@app.function(
    image=vllm_b200_image,
    cpu=2.0,
    memory=8192,
    timeout=120,
    volumes={MODEL_MOUNT: model_volume},
)
def inspect_vllm_args() -> dict:
    """Zero-GPU check of vLLM v0.31.0 max-opt flags, FLASHMLA_SPARSE_DSV41, and checkpoint config."""
    import dataclasses
    import json
    from pathlib import Path as _P
    import vllm
    from vllm.engine.arg_utils import EngineArgs

    fields = {f.name: str(f.type) for f in dataclasses.fields(EngineArgs)}
    relevant = {
        k: v for k, v in fields.items()
        if any(tok in k for tok in (
            "attention", "kv_cache", "block_size", "prefix", "compil",
            "specul", "moe", "chunked", "async", "all2all", "quant", "expert", "parallel",
        ))
    }
    cfg = json.loads((_P(MODEL_DIR) / "config.json").read_text()) if os.path.isdir(MODEL_DIR) else {}
    mtp_keys = {k: v for k, v in cfg.items() if any(t in k.lower() for t in ("mtp", "nextn", "spec", "draft", "engram", "mla", "quant"))}

    # Locate _resolve_dsv4_kv_cache_dtype or FLASHMLA_SPARSE_DSV41 rules
    vllm_root = _P(vllm.__file__).parent
    dsv4_hits = []
    for p in vllm_root.rglob("*.py"):
        try:
            txt = p.read_text(errors="ignore")
        except Exception:
            continue
        if "FLASHMLA_SPARSE_DSV41" in txt or "nvfp4_ds_mla" in txt:
            rel = str(p.relative_to(vllm_root))
            matched = [f"{i+1}: {l}" for i, l in enumerate(txt.splitlines()) if any(tok in l for tok in ("FLASHMLA_SPARSE_DSV41", "nvfp4_ds_mla", "block_size", "cudagraph", "indexer"))]
            dsv4_hits.append({"file": rel, "lines": matched[:25]})

    return {
        "vllm_version": getattr(vllm, "__version__", "unknown"),
        "relevant_engine_args": relevant,
        "checkpoint_mtp_and_arch": mtp_keys,
        "dsv4_flashmla_refs": dsv4_hits[:8],
    }


@app.function(
    image=vllm_b200_image,
    gpu="B200:4",
    cpu=32.0,
    memory=393216,  # 384 GiB host RAM for 196B Engram CPU offload + loading headroom
    timeout=1080,   # Allows ~7-8 min cold load + ~1.5 min rollout steps without cutting off at JIT warmup
    volumes={MODEL_MOUNT: model_volume},
)
def run_phase2_rollout(kv_cache_dtype: str = "fp8", max_tokens: int = 384) -> dict:
    """Run Phase 2 4x B200 vLLM + FlashInfer RL rollout steps & reward with full NVML telemetry."""
    import importlib.util
    import sys

    if "/workspace" not in sys.path:
        sys.path.insert(0, "/workspace")
    spec = importlib.util.spec_from_file_location(
        "bench_vllm_rollout_4xb200",
        "/workspace/benchmarks/bench_vllm_rollout_4xb200.py",
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    res = mod.run_vllm_rollout(
        kv_cache_dtype=kv_cache_dtype,
        max_tokens=max_tokens,
    )
    model_volume.commit()
    return res


@app.function(
    image=vllm_b200_image,
    gpu="B200:4",
    cpu=32.0,
    memory=393216,  # 384 GiB host RAM for 196B Engram CPU offload + loading headroom
    timeout=1200,
    volumes={MODEL_MOUNT: model_volume},
)
def run_phase2b_vllm_maxopt(
    preferred_backend: str = "FLASHMLA_SPARSE_DSV41",
    preferred_kv_dtype: str = "nvfp4_ds_mla",
) -> dict:
    """Run Phase 2B 4x B200 vLLM v0.31.0 max-optimized baseline (NVFP4 KV FlashMLA + concurrency sweep)."""
    import importlib.util
    import sys

    if "/workspace" not in sys.path:
        sys.path.insert(0, "/workspace")
    spec = importlib.util.spec_from_file_location(
        "bench_vllm_maxopt_4xb200",
        "/workspace/benchmarks/bench_vllm_maxopt_4xb200.py",
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    res = mod.run_vllm_maxopt(
        preferred_backend=preferred_backend,
        preferred_kv_dtype=preferred_kv_dtype,
    )
    model_volume.commit()
    return res


@app.function(
    image=kernel_b200_image,
    gpu="B200:1",
    cpu=8.0,
    memory=65536,
    timeout=720,    # Hard 12-minute budget ceiling (expected ~2 min)
    volumes={MODEL_MOUNT: model_volume},
)
def run_phase3_rl_variants(steps: int = 80) -> dict:
    """Run Phase 3 high-precision vs dequantized backward RL comparison on DeepSeek-V4.1-Flash MoE dims."""
    from benchmarks import bench_rl_variants_4xb200

    res = bench_rl_variants_4xb200.main(steps=steps)
    model_volume.commit()
    return res


@app.local_entrypoint()
def main(action: str = "probe", kv_cache_dtype: str = "fp8", steps: int = 80):
    import json

    out_dir = REPO_ROOT / "results"
    out_dir.mkdir(exist_ok=True)

    if action == "download":
        print(download_model.remote())
    elif action == "probe":
        print(probe_kernel_env.remote())
    elif action == "phase1":
        res = run_phase1_benchmarks.remote()
        out_path = out_dir / "phase1_b200.json"
        out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"Saved Phase 1 results to {out_path}")
    elif action == "phase1_evt":
        res = run_phase1_evt_flashmla.remote()
        out_path = out_dir / "phase1_evt_flashmla_b200.json"
        out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"Saved EVT + FlashMLA results to {out_path}")
    elif action == "inspect_vllm":
        print(json.dumps(inspect_vllm_args.remote(), indent=2))
    elif action == "phase2":
        res = run_phase2_rollout.remote(kv_cache_dtype=kv_cache_dtype)
        out_path = out_dir / f"phase2_vllm_4xb200_{kv_cache_dtype}.json"
        out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"Saved Phase 2 results to {out_path}")
    elif action == "phase2_maxopt":
        res = run_phase2b_vllm_maxopt.remote()
        out_path = out_dir / "phase2b_vllm_maxopt_4xb200.json"
        out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"Saved Phase 2B max-opt results to {out_path}")
    elif action == "phase3":
        res = run_phase3_rl_variants.remote(steps=steps)
        out_path = out_dir / "phase3_rl_variants.json"
        out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"Saved Phase 3 results to {out_path}")
    else:
        raise ValueError(f"Unknown action: {action}. Use 'download', 'probe', 'phase1', 'phase2', or 'phase3'.")
