"""Catch missing installed headers and accidental dependencies on the parent project."""
import importlib
import re
import pytest

from fidel_nvfp4 import _build


def test_all_local_cuda_includes_are_bundled():
    sources = list(_build.source_path("nvfp4_quant_gemm.cu").parent.glob("*.cu"))
    sources += list(_build.include_dir().glob("*.cuh"))
    assert len(sources) == 16
    for path in sources:
        for name in re.findall(r'^#include "([^"\n]+)"', path.read_text(), re.M):
            if "/" not in name:
                assert _build.header_path(name).is_file(), (path, name)


def test_experimental_imports_do_not_require_tilelang():
    for name in ("tensorcore_packed_gemm", "tensorcore_forward_quant_gemm",
                 "tensorcore_forward_grouped_gemm", "tensorcore_backward_requant_gemm"):
        module = importlib.import_module("fidel_nvfp4.backends." + name)
        if hasattr(module, "_producer_source"):
            assert "nvfp4" in module._producer_source().lower()


def test_tilelang_dependency_patch_requires_explicit_opt_in(monkeypatch):
    monkeypatch.delenv("FIDEL_NVFP4_ALLOW_TILELANG_PATCH", raising=False)
    from fidel_nvfp4.backends.sm100_nvfp4_codegen import enable_nvfp4_tcgen05
    with pytest.raises(RuntimeError, match="explicit opt-in"):
        enable_nvfp4_tcgen05()


def test_cutlass_path_must_contain_the_complete_required_headers(tmp_path, monkeypatch):
    monkeypatch.setenv("CUTLASS_PATH", str(tmp_path))
    with pytest.raises(RuntimeError, match="CUTLASS headers are missing"):
        _build.cutlass_include_paths()
    for name in ("include/cutlass/cutlass.h", "include/cute/tensor.hpp",
                 "tools/util/include/cutlass/util/packed_stride.hpp"):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("// fixture\n")
    assert _build.cutlass_include_paths() == [
        str((tmp_path / "include").resolve()),
        str((tmp_path / "tools/util/include").resolve()),
    ]


@pytest.mark.parametrize("name", ["../bad.cu", "absent.cu"])
def test_source_lookup_rejects_missing_or_external_files(name):
    with pytest.raises((ValueError, FileNotFoundError)):
        _build.source_path(name)


@pytest.mark.parametrize("fail", [False, True])
@pytest.mark.parametrize("previous", [None, "8.9"])
def test_build_resolves_bundled_sources_and_restores_architecture(monkeypatch, fail, previous):
    import os
    import torch
    from torch.utils import cpp_extension

    if previous is None:
        monkeypatch.delenv("TORCH_CUDA_ARCH_LIST", raising=False)
    else:
        monkeypatch.setenv("TORCH_CUDA_ARCH_LIST", previous)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (10, 0))
    monkeypatch.setattr(cpp_extension, "CUDA_HOME", "synthetic-toolkit")
    monkeypatch.setattr(_build, "cutlass_include_paths", lambda: ["synthetic-cutlass"])
    calls = []

    def fake_load(**kwargs):
        calls.append(kwargs)
        assert os.environ["TORCH_CUDA_ARCH_LIST"] == "10.0a"
        if fail:
            raise RuntimeError("synthetic compiler failure")
        return "synthetic-extension"

    monkeypatch.setattr(cpp_extension, "load", fake_load)
    if fail:
        with pytest.raises(RuntimeError, match="synthetic compiler failure"):
            _build.load_cuda("test", "cutlass_nvfp4_gemm.cu", cutlass=True)
    else:
        assert _build.load_cuda("test", "cutlass_nvfp4_gemm.cu", cutlass=True) == "synthetic-extension"
    assert len(calls) == 1
    assert calls[0]["sources"] == [str(_build.source_path("cutlass_nvfp4_gemm.cu"))]
    assert calls[0]["extra_include_paths"] == [str(_build.include_dir()), "synthetic-cutlass"]
    assert os.environ.get("TORCH_CUDA_ARCH_LIST") == previous


def test_native_builder_rejects_an_unsupported_gpu_before_compilation(monkeypatch):
    import torch
    from torch.utils import cpp_extension

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (8, 9))
    monkeypatch.setattr(cpp_extension, "load", lambda **kwargs: pytest.fail("compiler was called"))
    with pytest.raises(RuntimeError, match="target SM100"):
        _build.load_cuda("test", "nvfp4_quant_gemm.cu")
