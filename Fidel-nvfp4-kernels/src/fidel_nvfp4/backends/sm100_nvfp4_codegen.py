"""Pinned TileLang SM100 NVFP4 codegen compatibility patch.

TileLang fb5a47ae supports block-scaled TCGEN05 for MXFP8/6/4 but emits
kind::mxf8f6f4 and K32 for unpacked E2M1. NVFP4 requires the separate
kind::mxf4nvf4.block_scale.block16 instruction with a K64 atom and UE4M3
scales. This patch is intentionally narrow and must be parity-tested against
CUTLASS before use.
"""
from pathlib import Path
import os


def enable_nvfp4_tcgen05():
    # This compatibility path edits the optional TileLang installation.
    # Require explicit opt-in and an isolated environment, never a default import.
    if os.environ.get("FIDEL_NVFP4_ALLOW_TILELANG_PATCH") != "1":
        raise RuntimeError(
            "Experimental TileLang backend requires explicit opt-in: "
            "set FIDEL_NVFP4_ALLOW_TILELANG_PATCH=1 in an isolated environment. "
            "See docs/backends.md before enabling it.")
    import tilelang
    from tilelang import _ffi_api
    from tilelang.cuda.intrinsics.macro.tcgen05_macro_generator import (
        TensorCoreIntrinEmitter,
    )

    if getattr(_ffi_api, "_fidel_nvfp4_codegen", False):
        return

    # The wheel bundles the CUDA template header used for each JIT compile.
    # Patch only the FP4/1CTA specialization, leaving MXFP8/6 and other
    # TileLang kernels unchanged.
    root = Path(tilelang.__file__).parent
    matches = list(root.rglob("tcgen05mma.h"))
    if len(matches) != 1:
        raise RuntimeError(f"expected one tcgen05mma.h in pinned TileLang, found {matches}")
    header = matches[0]
    original = header.read_text()
    start_marker = "tcgen05mma_blockscaled_ss<DataType::kFloat4_e2m1fn, false>("
    start = original.index(start_marker)
    body_start = original.index("{", start)
    body_end = original.index("\n}", body_start)
    old_body = original[body_start:body_end + 2]
    expected = "tcgen05mma_blockscaled_ss<DataType::kFloat8_e4m3, false>("
    new_body = r'''{
  if (cute::elect_one_sync()) {
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        "setp.ne.b32 p, %4, 0;\n\t"
        "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 "
        "[%0], %1, %2, %3, [%5], [%6], p; \n\t"
        "}\n"
        :
        : "r"(tmem_c), "l"(desc_a), "l"(desc_b), "r"(desc_val), "r"(scalec),
          "r"(tmem_sfa), "r"(tmem_sfb));
  }
}'''
    if old_body != new_body:
        if expected not in old_body:
            raise RuntimeError("pinned TileLang FP4 delegate has changed")
        header.write_text(original[:body_start] + new_body + original[body_end + 2:])

    original_desc = _ffi_api.get_tcgen5_blockscaled_instr_desc

    def nvfp4_descriptor(*args):
        desc = int(original_desc(*args))
        # For the NVFP4 instruction E2M1 is MXF4 format 1, and UE4M3 is 0.
        desc &= ~((7 << 7) | (7 << 10) | (1 << 23))
        return desc | (1 << 7) | (1 << 10)

    _ffi_api.get_tcgen5_blockscaled_instr_desc = nvfp4_descriptor

    original_emit = TensorCoreIntrinEmitter.tcgen05mma_blockscaled

    def nvfp4_emit(self, *args, **kwargs):
        if self.a_dtype.is_float4() and self.b_dtype.is_float4():
            self.micro_size_k = 64
            self.k_dim = 64
        return original_emit(self, *args, **kwargs)

    TensorCoreIntrinEmitter.tcgen05mma_blockscaled = nvfp4_emit
    _ffi_api._fidel_nvfp4_codegen = True
