"""Fidel NVFP4 operators. CUDA extensions are compiled on first use only."""
from .runtime import (
    Packed,
    PreparedPacked,
    RecipeLinear,
    StaticNVFP4Linear,
    blockwise_cross_entropy,
    gemm,
    gemm_both_prepared,
    gemm_both_prepared_evt,
    gemm_prepared,
    gemm_scalar,
    install_recipe_linears,
    linear,
    nvfp4_linear,
    prepare_from_nvfp4_checkpoint,
    prepare_static_weight,
    quantize,
    quantize_fast_prepared,
    requantize_transpose,
    rht,
    rht_eden_dense,
    rht_quantize_fast_prepared,
    set_causal_runtime,
    set_rounding_epoch,
    stable_native_linear,
)

__version__ = "0.2.0"
__all__ = [
    "Packed", "PreparedPacked", "RecipeLinear", "StaticNVFP4Linear",
    "blockwise_cross_entropy", "gemm", "gemm_both_prepared", "gemm_both_prepared_evt",
    "gemm_prepared", "gemm_scalar",
    "install_recipe_linears", "linear", "nvfp4_linear",
    "prepare_from_nvfp4_checkpoint", "prepare_static_weight",
    "quantize", "quantize_fast_prepared", "requantize_transpose", "rht", "rht_eden_dense",
    "rht_quantize_fast_prepared",
    "set_causal_runtime", "set_rounding_epoch", "stable_native_linear",
]
