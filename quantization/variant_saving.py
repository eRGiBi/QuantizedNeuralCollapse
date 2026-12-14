"""Save every quantization variant of a trained model after training.

Writes into one directory:
    original.pt                 full-precision trained weights
    simple_8bit.pt              simple fake-quant QAT parametrization
    simple_16bit.pt
    awq_4bit.pt                 AWQ-calibrated fake quant
    awq_8bit.pt
    gptq_4bit_g128.pt           GPTQ variants (shared calibration Hessians)
    gptq_4bit_gperchannel.pt
    gptq_8bit_g128.pt
    gptq_8bit_gperchannel.pt

Variants are generated from the full-precision master weights: any weight
parametrization / input hooks from QAT training are stripped on the copy
used here, so each variant requantizes from the same starting point.
"""

import copy
from pathlib import Path

import torch
import torch.nn as nn
from torch.nn.utils import parametrize

from quantization.awq import apply_awq
from quantization.gptq import apply_gptq_from_hessians, collect_hessians
from quantization.q_controller import apply_quantization_config

GPTQ_VARIANTS = [(4, 128), (4, -1), (8, 128), (8, -1)]


def _strip_quantization(model):
    """Remove weight parametrizations and quantization input hooks in place."""
    for module in model.modules():
        if parametrize.is_parametrized(module, "weight"):
            parametrize.remove_parametrizations(module, "weight")
        if isinstance(module, (nn.Linear, nn.Conv1d, nn.Conv2d, nn.Conv3d)):
            module._forward_pre_hooks.clear()
    return model


def _save(model, path):
    torch.save(model.state_dict(), path)
    print(f"Saved model variant to {path}")
    return path


def save_all_quantization_variants(
    model, calibration_loader, config, out_dir, extract_input=None, hessians=None
):
    """Save original + simple/AWQ/GPTQ variants of ``model`` under ``out_dir``.

    ``hessians`` may carry pre-collected GPTQ Hessians (keyed by layer name)
    to avoid recalibration; otherwise they are collected from ``model``.
    Returns the list of saved paths.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    base = _strip_quantization(copy.deepcopy(model))
    paths = [_save(base, out_dir / "original.pt")]

    for bits in (8, 16):
        variant = copy.deepcopy(base)
        apply_quantization_config(
            variant,
            {**config, "quantization_method": "simple", "quantization_bits": bits},
        )
        paths.append(_save(variant, out_dir / f"simple_{bits}bit.pt"))

    for bits in (4, 8):
        variant = copy.deepcopy(base)
        apply_awq(
            variant,
            calibration_loader,
            {**config, "quantization_bits": bits},
            extract_input=extract_input,
        )
        paths.append(_save(variant, out_dir / f"awq_{bits}bit.pt"))

    if hessians is None:
        hessians = collect_hessians(base, calibration_loader, config, extract_input)
    act_order = bool(config.get("gptq_act_order", True))
    for bits, group_size in GPTQ_VARIANTS:
        variant = copy.deepcopy(base)
        apply_gptq_from_hessians(variant, hessians, bits, group_size, act_order)
        suffix = "perchannel" if group_size == -1 else str(group_size)
        paths.append(_save(variant, out_dir / f"gptq_{bits}bit_g{suffix}.pt"))

    return paths
