"""GPTQ: Post-Training Quantization for Generative Pre-trained Transformers.

Layer-wise one-shot quantization (Frantar et al., 2022): for each ``nn.Linear``
layer, calibration inputs give a Hessian ``H = 2 * X X^T``; weights are then
quantized column by column, propagating each column's quantization error into
the not-yet-quantized columns via the inverse Hessian (OBS-style update), so
the layer output error ``||WX - QX||`` stays small.  Scales/zeros are
asymmetric and per row-group (``group_size`` columns, or per-channel when
``group_size=-1``); ``act_order`` optionally quantizes columns in descending
Hessian-diagonal order (salient columns first).

As with AWQ in this project, the result is fake quantization: dequantized
weights are stored in the layer and a parametrization with the GPTQ
scales/zeros reproduces them exactly in the forward pass, so the existing
analysis pipeline works unchanged on the quantized model.  Only ``nn.Linear``
layers are quantized (embeddings, convolutions, biases untouched).
"""

import copy
from pathlib import Path

import torch
import torch.nn as nn
from torch.nn.utils import parametrize

from quantization.awq import mha_out_proj_input, set_calibration_mode


def _dequantize_groups(weight, bits, scales, zeros, group_size):
    """Asymmetric per-row-group dequantization of a [out, in] weight."""
    levels = 2**bits - 1
    outputs = []
    for g in range(scales.shape[1]):
        cols = weight[:, g * group_size:(g + 1) * group_size]
        scale = scales[:, g:g + 1]
        zero = zeros[:, g:g + 1]
        q = torch.clamp(torch.round((cols - zero) / scale), 0, levels)
        outputs.append(q * scale + zero)
    return torch.cat(outputs, dim=1) if len(outputs) > 1 else outputs[0]


class _GPTQWeightQuantizer(nn.Module):
    """Reproduces GPTQ-dequantized weights from the full-precision master."""

    def __init__(self, bits, scales, zeros, group_size, perm=None, invperm=None):
        super().__init__()
        self.bits = bits
        self.group_size = group_size
        self.register_buffer("scales", scales)
        self.register_buffer("zeros", zeros)
        if perm is not None:
            self.register_buffer("perm", perm)
            self.register_buffer("invperm", invperm)
        else:
            self.perm = None
            self.invperm = None

    def forward(self, weight):
        w = weight.float()
        if self.perm is not None:
            w = w[:, self.perm]
        dequantized = _dequantize_groups(w, self.bits, self.scales, self.zeros, self.group_size)
        if self.invperm is not None:
            dequantized = dequantized[:, self.invperm]
        return weight + (dequantized.to(dtype=weight.dtype) - weight).detach()


def _gptq_quantize_weight(weight, hessian, bits, group_size, act_order=True, damp_percent=0.01):
    """Quantize one weight matrix with GPTQ error compensation.

    Returns (dequantized weight in original column order, scales, zeros,
    perm, invperm); perm/invperm are None unless act_order is enabled.
    """
    W = weight.clone().float()
    rows, columns = W.shape
    H = hessian.clone().float()

    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    W[:, dead] = 0

    damp = damp_percent * torch.mean(torch.diag(H))
    diag_idx = torch.arange(columns, device=H.device)
    H[diag_idx, diag_idx] += damp
    for attempt in range(5):
        try:
            Hinv = torch.cholesky_inverse(torch.linalg.cholesky(H))
            Hinv = torch.linalg.cholesky(Hinv, upper=True)
            break
        except RuntimeError:
            H[diag_idx, diag_idx] += damp * (10 ** attempt)
    else:
        raise RuntimeError("GPTQ: Hessian Cholesky failed despite dampening.")

    perm = invperm = None
    if act_order:
        perm = torch.argsort(torch.diag(H), descending=True)
        invperm = torch.argsort(perm)
        W = W[:, perm]
        Hinv = Hinv[perm][:, perm]

    group_size_eff = columns if group_size == -1 else group_size
    num_groups = (columns + group_size_eff - 1) // group_size_eff
    levels = 2**bits - 1
    scales = torch.zeros(rows, num_groups, device=W.device)
    zeros = torch.zeros(rows, num_groups, device=W.device)
    Q = torch.zeros_like(W)

    blocksize = 128
    for block_start in range(0, columns, blocksize):
        block_end = min(block_start + blocksize, columns)
        count = block_end - block_start
        W_block = W[:, block_start:block_end].clone()
        Q_block = torch.zeros_like(W_block)
        Err = torch.zeros_like(W_block)
        Hinv_block = Hinv[block_start:block_end, block_start:block_end]

        for i in range(count):
            col = block_start + i
            w = W_block[:, i]
            group = col // group_size_eff
            if col % group_size_eff == 0:
                group_w = W[:, col:col + group_size_eff]
                minimum = group_w.min(dim=1).values
                maximum = group_w.max(dim=1).values
                scales[:, group] = (maximum - minimum).clamp(min=1e-8) / levels
                zeros[:, group] = minimum
            scale = scales[:, group]
            zero = zeros[:, group]
            q = torch.clamp(torch.round((w - zero) / scale), 0, levels) * scale + zero
            Q_block[:, i] = q
            err = (w - q) / Hinv_block[i, i]
            if i + 1 < count:
                W_block[:, i + 1:] -= err.unsqueeze(1) * Hinv_block[i, i + 1:].unsqueeze(0)
            Err[:, i] = err

        Q[:, block_start:block_end] = Q_block
        if block_end < columns:
            W[:, block_end:] -= Err @ Hinv[block_start:block_end, block_end:]

    if act_order:
        Q = Q[:, invperm]
    return Q, scales, zeros, perm, invperm


class _HessianCollector:
    """Accumulate H += X X^T per Linear layer over calibration batches."""

    def __init__(self, model):
        self.hessians = {}
        self._handles = []
        for name, module in model.named_modules():
            if isinstance(module, nn.Linear):
                self.hessians[name] = torch.zeros(
                    module.in_features, module.in_features
                )
                self._handles.append(
                    module.register_forward_hook(self._make_hook(name))
                )
            if isinstance(module, nn.MultiheadAttention):
                # out_proj is applied via F.linear inside MHA (its module
                # hook never fires); reconstruct its input from the MHA
                # output so its Hessian is still collected.
                out_name = f"{name}.out_proj"
                self._handles.append(
                    module.register_forward_hook(self._make_mha_hook(out_name))
                )

    def _make_mha_hook(self, out_name):
        def hook(mha, _inputs, output):
            x = mha_out_proj_input(mha, output).reshape(-1, mha.out_proj.in_features)
            self.hessians[out_name] = self.hessians[out_name].to(x.device) + x.T @ x

        return hook

    def _make_hook(self, name):
        def hook(module, inputs, _output):
            if not inputs or not isinstance(inputs[0], torch.Tensor):
                return
            x = inputs[0].detach().reshape(-1, inputs[0].shape[-1]).float()
            self.hessians[name] = self.hessians[name].to(x.device) + x.T @ x

        return hook

    def close(self):
        for handle in self._handles:
            handle.remove()
        self._handles = []


def collect_hessians(model, calibration_loader, config, extract_input=None):
    """Run calibration batches and return {layer_name: Hessian} for Linears."""
    max_batches = int(config.get("gptq_calibration_batches", 16))
    if max_batches <= 0:
        raise ValueError("gptq_calibration_batches must be positive.")

    set_calibration_mode(model)
    collector = _HessianCollector(model)
    try:
        with torch.no_grad():
            for i, batch in enumerate(calibration_loader):
                if i >= max_batches:
                    break
                if extract_input is not None:
                    x = extract_input(batch)
                elif isinstance(batch, (tuple, list)):
                    x = batch[0]
                else:
                    x = batch
                model(x.to(config["device"]))
    finally:
        collector.close()
    return collector.hessians


def apply_gptq_from_hessians(model, hessians, bits, group_size=128, act_order=True):
    """Apply GPTQ to every Linear layer with a collected Hessian, in place."""
    if bits not in (4, 8, 16):
        raise ValueError("quantization_bits must be 4, 8, or 16.")
    if group_size != -1 and group_size <= 0:
        raise ValueError("gptq_group_size must be positive or -1 (per-channel).")

    info = {}
    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear) or name not in hessians:
            continue
        Q, scales, zeros, perm, invperm = _gptq_quantize_weight(
            module.weight.detach(), hessians[name], bits, group_size, act_order
        )
        module.weight.data = Q.to(module.weight.dtype)
        if not parametrize.is_parametrized(module, "weight"):
            parametrize.register_parametrization(
                module,
                "weight",
                _GPTQWeightQuantizer(
                    bits,
                    scales,
                    zeros,
                    Q.shape[1] if group_size == -1 else group_size,
                    perm,
                    invperm,
                ),
            )
        info[name] = {"bits": bits, "group_size": group_size, "act_order": act_order}
        print(f"GPTQ {name}: bits={bits} group_size={group_size} act_order={act_order}")

    model._gptq_info = info
    return model


def apply_gptq(model, calibration_loader, config, extract_input=None):
    """Collect Hessians on calibration data and GPTQ-quantize the model."""
    bits = config.get("quantization_bits") or 4
    hessians = collect_hessians(model, calibration_loader, config, extract_input)
    return apply_gptq_from_hessians(
        model,
        hessians,
        bits,
        group_size=int(config.get("gptq_group_size", 128)),
        act_order=bool(config.get("gptq_act_order", True)),
    )


def parse_gptq_variants(spec):
    """Parse e.g. '4:128,4:-1,8:128' into [(bits, group_size), ...]."""
    variants = []
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            continue
        bits_str, _, group_str = part.partition(":")
        bits, group_size = int(bits_str), int(group_str or -1)
        if bits not in (4, 8, 16):
            raise ValueError(f"GPTQ variant bits must be 4, 8, or 16: {part!r}")
        if group_size != -1 and group_size <= 0:
            raise ValueError(f"GPTQ variant group_size must be positive or -1: {part!r}")
        variants.append((bits, group_size))
    if not variants:
        raise ValueError("gptq_variants must contain at least one 'bits:group_size' pair.")
    return variants


def save_gptq_variants(pristine_model, hessians, out_dir, variants, act_order=True):
    """Save the original model and one GPTQ variant per (bits, group_size).

    ``pristine_model`` must be the unquantized model; each variant is a deep
    copy quantized with the shared calibration Hessians.  Files:
    ``original.pt`` and ``gptq_{bits}bit_g{group_size|perchannel}.pt``.
    Returns the list of saved paths.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    paths = []
    original_path = out_dir / "original.pt"
    torch.save(pristine_model.state_dict(), original_path)
    paths.append(original_path)
    print(f"Saved original model to {original_path}")

    for bits, group_size in variants:
        variant_model = copy.deepcopy(pristine_model)
        apply_gptq_from_hessians(variant_model, hessians, bits, group_size, act_order)
        suffix = "perchannel" if group_size == -1 else str(group_size)
        path = out_dir / f"gptq_{bits}bit_g{suffix}.pt"
        torch.save(variant_model.state_dict(), path)
        paths.append(path)
        print(f"Saved GPTQ variant to {path}")

    return paths
