"""Activation-aware Weight Quantization (AWQ).

AWQ protects salient weight channels -- those whose input activations are
large -- by scaling them up before quantization and scaling the activations
down by the same factor (an exact equivalence in full precision):

    W' = W * diag(s ** alpha),   X' = X / s ** alpha,   s_j = E[|X_j|]

After quantization the salient columns of W' occupy more of the integer
range, so they are represented more accurately.  ``alpha`` is chosen per
layer by grid search, minimizing the output MSE against the original layer
on calibration activations.

Quantization here is *fake* quantization (round/clamp with a
straight-through gradient, per-output-channel symmetric scales), matching
the rest of this project: full-precision master weights are kept, so AWQ
can be applied before training (QAT) or after it (PTQ).  Only ``nn.Linear``
and ``nn.Conv1d/2d/3d`` layers are scaled/quantized; embeddings, biases and
attention-internal projections (``nn.MultiheadAttention.in_proj_weight`` and
``out_proj``, which is applied via ``F.linear`` so hooks never fire; HF
``Conv1D``) are left untouched.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import parametrize

AWQ_LAYER_TYPES = (nn.Linear, nn.Conv1d, nn.Conv2d, nn.Conv3d)

_MAX_SAMPLE_ELEMENTS = 2_000_000
_MAX_SAMPLE_TENSORS = 4


def _per_channel_fake_quantize(weight, bits):
    """Symmetric fake quantization with one scale per output channel (dim 0)."""
    qmax = 2 ** (bits - 1) - 1
    qmin = -(2 ** (bits - 1))

    values = weight.float()
    dims = tuple(d for d in range(values.ndim) if d != 0)
    max_abs = values.detach().abs().amax(dim=dims, keepdim=True)
    scale = torch.where(max_abs > 0, max_abs / qmax, torch.ones_like(max_abs))
    quantized = torch.round(values / scale).clamp(qmin, qmax) * scale

    return weight + (quantized.to(dtype=weight.dtype) - weight).detach()


def _input_channel_dim(module):
    return -1 if isinstance(module, nn.Linear) else 1


def _weight_scale_view(scale, module):
    """Reshape a per-input-channel scale so it broadcasts over a weight."""
    if isinstance(module, nn.Linear):
        return scale.reshape(1, -1)
    return scale.reshape(1, -1, *([1] * (module.weight.ndim - 2)))


def _input_scale_view(scale, module):
    """Reshape a per-input-channel scale so it broadcasts over an input."""
    if isinstance(module, nn.Linear):
        return scale
    return scale.reshape(1, -1, *([1] * (module.weight.ndim - 2)))


class _AWQWeightQuantizer(nn.Module):
    """Weight parametrization: scale salient input channels, then fake-quantize."""

    def __init__(self, bits, weight_scale):
        super().__init__()
        self.bits = bits
        self.register_buffer("scale", weight_scale)

    def forward(self, weight):
        return _per_channel_fake_quantize(weight * self.scale, self.bits)


def _awq_input_hook(module, inputs):
    if not inputs or not isinstance(inputs[0], torch.Tensor):
        return inputs
    return (inputs[0] / module.awq_input_scale, *inputs[1:])


class _ActivationCollector:
    """Accumulate per-input-channel mean |activation| and sample inputs."""

    def __init__(self, model):
        self.stats = {}
        self._handles = []
        # MHA out_proj is applied via F.linear inside
        # F.multi_head_attention_forward, so neither its forward hook nor
        # AWQ's input-scaling pre-hook would ever fire; exclude it (like the
        # fused in_proj_weight) instead of silently mis-scaling it.
        excluded = {
            id(module.out_proj)
            for module in model.modules()
            if isinstance(module, nn.MultiheadAttention)
        }
        for name, module in model.named_modules():
            if isinstance(module, AWQ_LAYER_TYPES) and id(module) not in excluded:
                self.stats[id(module)] = {
                    "name": name,
                    "module": module,
                    "sum_abs": None,
                    "count": 0,
                    "samples": [],
                    "sample_elements": 0,
                }
                self._handles.append(
                    module.register_forward_hook(self._make_hook(id(module)))
                )

    def _make_hook(self, key):
        def hook(module, inputs, _output):
            if not inputs or not isinstance(inputs[0], torch.Tensor):
                return
            x = inputs[0].detach()
            channel_dim = _input_channel_dim(module) % x.ndim
            dims = tuple(d for d in range(x.ndim) if d != channel_dim)
            sum_abs = x.abs().sum(dim=dims).float()
            entry = self.stats[key]
            entry["sum_abs"] = (
                sum_abs if entry["sum_abs"] is None else entry["sum_abs"] + sum_abs
            )
            entry["count"] += x.numel() // x.shape[channel_dim]
            if len(entry["samples"]) < _MAX_SAMPLE_TENSORS:
                # Subsample oversized batches (e.g. 256x128) instead of
                # dropping them, so the alpha search always has samples.
                budget = _MAX_SAMPLE_ELEMENTS - entry["sample_elements"]
                if budget > 0:
                    if x.numel() <= budget:
                        entry["samples"].append(x.clone())
                        entry["sample_elements"] += x.numel()
                    else:
                        rows = max(1, budget // x.numel() * x.shape[0])
                        entry["samples"].append(x[:rows].clone())
                        entry["sample_elements"] += rows * x[0].numel()

        return hook

    def close(self):
        for handle in self._handles:
            handle.remove()
        self._handles = []


def _layer_forward(module, x, weight):
    if isinstance(module, nn.Linear):
        return F.linear(x, weight, module.bias)
    conv = {nn.Conv1d: F.conv1d, nn.Conv2d: F.conv2d, nn.Conv3d: F.conv3d}[type(module)]
    return conv(
        x,
        weight,
        module.bias,
        module.stride,
        module.padding,
        module.dilation,
        module.groups,
    )


def _normalize_activation_scale(act_scale):
    s = act_scale.float().clone()
    positive = s[s > 0]
    if positive.numel() == 0:
        return torch.ones_like(s)
    s = torch.where(s > 0, s, positive.min())
    return s / torch.sqrt(s.max() * s.min())


def _search_alpha(module, samples, act_scale, bits, alphas):
    """Pick the alpha minimizing output MSE of the scaled+quantized layer."""
    weight = module.weight.detach()
    s_norm = _normalize_activation_scale(act_scale)
    weight_view = _weight_scale_view(s_norm, module)
    input_view = _input_scale_view(s_norm, module)

    best_alpha, best_scale, best_error = 0.0, torch.ones_like(s_norm), None
    with torch.no_grad():
        references = [_layer_forward(module, x, weight) for x in samples]
        for alpha in alphas:
            t = s_norm.pow(alpha) if alpha > 0 else torch.ones_like(s_norm)
            quantized = _per_channel_fake_quantize(
                weight * _weight_scale_view(t, module), bits
            )
            error = 0.0
            for x, reference in zip(samples, references):
                output = _layer_forward(module, x / _input_scale_view(t, module), quantized)
                error += F.mse_loss(output.float(), reference.float()).item()
            if best_error is None or error < best_error:
                best_alpha, best_scale, best_error = float(alpha), t, error
    return best_alpha, best_scale


def mha_out_proj_input(mha, output):
    """Reconstruct the input to ``mha.out_proj`` from the MHA module output.

    ``F.multi_head_attention_forward`` applies ``out_proj`` via ``F.linear``
    on the weight parameter, so the ``out_proj`` module is never called and
    hooks on it never fire.  Since ``out_proj`` is square (D x D), its input
    can be recovered by solving ``output = pre @ W.T + b`` for ``pre``.
    """
    attn_output = output[0] if isinstance(output, (tuple, list)) else output
    weight = mha.out_proj.weight.detach().float()
    x = attn_output.detach().float()
    if mha.out_proj.bias is not None:
        x = x - mha.out_proj.bias.detach().float()
    flat = x.reshape(-1, x.shape[-1])
    try:
        pre = torch.linalg.solve(weight, flat.T).T
    except RuntimeError:
        pre = torch.linalg.lstsq(weight, flat.T).solution.T
    return pre.reshape(attn_output.shape)


def set_calibration_mode(model):
    """Pin Dropout/BatchNorm to eval for deterministic calibration statistics
    (running BN stats are not updated); other modules keep train mode."""
    model.train()
    for module in model.modules():
        if isinstance(
            module, (nn.Dropout, nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)
        ):
            module.eval()
    return model


def apply_awq(model, calibration_loader, config, extract_input=None):
    """Calibrate AWQ scales on ``calibration_loader`` and fake-quantize weights.

    Args:
        model: Model to quantize in place (returned for convenience).
        calibration_loader: Batches run through the model (no gradients) to
            collect activation statistics.
        config: Must provide ``device``; optionally ``quantization_bits``
            (default 4), ``awq_alpha_step`` (default 0.1) and
            ``awq_calibration_batches`` (default 16).
        extract_input: Maps a batch to the tensor fed to ``model``.
            Defaults to ``batch[0]`` for tuple/list batches, else the batch.
    """
    bits = config.get("quantization_bits") or 4
    if bits not in (4, 8, 16):
        raise ValueError("quantization_bits must be 4, 8, or 16.")
    alpha_step = float(config.get("awq_alpha_step", 0.1))
    if not 0 < alpha_step <= 1:
        raise ValueError("awq_alpha_step must be in (0, 1].")
    max_batches = int(config.get("awq_calibration_batches", 16))
    if max_batches <= 0:
        raise ValueError("awq_calibration_batches must be positive.")

    device = config["device"]
    model = model.to(device)
    set_calibration_mode(model)

    collector = _ActivationCollector(model)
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
                model(x.to(device))
    finally:
        collector.close()

    alphas = [round(i * alpha_step, 10) for i in range(int(1 / alpha_step) + 1)]
    if alphas[-1] < 1.0:
        alphas.append(1.0)

    info = {}
    for entry in collector.stats.values():
        module = entry["module"]
        if entry["sum_abs"] is None or entry["count"] == 0 or not entry["samples"]:
            continue
        act_scale = entry["sum_abs"] / entry["count"]
        alpha, scale = _search_alpha(module, entry["samples"], act_scale, bits, alphas)

        module.register_buffer(
            "awq_input_scale", _input_scale_view(scale, module).clone()
        )
        if not parametrize.is_parametrized(module, "weight"):
            parametrize.register_parametrization(
                module,
                "weight",
                _AWQWeightQuantizer(bits, _weight_scale_view(scale, module).clone()),
            )
        module.register_forward_pre_hook(_awq_input_hook)
        info[entry["name"]] = {
            "alpha": alpha,
            "act_scale_mean": float(act_scale.mean()),
            "act_scale_max": float(act_scale.max()),
        }
        print(f"AWQ {entry['name']}: alpha={alpha:.2f} bits={bits}")

    model._awq_info = info
    return model
