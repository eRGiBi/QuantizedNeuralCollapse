import torch
import torch.nn as nn
from torch.nn.utils import parametrize

PRECISION_MAP = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16
}


def _fake_quantize(tensor, bits):
    """Apply symmetric per-tensor fake quantization with a straight-through gradient."""
    qmax = 2 ** (bits - 1) - 1
    qmin = -(2 ** (bits - 1))

    values = tensor.float()
    max_abs = values.detach().abs().amax()
    scale = torch.where(max_abs > 0, max_abs / qmax, torch.ones_like(max_abs))
    quantized = torch.round(values / scale).clamp(qmin, qmax) * scale

    return tensor + (quantized.to(dtype=tensor.dtype) - tensor).detach()


class _WeightFakeQuantizer(nn.Module):
    def __init__(self, bits):
        super().__init__()
        self.bits = bits

    def forward(self, weight):
        return _fake_quantize(weight, self.bits)


def _quantize_module_input(module, inputs, bits):
    if not inputs or not isinstance(inputs[0], torch.Tensor):
        return inputs
    return (_fake_quantize(inputs[0], bits), *inputs[1:])


def apply_quantization_config(model, config):
    """Move a model to its configured device and optionally enable fake-quant QAT.

    With ``quantization_method="awq"`` or ``"gptq"`` this only moves the
    model: both need calibration data, so use ``quantization.awq.apply_awq``
    or ``quantization.gptq.apply_gptq`` instead.
    """
    method = config.get("quantization_method")
    if method is not None and method not in ("simple", "awq", "gptq"):
        raise ValueError("quantization_method must be 'simple', 'awq', or 'gptq'.")
    if method in ("awq", "gptq"):
        return model.to(config["device"])

    bits = config.get("quantization_bits")
    if bits is not None:
        if bits not in (4, 8, 16):
            raise ValueError("quantization_bits must be 4, 8, or 16.")

        model = model.to(device=config["device"])
        weight_quantized_layers = (
            nn.Embedding,
            nn.Linear,
            nn.Conv1d,
            nn.Conv2d,
            nn.Conv3d,
        )
        input_quantized_layers = (nn.Linear, nn.Conv1d, nn.Conv2d, nn.Conv3d)
        for module in model.modules():
            if not isinstance(module, weight_quantized_layers):
                continue
            if not parametrize.is_parametrized(module, "weight"):
                parametrize.register_parametrization(
                    module, "weight", _WeightFakeQuantizer(bits)
                )
            if isinstance(module, input_quantized_layers):
                module.register_forward_pre_hook(
                    lambda layer, inputs, quantization_bits=bits: _quantize_module_input(
                        layer, inputs, quantization_bits
                    )
                )
        return model

    precision = config.get("precision")

    if precision in PRECISION_MAP:
        return model.to(device=config["device"], dtype=PRECISION_MAP[precision])

    return model.to(config["device"])
