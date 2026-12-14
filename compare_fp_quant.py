"""FP vs quantized comparison for the GPTQ run's saved variants.

For each variant: weight perturbation (relative Frobenius error vs FP),
logit drift (MSE / cosine vs FP on validation inputs), prediction agreement
with FP, and per-layer relative weight error.  Writes figures + CSV to latex/.
"""
import json

import pandas as pd
import torch
import torch.nn as nn
from matplotlib import pyplot as plt
import seaborn as sns

from data_loading.dataset_loader import DatasetLoader
from model_architectures.simplegpt import SimpleGPT
from quantization.gptq import apply_gptq_from_hessians, collect_hessians
from quantization.q_controller import apply_quantization_config

BASE = "logs/2026.12.14_21.20.55_exp/quantized_variants"
VARIANTS = ["simple_16bit", "simple_8bit", "awq_8bit", "awq_4bit",
            "gptq_8bit_gperchannel", "gptq_8bit_g128",
            "gptq_4bit_gperchannel", "gptq_4bit_g128"]
LABELS = {"simple_16bit": "simple-16", "simple_8bit": "simple-8",
          "awq_8bit": "AWQ-8", "awq_4bit": "AWQ-4",
          "gptq_8bit_gperchannel": "GPTQ-8 pc", "gptq_8bit_g128": "GPTQ-8 g128",
          "gptq_4bit_gperchannel": "GPTQ-4 pc", "gptq_4bit_g128": "GPTQ-4 g128"}


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = json.loads(open("logs/2026.12.14_21.20.55_exp/config.json").read())
    for k in ["device", "rng", "scheduler", "optimizer"]:
        cfg.pop(k, None)
    cfg["device"] = device
    cfg["batch_size"] = 256
    for k in ["epochs", "n_embd", "n_layer", "n_head", "max_per_class",
              "max_samples_for_nc", "min_samples_per_class", "seed", "block_size",
              "nc_ignore_first_n", "loss_ignore_first_n", "gptq_group_size",
              "quantization_bits", "awq_calibration_batches", "gptq_calibration_batches"]:
        if k in cfg:
            try:
                cfg[k] = int(cfg[k])
            except Exception:
                pass
    train_loader, val_loader, _, num_classes = DatasetLoader.get_data(
        cfg, rng=torch.Generator().manual_seed(735))
    cfg["num_classes"] = int(num_classes)
    cfg["vocab_size"] = int(num_classes)

    def build():
        return SimpleGPT(vocab_size=cfg["vocab_size"], n_embd=int(cfg.get("n_embd", 128)),
                         n_layer=int(cfg.get("n_layer", 8)), n_head=int(cfg.get("n_head", 4)),
                         block_size=int(cfg.get("block_size", 128))).to(device)

    fp = build()
    fp_sd = torch.load(f"{BASE}/original.pt", map_location=device, weights_only=True)
    fp.load_state_dict(fp_sd)
    fp.eval()

    # FP reference logits on validation inputs (last position)
    val_inputs = []
    with torch.no_grad():
        for x, _ in val_loader:
            val_inputs.append(x.to(device))
            if sum(v.numel() for v in val_inputs) > 200_000:
                break
    with torch.no_grad():
        fp_logits = torch.cat([fp(x)[:, -1, :] for x in val_inputs])
        fp_pred = fp_logits.argmax(dim=1)

    def load_variant(name):
        model = build()
        sd = torch.load(f"{BASE}/{name}.pt", map_location=device, weights_only=True)
        if name.startswith("awq"):
            from quantization.awq import apply_awq
            model.load_state_dict(fp_sd)
            bits = 4 if "4bit" in name else 8
            apply_awq(model, train_loader, {**cfg, "quantization_bits": bits},
                      extract_input=lambda b: b[0])
        elif any("parametrizations" in k for k in sd):
            if name.startswith("gptq"):
                bits = 4 if "_4bit" in name else 8
                group = -1 if "perchannel" in name else 128
                hess = collect_hessians(model, train_loader, cfg)
                apply_gptq_from_hessians(model, hess, bits, group, True)
            else:
                bits = 16 if "16bit" in name else 8
                apply_quantization_config(model, {**cfg, "quantization_method": "simple",
                                                  "quantization_bits": bits})
            model.load_state_dict(sd, strict=False)
        else:
            model.load_state_dict(sd, strict=False)
        model.eval()
        return model

    rows = {}
    layer_errors = {}
    for name in VARIANTS:
        model = load_variant(name)
        # weight perturbation vs FP (effective weights via module.weight,
        # since named_parameters()/state_dict() expose the unquantized
        # `original` for parametrized modules)
        num = den = 0.0
        per_layer = {}
        fp_mods = dict(fp.named_modules())
        for n1, mod2 in model.named_modules():
            if n1 not in fp_mods or not hasattr(mod2, "weight"):
                continue
            p1 = fp_mods[n1].weight
            p2 = mod2.weight
            if p1.shape != p2.shape:
                continue
            err = (p2.detach().float() - p1.detach().float()).norm().item()
            ref = p1.detach().float().norm().item()
            num += err ** 2
            den += ref ** 2
            if ref > 0:
                per_layer[n1] = err / ref
        rel_err = (num ** 0.5) / (den ** 0.5)
        layer_errors[name] = per_layer
        # logit drift + prediction agreement vs FP
        with torch.no_grad():
            logits = torch.cat([model(x)[:, -1, :] for x in val_inputs])
        mse = torch.nn.functional.mse_loss(logits.float(), fp_logits.float()).item()
        cos = torch.nn.functional.cosine_similarity(
            logits.float().flatten(), fp_logits.float().flatten(), dim=0).item()
        agree = (logits.argmax(dim=1) == fp_pred).float().mean().item()
        rows[name] = {"rel_weight_err": rel_err, "logit_mse": mse,
                      "logit_cosine": cos, "pred_agreement": agree}
        print(name, rows[name], flush=True)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    df = pd.DataFrame(rows).T
    df.to_csv("latex/fp_vs_quant_metrics.csv")
    print(df.round(5).to_string())

    sns.set_style("whitegrid")
    labels = [LABELS[n] for n in df.index]
    fig, axes = plt.subplots(1, 4, figsize=(20, 4.4), squeeze=False)
    for ax, metric in zip(axes[0], df.columns):
        vals = df[metric]
        bars = ax.bar(labels, vals.values)
        ax.set_title(metric, fontsize=13, fontweight="bold")
        ax.tick_params(axis="x", rotation=35, labelsize=10)
        ax.grid(True, axis="y", alpha=0.3)
        for b, v in zip(bars, vals.values):
            ax.annotate(f"{v:.3g}", (b.get_x() + b.get_width() / 2, v),
                        textcoords="offset points", xytext=(0, 4), ha="center", fontsize=10)
        ax.set_ylim(0, vals.max() * 1.25)
    fig.suptitle("FP vs quantized — perturbation, drift, and agreement (GPTQ run variants)",
                 fontsize=15, y=1.02)
    plt.tight_layout()
    plt.savefig("latex/fig_fp_vs_quant.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("saved latex/fig_fp_vs_quant.png")

    # Per-layer relative weight error heatmap (GPTQ-4 g128 vs simple-8)
    le = pd.DataFrame(layer_errors)
    keep = [c for c in le.columns if c in ("simple_8bit", "gptq_4bit_g128", "awq_4bit")]
    fig, ax = plt.subplots(figsize=(10, 12))
    sns.heatmap(le[keep], annot=True, fmt=".2f", cmap="viridis", ax=ax)
    ax.set_title("Per-layer relative weight error vs FP")
    plt.tight_layout()
    plt.savefig("latex/fig_per_layer_error.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("saved latex/fig_per_layer_error.png")


if __name__ == "__main__":
    main()
