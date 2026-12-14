"""Evaluate saved quantization variants of the GPTQ run (21:20) on train/val
data and compute NC metrics for each. Writes latex/gptq_variants_metrics.csv.
"""
import json

import pandas as pd
import torch
import torch.nn as nn

from collapse_analysis.language_collapse_analyzer import LanguageNeuralCollapseAnalyzer
from data_loading.dataset_loader import DatasetLoader
from model_architectures.simplegpt import SimpleGPT
from quantization.gptq import collect_hessians


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device, flush=True)
    cfg = json.loads(open("logs/2026.12.14_21.20.55_exp/config.json").read())
    for k in ["device", "rng", "scheduler", "optimizer"]:
        cfg.pop(k, None)
    cfg["device"] = device
    cfg["batch_size"] = 256
    cfg.setdefault("max_samples_for_nc", 5000)
    cfg.setdefault("min_samples_per_class", 5)
    cfg.setdefault("seed", 735)
    cfg.setdefault("block_size", 128)
    cfg.setdefault("nc_ignore_first_n", 64)
    cfg.setdefault("loss_ignore_first_n", 64)
    # config.json was stringified by main.py; restore numeric types
    for k in ["epochs", "n_embd", "n_layer", "n_head", "max_per_class",
              "max_samples_for_nc", "min_samples_per_class", "seed", "block_size",
              "nc_ignore_first_n", "loss_ignore_first_n", "gptq_group_size",
              "quantization_bits", "awq_calibration_batches", "gptq_calibration_batches"]:
        if k in cfg:
            try:
                cfg[k] = int(cfg[k])
            except Exception:
                pass
    for k in ["lr", "weight_decay", "terminal_start_fraction", "terminal_lr_fraction"]:
        if k in cfg:
            try:
                cfg[k] = float(cfg[k])
            except Exception:
                pass

    train_loader, val_loader, ood_loader, num_classes = DatasetLoader.get_data(
        cfg, rng=torch.Generator().manual_seed(735)
    )
    cfg["num_classes"] = int(num_classes)
    cfg["vocab_size"] = int(num_classes)
    print("num_classes:", num_classes, "train batches:", len(train_loader),
          "val batches:", len(val_loader), flush=True)

    def build():
        return SimpleGPT(
            vocab_size=cfg["vocab_size"], n_embd=int(cfg.get("n_embd", 128)),
            n_layer=int(cfg.get("n_layer", 8)), n_head=int(cfg.get("n_head", 4)),
            block_size=int(cfg.get("block_size", 128)),
        ).to(device)

    def evaluate(model):
        model.eval()
        crit = nn.CrossEntropyLoss()
        tl = tc = tt = vl = vc = vt = 0.0
        with torch.no_grad():
            for x, y in train_loader:
                logits = model(x.to(device))[:, -1, :]
                tl += crit(logits, y.to(device)).item() * len(y)
                tc += (logits.argmax(1) == y.to(device)).sum().item()
                tt += len(y)
            for x, y in val_loader:
                logits = model(x.to(device))[:, -1, :]
                vl += crit(logits, y.to(device)).item() * len(y)
                vc += (logits.argmax(1) == y.to(device)).sum().item()
                vt += len(y)
        return tl / tt, 100 * tc / tt, vl / vt, 100 * vc / vt

    analyzer = LanguageNeuralCollapseAnalyzer(ood_loader, cfg)
    base = "logs/2026.12.14_21.20.55_exp/quantized_variants"
    variants = ["original.pt", "simple_8bit.pt", "simple_16bit.pt", "awq_4bit.pt",
                "awq_8bit.pt", "gptq_4bit_g128.pt", "gptq_4bit_gperchannel.pt",
                "gptq_8bit_g128.pt", "gptq_8bit_gperchannel.pt"]
    rows = {}
    for name in variants:
        model = build()
        sd = torch.load(f"{base}/{name}", map_location=device, weights_only=True)
        # AWQ checkpoints store plain dequantized weights (no scales/hooks in
        # the file), so regenerate them from the original weights instead.
        if name.startswith("awq"):
            from quantization.awq import apply_awq

            orig = torch.load(f"{base}/original.pt", map_location=device, weights_only=True)
            model.load_state_dict(orig)
            bits = 4 if "4bit" in name else 8
            apply_awq(model, train_loader, {**cfg, "quantization_bits": bits},
                      extract_input=lambda b: b[0])
            missing, unexpected = [], []
        # Parametrized checkpoints (simple/GPTQ) need the parametrization
        # registered before loading, else their weights are silently dropped.
        elif any("parametrizations" in k for k in sd):
            from quantization.q_controller import apply_quantization_config
            from quantization.gptq import apply_gptq_from_hessians

            if name.startswith("gptq"):
                bits = 4 if "_4bit" in name else 8
                group = -1 if "perchannel" in name else 128
                hess = collect_hessians(model, train_loader, cfg)
                apply_gptq_from_hessians(model, hess, bits, group, True)
            else:
                bits = 16 if "16bit" in name else 8
                apply_quantization_config(
                    model, {**cfg, "quantization_method": "simple",
                            "quantization_bits": bits}
                )
            missing, unexpected = model.load_state_dict(sd, strict=False)
        else:
            missing, unexpected = model.load_state_dict(sd, strict=False)
        model.eval()
        tl, ta, vl, va = evaluate(model)
        nc = analyzer.analyze(model, train_loader=train_loader,
                              validation_loader=val_loader, ood_loader=ood_loader,
                              device=device)
        rows[name.replace(".pt", "")] = {
            "train_loss": tl, "train_acc": ta, "val_loss": vl, "val_acc": va,
            "nc1_cdnv": nc.get("nc1_cdnv"), "nc2_etf_err": nc.get("nc2_etf_err"),
            "nc2g_log": nc.get("nc2g_log"), "nc3_dual_err": nc.get("nc3_dual_err"),
            "nc4_agree": nc.get("nc4_agree"),
        }
        print(name, "missing:", len(missing), "unexpected:", len(unexpected), flush=True)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    df = pd.DataFrame(rows).T
    df.to_csv("latex/gptq_variants_metrics.csv")
    print(df.round(4).to_string())


if __name__ == "__main__":
    main()
