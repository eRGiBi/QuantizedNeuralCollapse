import copy
import os
import time
import math
import pickle
from contextlib import nullcontext

from datetime import datetime
import random

import datasets
import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim
import transformers
from sympy.strategies.core import switch

import plotter
from argparser import get_args
from experiment_logger import ExperimentLogger
from general_analysis import ModelAnalyzer
from quantization.awq import apply_awq
from quantization.gptq import (
    apply_gptq_from_hessians,
    collect_hessians,
    parse_gptq_variants,
    save_gptq_variants,
)
from quantization.q_controller import apply_quantization_config
from quantization.variant_saving import save_all_quantization_variants
from data_loading.dataset_loader import DatasetLoader
from model_architectures.model_constructor import ModelConstructor
from train_utils import set_seed, enable_full_determinism
from training.language_trainer import LanguageTrainer
from training.vision_trainer import VisionTrainer

from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed import init_process_group, destroy_process_group


def _extract_model_input(batch):
    """Return the tensor fed to the model from a CV/NLP batch (for AWQ calibration)."""
    if isinstance(batch, (tuple, list)):
        return batch[0]
    if isinstance(batch, dict):
        return batch.get("input_ids", batch.get("x"))
    return batch


def _cosine_terminal_scheduler(
    optimizer: optim.Optimizer,
    epochs: int,
    decay_fraction: float,
    terminal_lr_fraction: float,
):
    if epochs <= 0:
        raise ValueError("epochs must be positive.")
    if not 0 < decay_fraction <= 1:
        raise ValueError("--terminal_start_fraction must be in (0, 1].")
    if not 0 < terminal_lr_fraction <= 1:
        raise ValueError("--terminal_lr_fraction must be in (0, 1].")

    decay_epochs = max(1, round(epochs * decay_fraction))

    def lr_scale(epoch):
        progress = min(epoch / decay_epochs, 1.0)
        cosine_scale = 0.5 * (1 + math.cos(math.pi * progress))
        return terminal_lr_fraction + (1 - terminal_lr_fraction) * cosine_scale

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_scale)


def main():

    now = datetime.now().strftime("%m.%d.%Y_%H.%M.%S")

    args = get_args()
    device = torch.device(
        "cuda" if torch.cuda.is_available() and args.device == "cuda" else "cpu"
    )
    transformers.utils.logging.set_verbosity_info()
    datasets.utils.logging.set_verbosity(5)
    transformers.utils.logging.set_verbosity(5)
    transformers.utils.logging.enable_default_handler()
    transformers.utils.logging.enable_explicit_format()

    # Seeding
    set_seed(args.seed)
    rng = torch.Generator().manual_seed(args.seed)

    enable_full_determinism(args.seed, args.deterministic)

    torch.backends.cudnn.conv.fp32_precision = 'tf32'
    torch.backends.cuda.matmul.fp32_precision = 'ieee'

    torch.set_default_dtype(torch.float32)
    torch.set_autocast_dtype(device_type=str(device), dtype=torch.float32)

    # ptdtype = {
    #     'float32': torch.float32,
    #     'bfloat16': torch.bfloat16,
    #     'float16': torch.float16}
    # [dtype]
    # ctx = nullcontext() if device_type == 'cpu' else torch.amp.autocast(device_type=device_type, dtype=ptdtype)

    # Default values
    config = {
        "exp_name": "NC_Experiment",
        "task": "cv",
        "num_classes": 10,
        "train_val_test_split": [0.8, 0.1, 0.1],
        "batch_size": 128,
        "epochs": 50,
        "lr": 0.001,
        "scheduler": None,
        "weight_decay": 5e-4,
        "model": "simple_cnn",
        "pretrained": True, # Only for downloaded models
        "dataset": "CIFAR10",
        "nc_freq": 10,
        "val_freq": 5,
        "criterion": "cross_entropy",
        "device": device,
        "now": now,
        "save": False
    }

    if vars(args)["task"] == "nlp":
        config.update(
            {
                # "vocab_size": 64,
                # "num_classes": 64,
                "n_embd": 128,
                "n_layer": 4,
                "n_head": 4,
                "batch_size": 128,
                "seq_length": 128,
                "block_size": 128,
                "epochs": 5,
                "nc_freq": 1,
                "max_samples_for_nc": 5000,  # Limit samples for NC analysis
                "min_samples_per_class": 5,  # Minimum samples per token
                "grad_accumulation_steps": 1,
                "clip_grad": False,
                # "max_grad_norm": 1.0,
                "weight_decay": 0.01,
                "loss_ignore_first_n": 64,
                "nc_ignore_first_n": 64,
            }
        )

    args_dict = {k: v for k, v in vars(args).items() if v is not None}
    config.update(args_dict)
    config["rng"] = str(rng)

    # config["dtype"] = PRECISION_MAP.get(config["precision"], torch.float32)

    logger = ExperimentLogger(config)

    # Data Loading
    dataset_loader = DatasetLoader()
    train_loader, validation_loader, ood_loader,  config['num_classes'] = dataset_loader.get_data(
        config, rng=rng
    )

    if config.get("task") == "nlp": config["vocab_size"] = int(config["num_classes"])

    # Construct Model
    model, tokenizer = ModelConstructor.get_model(config)

    def count_parameters(model):
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("Model parameters:", count_parameters(model))

    if isinstance(model, tuple):
        model, tokenizer = model
    is_awq = config.get("quantization_method") == "awq"
    is_gptq = config.get("quantization_method") == "gptq"
    if is_awq and config.get("awq_mode", "qat") == "qat":
        model = apply_awq(
            model, train_loader, config, extract_input=_extract_model_input
        )
    else:
        # Simple QAT, precision casting, or AWQ-PTQ (deferred until after training).
        model = apply_quantization_config(model, config)

    match config.get("criterion", "cross_entropy").lower():
        case 'cross_entropy':
            criterion = nn.CrossEntropyLoss()

    match config.get("optimizer", "adamw").lower():

        case 'sgd':
            optimizer = optim.SGD(
                model.parameters(),
                lr=config['lr'],
                momentum=0.9,
                weight_decay=config["weight_decay"],
            )
        case 'adam':
            optimizer = optim.Adam(
                model.parameters(),
                lr=config["lr"],
                betas=(0.9, 0.999),
                eps=1e-08,
                amsgrad=False,
                weight_decay=config["weight_decay"],
                decoupled_weight_decay=True,
            )
        case 'adamw':
            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=config["lr"],
                weight_decay=config["weight_decay"],
                betas=(0.9, 0.95)
            )
    config["optimizer"] = str(optimizer)

    scheduler = None
    match config.get("scheduler") or "step":

        case 'cosine':
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, eta_min=config["lr"] / 1000, T_max=config['epochs']
            )
        case 'cosine_terminal':
            scheduler = _cosine_terminal_scheduler(
                optimizer,
                epochs=int(config["epochs"]),
                decay_fraction=float(config["terminal_start_fraction"]),
                terminal_lr_fraction=float(config["terminal_lr_fraction"]),
            )
        case 'step':
            if config.get("task") == "nlp":
                e = int(config["epochs"])
                milestones = sorted(
                    {max(1, int(0.60 * e)), max(1, int(0.80 * e)), max(1, int(0.90 * e))}
                )
                scheduler = optim.lr_scheduler.MultiStepLR(
                    optimizer, milestones=milestones, gamma=0.1
                )
        case 'manual':
                scheduler = optim.lr_scheduler.MultiStepLR(
                    optimizer,
                    [
                        80,
                        # 100,
                        150,
                        200,
                    ],
                    0.1
                )
    config["scheduler"] = scheduler

    # Training
    if config["task"] == "cv":
        trainer = VisionTrainer(
            model, train_loader, validation_loader, ood_loader,  config, logger
        )
    elif config["task"] == "nlp":
        trainer = LanguageTrainer(
            model, train_loader, validation_loader, ood_loader, config, logger
        )
    else:
        exit()

    print('\nUpdated configuration:')
    print(config)

    trained_model = trainer.train(
        criterion, optimizer, config["scheduler"]
    )

    # Pristine (pre-PTQ) copy for post-training variant saving.
    pristine_model = None
    if config.get("save") and (
        config.get("save_all_quantizations")
        or (is_gptq and config.get("save_gptq_variants"))
    ):
        pristine_model = copy.deepcopy(trained_model)
    gptq_hessians = None

    if is_awq and config.get("awq_mode", "qat") == "ptq":
        trained_model = apply_awq(
            trained_model, train_loader, config, extract_input=_extract_model_input
        )

    if is_gptq:
        # GPTQ is post-training: calibrate Hessians on the trained model,
        # optionally save the original + variants, then quantize in place.
        gptq_hessians = collect_hessians(
            trained_model, train_loader, config, extract_input=_extract_model_input
        )
        trained_model = apply_gptq_from_hessians(
            trained_model,
            gptq_hessians,
            config.get("quantization_bits") or 4,
            group_size=int(config.get("gptq_group_size", 128)),
            act_order=bool(config.get("gptq_act_order", True)),
        )
        if (
            pristine_model is not None
            and config.get("save_gptq_variants")
            and not config.get("save_all_quantizations")
        ):
            save_gptq_variants(
                pristine_model,
                gptq_hessians,
                logger.exp_dir / "gptq_variants",
                parse_gptq_variants(config.get("gptq_variants", "4:128,4:-1,8:128,8:-1")),
                act_order=bool(config.get("gptq_act_order", True)),
            )

    if pristine_model is not None and config.get("save_all_quantizations"):
        save_all_quantization_variants(
            pristine_model,
            train_loader,
            config,
            logger.exp_dir / "quantized_variants",
            extract_input=_extract_model_input,
            hessians=gptq_hessians,
        )

    if config["save"]:
        for key, item in config.items():
            config[key] = str(item)
        logger.update_config(config)

        logger.save_model(trained_model, "final_model.pt")

    analyzer = ModelAnalyzer(trained_model, config, logger)
    results = analyzer.run_all(train_loader, validation_loader, ood_loader, criterion)
    print("\nFinal Analysis Results:")
    for metric, value in results.items():
        if isinstance(value, dict):
            print(f"{metric}:")
            for k, v in value.items():
                if isinstance(v, float):
                    print(f"  {k}: {v:.4f}")
                else:
                    print(f"  {k}: {v}")
        elif isinstance(value, float):
            print(f"{metric}: {value:.4f}")
        else:
            print(f"{metric}: {value}")

    analyzer.plot_all()

    # print(trained_model)
    # print(model.modules())


if __name__ == '__main__':
    main()
