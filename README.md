# Neural Collapse in Quantised Neural Networks

## Description

Modern neural networks not only achieve impressive accuracy but also reveal surprisingly simple geometric structures in their learned representations.
One such phenomenon, called neural collapse, emerges once a network has effectively reached zero training error: 
the network’s internal representations align into elegant, low-dimensional patterns.

This project aims to study the interaction of the neural collapse phenomenon with quantization.

---

### Goals:
- Experimentally investigate how quantized networks behave in the post–zero-loss regime 
- Utilize geometric and combinatorial tools to understand the structure of both neural collapse and quantization

---

## Installation

Install dependencies specified in the included uv lockfile to in virtual env, for example:

    uv init

    uv sync 

---

## Usage

### With uv:

Computer vision:
```bash
    uv run main.py --exp-name test --model simple_cnn --lr 0.0075 --epochs 200 --nc_freq 10 --save t

    uv run main.py --exp-name cnext_tiny --model convnexttiny --pretrained t --dataset CIFAR10  --lr 0.0075 --epochs 100 --nc_freq 5 --save t --seed 476
```

NLP:
```bash
    uv run main.py --exp-name sgptshak_test --task nlp --model simplegpt  --pretrained f --dataset shakespeare_char  --lr 0.0075 --epochs 3 --nc_freq 1 --save f --seed 756

    uv run main.py --exp-name tinystories_run --task nlp --model simplegpt --pretrained f --dataset tinystories --lr 0.00575 --scheduler manual --epochs 300 --nc_freq 10 --save t --seed 7324                 

    uv run main.py --exp-name tinystories_next_char_terminal --task nlp --model simplegpt --pretrained f --dataset tinystories_next_char --lr 0.00375 --scheduler cosine_terminal --terminal_start_fraction 0.4 --terminal_lr_fraction 0.1 --epochs 300 --nc_freq 5 --max_per_class 100 --max_samples_for_nc 5000 --n_embd 128 --n_layer 4 --n_head 4 --batch_size 256 --save t --seed 735

    uv run main.py --exp-name tllama_tsto_run --task nlp --model tinyllama3  --pretrained t --dataset tinystories  --lr 0.00175 --epochs 100 --nc_freq 10 --save t --seed  7324                              
```

`tinystories_next_char` trains on one balanced next-character target per varied
TinyStories context. Its preprocessed contexts and targets are cached under
`data/tinystories/cache` and reused on later runs. Lower `--max_per_class` to
reduce training time and `--max_samples_for_nc` to reduce collapse-analysis time.
The `cosine_terminal` scheduler decays to a nonzero terminal learning rate, then
holds it for the rest of training to allow a terminal phase.

The terminal-LR experiment memorized its small training set without converging
to an ETF. To explicitly encourage collapse, `tinystories_next_char` also
supports optional class-balanced batches and ETF, within-class, and
classifier/feature-alignment penalties. For example:

```bash
uv run main.py --exp-name tinystories_nc_regularized --task nlp --model simplegpt --pretrained f --dataset tinystories_next_char --lr 0.002 --weight_decay 0.02 --scheduler cosine_terminal --terminal_start_fraction 0.4 --terminal_lr_fraction 0.5 --epochs 80 --nc_freq 5 --max_per_class 100 --max_samples_for_nc 5000 --n_embd 128 --n_layer 4 --n_head 4 --batch_size 256 --nc_etf_weight 100 --nc_within_weight 0.1 --nc_dual_weight 2 --nc_samples_per_class 2 --nc_epoch_samples_per_class 30 --save t --seed 735
```

These are supervised regularizers, so report the run as regularized collapse
rather than claiming collapse emerged from cross-entropy training alone. With
91 classes and two examples per class, this mode uses batches of 182 examples;
`--batch_size` does not set the balanced batch size.
`--nc_epoch_samples_per_class 30` limits each epoch to 30 randomly chosen
examples per class, then reshuffles the source pool on the next epoch.

Note: `--weight_decay` now falls back to the task default in `main.py`
(NLP 0.01, CV 5e-4) when unset; previously an argparse default of 0 silently
overrode it. Pass `--weight_decay 0` to reproduce older runs exactly.

### Neural-collapse metrics (paper protocol)

Language NC metrics follow `github/linguistic-collapse-master` (`analyze.py`):
NC1 = CDNV with distance exponent 2 on train embeddings; NC2 = simplex-ETF
structure error plus centered-mean norm variance (raw/log); GNC2 = variance
of pairwise log-kernel distances; NC3 = self-duality structure error against
`lm_head` weights; NC4 = nearest-class-mean vs. linear agreement collected on
held-out validation data (train means/classifier, validation decisions).
Classes need ≥1 sample (`min_samples_per_class=1`, the paper's default).

### Quantization-aware training

Use `--quantization_bits 8` or `--quantization_bits 16` to train with symmetric
fake quantization on linear/convolution weights and their inputs. Full-precision
master weights are retained for optimizer updates; the configured `--precision`
does not change tensor precision when QAT is enabled.

```bash
uv run main.py --model simple_cnn --dataset CIFAR10 --quantization_bits 8
```

### AWQ (activation-aware weight quantization)

`--quantization_method awq` calibrates per-input-channel activation scales
`s = E[|X|]` on training batches, grid-searches `alpha` per linear/convolution
layer minimizing output MSE, then folds `s^alpha` into the weights (dividing
inputs by it) and fake-quantizes per output channel. `--awq_mode qat`
calibrates before training; `--awq_mode ptq` trains in full precision and
quantizes afterwards. Bits default to 4; `--awq_alpha_step` and
`--awq_calibration_batches` control the search and calibration size.
Embeddings, biases, and fused attention projections are not scaled.

```bash
uv run main.py --model simple_cnn --dataset CIFAR10 --quantization_method awq --quantization_bits 4 --awq_mode qat
uv run main.py --model simple_cnn --dataset CIFAR10 --quantization_method awq --quantization_bits 8 --awq_mode ptq
```

### GPTQ (post-training quantization)

`--quantization_method gptq` trains in full precision, then quantizes each
linear layer with Hessian-based error compensation (calibration batches:
`--gptq_calibration_batches`), asymmetric per-group scales
(`--gptq_group_size`, `-1` = per-channel), and optional activation ordering
(`--gptq_act_order`). With `--save_gptq_variants t` (requires `--save t`), the
log dir additionally gets `gptq_variants/original.pt` plus one file per
`--gptq_variants` entry (default `4:128,4:-1,8:128,8:-1`); the main GPTQ
settings are saved as `final_model.pt` as usual. Only `nn.Linear` layers are
quantized (embeddings, convolutions, fused attention projections untouched).

```bash
uv run main.py --task nlp --model simplegpt --dataset tinystories_next_char --quantization_method gptq --quantization_bits 4 --gptq_group_size 128 --save t --save_gptq_variants t
```

After every training run with `--save t`, all quantization variants of the
final model are saved to `<log_dir>/quantized_variants/` (`original.pt`,
`simple_8bit.pt`, `simple_16bit.pt`, `awq_4bit.pt`, `awq_8bit.pt`, and the
four GPTQ variants), generated from the full-precision master weights.
Disable with `--save_all_quantizations f`.

```bash
uv run main.py --exp-name tinystories_terminal_lr --task nlp --model simplegpt --pretrained f --dataset tinystories_next_char --lr 0.00375 --scheduler cosine_terminal --terminal_start_fraction 0.4 --terminal_lr_fraction 0.1 --epochs 300 --nc_freq 5 --max_per_class 100 --max_samples_for_nc 5000 --n_embd 128 --n_layer 8 --n_head 4 --batch_size 256 --quantization_method awq --quantization_bits 16 --awq_mode qat --save t --seed 735
```

---
