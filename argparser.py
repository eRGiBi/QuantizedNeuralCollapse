import os
import argparse
from distutils.util import strtobool


def get_args():
    """Parse arguments from the command line."""
    parser = argparse.ArgumentParser(description="Run Neural Collapse experiment.")
    
    parser.add_argument("--exp-name", type=str, default="NC_Experiment", help="the name of this experiment")
    # parser.add_argument('--run_type', type=str, default='full', choices=["full", "cont", "test", "saved", "learning"]
    parser.add_argument('--seed', '-s', type=int, default=476, help="Seed of the experiment.")
    parser.add_argument('--device', type=str, default="cuda", choices=["cuda", "cpu"])

    parser.add_argument('--task', type=str, default='cv', choices=['nlp', 'cv'])
    parser.add_argument('--dataset', type=str, default='CIFAR10',
                        choices=[
                            'CIFAR10', 'CIFAR100', 'MNIST', 'wikitext', 'shakespeare_char', 'kar_shakespeare_char',
                            'tinystories', 'tinystories_next_char'],
                        help='Dataset to use.')
    parser.add_argument('--model', type=str, default='simple_cnn', choices=[
       "convnexttiny", 'convnextnano', "convnextsmall", "convnextbase", "simple_cnn", 'mobilenet', 'resnet18',
        'GPT2', 'simplegpt', 'tinyllama3',
    ], help='Model architecture to use.')
    parser.add_argument('--pretrained', default=True, type=lambda x: bool(strtobool(x)))
    parser.add_argument('--precision', type=str, default='float32', choices=['float32', 'float16', 'bfloat16'])
    parser.add_argument(
        '--quantization_bits',
        type=int,
        choices=[4, 8, 16],
        default=None,
        help='Enable QAT with symmetric fake-quantized weights and layer inputs '
             '(default 4 for AWQ).',
    )
    parser.add_argument(
        '--quantization_method',
        type=str,
        choices=['simple', 'awq', 'gptq'],
        default=None,
        help='Quantization method: simple per-tensor fake quant (default when '
             '--quantization_bits is set), AWQ activation-aware scaling, or '
             'GPTQ post-training quantization (applied after training).',
    )
    parser.add_argument(
        '--gptq_group_size',
        type=int,
        default=128,
        help='GPTQ quantization group size in columns (-1 = per-channel).',
    )
    parser.add_argument(
        '--gptq_act_order',
        default=True,
        type=lambda x: bool(strtobool(x)),
        help='GPTQ: quantize columns in descending Hessian-diagonal order.',
    )
    parser.add_argument(
        '--gptq_calibration_batches',
        type=int,
        default=16,
        help='Number of training batches used for GPTQ Hessian calibration.',
    )
    parser.add_argument(
        '--save_gptq_variants',
        default=False,
        type=lambda x: bool(strtobool(x)),
        help='After training, save the original model and GPTQ variants '
             '(see --gptq_variants) under <log_dir>/gptq_variants/.',
    )
    parser.add_argument(
        '--gptq_variants',
        type=str,
        default='4:128,4:-1,8:128,8:-1',
        help='GPTQ variants to save as bits:group_size pairs, comma-separated.',
    )
    parser.add_argument(
        '--save_all_quantizations',
        default=True,
        type=lambda x: bool(strtobool(x)),
        help='After every training run (with --save t), save the original model '
             'and simple/AWQ/GPTQ quantization variants under '
             '<log_dir>/quantized_variants/.',
    )
    parser.add_argument(
        '--awq_mode',
        type=str,
        choices=['qat', 'ptq'],
        default='qat',
        help='AWQ: calibrate before training (qat) or after training (ptq).',
    )
    parser.add_argument(
        '--awq_alpha_step',
        type=float,
        default=0.1,
        help='Grid step for the AWQ alpha search over [0, 1].',
    )
    parser.add_argument(
        '--awq_calibration_batches',
        type=int,
        default=16,
        help='Number of training batches used for AWQ calibration.',
    )

    parser.add_argument(
        '--scheduler',
        type=str,
        default='step',
        choices=['step', 'cosine', 'cosine_terminal', 'manual'],
        help='Learning rate scheduler to use.',
    )
    parser.add_argument(
        '--terminal_start_fraction',
        type=float,
        default=0.4,
        help='Fraction of training used to decay before holding the terminal learning rate.',
    )
    parser.add_argument(
        '--terminal_lr_fraction',
        type=float,
        default=0.1,
        help='Terminal learning rate as a fraction of the initial learning rate.',
    )
    parser.add_argument('--epochs', type=int, default=50, help='Number of training epochs.')
    parser.add_argument('--lr', type=float, default=0.01, help='Learning rate.')
    parser.add_argument('--batch_size', type=int, default=128, help='Batch size for training.')
    parser.add_argument('--weight_decay', type=float, default=None,
                        help='Weight decay for the optimizer (task default in main.py if unset: cv 5e-4, nlp 0.01).')
    parser.add_argument('--clip_grad', default=False, type=lambda x: bool(strtobool(x)),
                        help='Clip gradients by global norm during training.')
    parser.add_argument('--max_grad_norm', type=float, default=1.0,
                        help='Max global gradient norm when --clip_grad is enabled.')
    parser.add_argument('--nc_freq', type=int, default=5, help='Frequency (in epochs) to run NC analysis.')
    parser.add_argument('--val_freq', type=int, default=5, help='Frequency (in epochs) to run validation.')
    parser.add_argument(
        '--max_per_class',
        type=int,
        default=None,
        help='Maximum TinyStories next-character training examples per class.',
    )
    parser.add_argument(
        '--max_samples_for_nc',
        type=int,
        default=None,
        help='Maximum samples used in each neural-collapse analysis pass.',
    )
    parser.add_argument(
        '--nc_etf_weight',
        type=float,
        default=0.0,
        help='Optional ETF regularization weight for balanced TinyStories next-char training.',
    )
    parser.add_argument(
        '--nc_within_weight',
        type=float,
        default=0.0,
        help='Optional within-class compactness regularization weight.',
    )
    parser.add_argument(
        '--nc_dual_weight',
        type=float,
        default=0.0,
        help='Optional classifier/feature alignment regularization weight.',
    )
    parser.add_argument(
        '--nc_samples_per_class',
        type=int,
        default=2,
        help='Examples per class in each balanced collapse-regularization batch.',
    )
    parser.add_argument(
        '--nc_epoch_samples_per_class',
        type=int,
        default=None,
        help='Optional per-epoch cap per class; samples rotate randomly across epochs.',
    )

    # NLP-specific knobs (only used when --task nlp)
    parser.add_argument('--block_size', type=int, default=None, help='Sequence length / context size for char-LMs.')
    parser.add_argument('--vocab_size', type=int, default=None, help='Override vocabulary size (normally inferred).')
    parser.add_argument('--n_embd', type=int, default=None, help='Transformer embedding width.')
    parser.add_argument('--n_layer', type=int, default=None, help='Number of Transformer layers.')
    parser.add_argument('--n_head', type=int, default=None, help='Number of attention heads.')

    # Overfitting/terminal-phase NC helpers
    parser.add_argument('--deterministic', default=True, type=lambda x: bool(strtobool(x)),
                        help='Use indexed (deterministic) char training set).')
    parser.add_argument('--train_split_size', type=int, default=10000,
                        help='Number of training sequences to draw/use for.')

    # LM accuracy ceiling helper: ignore early positions with insufficient context
    parser.add_argument('--loss_ignore_first_n', type=int, default=None,
                        help='Ignore the first N token positions in each sequence when computing LM loss/accuracy.')
    parser.add_argument('--nc_ignore_first_n', type=int, default=None,
                        help='Ignore the first N token positions in each sequence when extracting samples for NC analysis (defaults to loss_ignore_first_n).')
    
    # Saving
    parser.add_argument('--save', default=False, type=lambda x: bool(strtobool(x)))
    parser.add_argument('--savemodel', default=False, type=lambda x: bool(strtobool(x)))
    
     # Wandb
    # parser.add_argument("--wandb", type=lambda x: bool(strtobool(x)), default=True, nargs="?", const=True,
                        # help="If toggled, the experiment will be tracked with Weights and Biases")
    # parser.add_argument("--wandb-entity", type=str, default=None, help="The entity (team) of wandb's project")
    # parser.add_argument('--wandb_rootlog', type=str, default="/wandb")
    
    return parser.parse_args()
