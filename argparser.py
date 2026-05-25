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
                            'tinystories'],
                        help='Dataset to use.')
    parser.add_argument('--model', type=str, default='simple_cnn', choices=[
       "convnexttiny", 'convnextnano', "convnextsmall", "convnextbase", "simple_cnn", 'mobilenet', 'resnet18',
        'GPT2', 'simplegpt', 'tinyllama3',
    ], help='Model architecture to use.')
    parser.add_argument('--pretrained', default=True, type=lambda x: bool(strtobool(x)))
    parser.add_argument('--precision', type=str, default='float32', choices=['float32', 'float16', 'bfloat16'])

    parser.add_argument('--scheduler', type=str, default='step', choices=['step', 'cosine', 'manual'], help='Learning rate scheduler to use.')
    parser.add_argument('--epochs', type=int, default=50, help='Number of training epochs.')
    parser.add_argument('--lr', type=float, default=0.01, help='Learning rate.')
    parser.add_argument('--batch_size', type=int, default=128, help='Batch size for training.')
    parser.add_argument('--weight_decay', type=float, default=0, help='Weight decay for the optimizer.')
    parser.add_argument('--nc_freq', type=int, default=5, help='Frequency (in epochs) to run NC analysis.')
    parser.add_argument('--val_freq', type=int, default=5, help='Frequency (in epochs) to run validation.')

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

