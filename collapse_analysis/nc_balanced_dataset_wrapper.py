import torch
from torch.utils.data import Dataset


class BalancedNCLanguageDataset(Dataset):
    """
    A sequence dataset that masks out targets for all context tokens
    except for the final token in the block. Neural Collapse metrics
    and loss will exclusively evaluate the final text prediction, allowing
    the perfect classification balance required for geometry collapse.
    """

    def __init__(self, sequences: torch.Tensor, targets: torch.Tensor):
        # sequences: (N, block_size) -> input_ids
        # targets: (N,) -> actual target token
        self.sequences = sequences
        self.targets = targets

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        x = self.sequences[idx]

        # Create a y vector of all -100s (ignored by CrossEntropy and NC Analyzer)
        y = torch.full_like(x, fill_value=-100)
        # Only the very last token evaluates the target!
        y[-1] = self.targets[idx]

        return x, y