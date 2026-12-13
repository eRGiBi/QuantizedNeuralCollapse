import torch
from torch.utils.data import Dataset


class TinyStoriesCharDataset(Dataset):
    """Character-level sliding-window dataset over an encoded TinyStories tensor."""

    def __init__(self, data: torch.Tensor, block_size: int) -> None:
        self.data = data
        self.block_size = block_size

    def __len__(self) -> int:
        return max(0, len(self.data) - self.block_size)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        chunk = self.data[idx: idx + self.block_size + 1]
        return chunk[:-1], chunk[1:]


class TinyStoriesNextCharDataset(Dataset):
    """Fixed-context examples with one next-character target per sample."""

    def __init__(
        self,
        contexts: torch.Tensor,
        targets: torch.Tensor,
    ) -> None:
        self.contexts = contexts
        self.targets = targets

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.contexts[idx].long(), self.targets[idx].long()
