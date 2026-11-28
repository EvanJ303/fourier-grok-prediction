import torch
from torch import Tensor


def generate_dataset(modulus: int) -> Tensor:
    """Return one [a, b, (a + b) % modulus] row per residue pair with a <= b."""
    if modulus <= 0:
        raise ValueError('modulus must be positive')

    operands = torch.triu_indices(modulus, modulus, dtype=torch.long).T
    targets = operands.sum(dim=1, keepdim=True) % modulus
    return torch.cat((operands, targets), dim=1)


def split_dataset(dataset: Tensor, train_fraction: float) -> tuple[Tensor, Tensor]:
    """Shuffle rows and return (train, test), rounding the train count down."""
    if not 0 <= train_fraction <= 1:
        raise ValueError('train_fraction must be between 0 and 1')

    train_count = int(len(dataset) * train_fraction)
    shuffled = dataset[torch.randperm(len(dataset), device=dataset.device)]
    return shuffled[:train_count], shuffled[train_count:]
