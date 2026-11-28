import torch
from torch import Tensor


def embedding_dft(embedding: Tensor) -> Tensor:
    """Transform a (modulus, embedding_dim) matrix along its residue axis."""
    if embedding.ndim != 2 or embedding.shape[0] == 0:
        raise ValueError("embedding must be a matrix with at least one residue")

    coefficients = torch.fft.rfft(embedding, dim=0)
    # DC and, for even lengths, Nyquist are their own conjugate partners.
    paired_end = (embedding.shape[0] + 1) // 2
    coefficients[1:paired_end] *= 2
    return coefficients


def power_spectrum(coefficients: Tensor) -> Tensor:
    """Return normalized power for FFT bins 1 onward, omitting DC."""
    power = coefficients[1:].abs().square().sum(dim=1)
    total = power.sum()
    return power / torch.where(total == 0, 1, total)
