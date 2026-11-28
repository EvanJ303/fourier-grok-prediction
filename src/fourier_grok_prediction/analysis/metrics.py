import json
import math
from pathlib import Path

import torch
from torch import Tensor


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[3] / "config.json"


def top_k_frequencies(
    spectrum: Tensor, config_path: str | Path = DEFAULT_CONFIG_PATH
) -> Tensor:
    """Return original FFT bin numbers ranked by power in a DC-free spectrum."""
    with Path(config_path).open(encoding="utf-8") as config_file:
        k = json.load(config_file)["analysis"]["top_k"]
    if type(k) is not int or k <= 0:
        raise ValueError("analysis.top_k must be a positive integer")

    return spectrum.topk(min(k, spectrum.numel())).indices + 1


def top_k_spectral_energy_concentration(
    spectrum: Tensor, config_path: str | Path = DEFAULT_CONFIG_PATH
) -> Tensor:
    """Return the fraction of non-DC power in the configured top bins."""
    frequencies = top_k_frequencies(spectrum, config_path)
    return spectrum[frequencies - 1].sum()


def normalized_spectral_entropy(spectrum: Tensor) -> Tensor:
    """Normalize Shannon entropy by log(non-DC bin count), with zero for 0 or 1 bin."""
    bin_count = spectrum.numel()
    if bin_count <= 1:
        return spectrum.new_zeros(())

    # Use log(1) for zero-power bins so their entropy contribution is zero.
    log_power = torch.where(spectrum == 0, 1, spectrum).log()
    entropy = -(spectrum * log_power).sum() / math.log(bin_count)
    return entropy.clamp(0, 1)
