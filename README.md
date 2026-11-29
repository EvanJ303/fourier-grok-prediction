# Fourier Grok Prediction

This project tests whether early changes in learned embeddings help predict grokking, the delayed rise in test accuracy during training on modular addition.

## Methods

Train a bilinear MLP across repeated trials and use a discrete Fourier transform to track spectral energy concentration and entropy in its learned embeddings. Measure grokking by the first recorded step that reaches a configured test accuracy threshold. Compare in-sample linear regressions using early loss metrics alone and with spectral concentration features.

## Requirements

- Python 3.13 or later
- PyTorch 2.11.0 or later and Matplotlib 3.11.2 or later
- `uv` for the commands below. The project configures PyTorch CUDA 12.8 wheels and training falls back to CPU when CUDA is unavailable.

```sh
uv sync
uv run python scripts/train.py
uv run python scripts/analyze.py
```

Both scripts use `config.json` by default.
