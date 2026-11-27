import json
from pathlib import Path

from torch import Tensor, nn


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / 'config.json'


class BilinearMLP(nn.Module):
    """Predict (a + b) % modulus from pairs of integer residue indices."""

    def __init__(self, config_path: str | Path = DEFAULT_CONFIG_PATH) -> None:
        super().__init__()
        with Path(config_path).open(encoding="utf-8") as config_file:
            config = json.load(config_file)["model"]

        self.modulus = config['modulus']
        embedding_dim = config['embedding_dim']
        hidden_dim = config['hidden_dim']
        bias = config['bias']

        self.embedding = nn.Embedding(self.modulus, embedding_dim)
        # Share the projection across operands to make addition order-independent.
        self.projection = nn.Linear(embedding_dim, hidden_dim, bias=bias)
        self.output = nn.Linear(hidden_dim, self.modulus, bias=bias)

    def forward(self, operands: Tensor) -> Tensor:
        """Map integer indices of shape (..., 2) to logits of shape (..., modulus)."""
        if operands.ndim == 0 or operands.shape[-1] != 2:
            raise ValueError('operands must have shape (..., 2)')

        projected = self.projection(self.embedding(operands))
        left, right = projected.unbind(dim=-2)
        return self.output(left * right)
