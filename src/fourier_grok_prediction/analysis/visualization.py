from collections.abc import Sequence

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.ticker import MaxNLocator, PercentFormatter


MetricSeries = tuple[Sequence[int], Sequence[float]]


def _plot_metric(
    steps: Sequence[int],
    values: Sequence[float],
    ylabel: str,
    ax: Axes | None,
    evaluation: MetricSeries | None = None,
) -> Axes:
    if ax is None:
        _, ax = plt.subplots()

    ax.plot(steps, values, marker='.' if len(steps) == 1 else None, label='Training')
    if evaluation is not None:
        eval_steps, eval_values = evaluation
        ax.plot(eval_steps, eval_values, marker='.', label='Evaluation')
        ax.legend()

    ax.set(xlabel='Training step', ylabel=ylabel)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(axis='y', alpha=0.25)
    return ax


def plot_accuracy(
    steps: Sequence[int],
    accuracy: Sequence[float],
    *,
    evaluation: MetricSeries | None = None,
    ax: Axes | None = None,
) -> Axes:
    """Plot training accuracy fractions and optional (eval_steps, eval_accuracy)."""
    ax = _plot_metric(steps, accuracy, 'Accuracy', ax, evaluation)
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    return ax


def plot_loss(
    steps: Sequence[int],
    loss: Sequence[float],
    *,
    evaluation: MetricSeries | None = None,
    ax: Axes | None = None,
) -> Axes:
    """Plot training loss and optional (eval_steps, eval_loss)."""
    return _plot_metric(steps, loss, 'Loss', ax, evaluation)


def plot_energy_concentration(
    steps: Sequence[int], concentration: Sequence[float], *, ax: Axes | None = None
) -> Axes:
    """Plot the fraction of non-DC power in the top frequency bins."""
    ax = _plot_metric(steps, concentration, 'Top-k spectral energy concentration', ax)
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    return ax


def plot_spectral_entropy(
    steps: Sequence[int], entropy: Sequence[float], *, ax: Axes | None = None
) -> Axes:
    """Plot normalized spectral entropy at the supplied training steps."""
    return _plot_metric(steps, entropy, 'Normalized spectral entropy', ax)
