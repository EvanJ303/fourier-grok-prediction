from bisect import bisect_left
from collections.abc import Sequence
from statistics import StatisticsError, correlation

import matplotlib.pyplot as plt
import torch
from matplotlib.axes import Axes
from matplotlib.ticker import MaxNLocator, PercentFormatter


MetricSeries = tuple[Sequence[int], Sequence[float]]
CONCENTRATION = 'top_k_spectral_energy_concentration'
ENTROPY = 'normalized_spectral_entropy'
METRIC_PLOTS = (
    ('accuracy', 'Accuracy', ('train_accuracy', 'eval_accuracy'), True),
    ('loss', 'Loss', ('train_loss', 'eval_loss'), False),
    ('energy_concentration', 'Top-k spectral energy concentration', (CONCENTRATION,), True),
    ('spectral_entropy', 'Normalized spectral entropy', (ENTROPY,), False),
)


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


def first_crossing(steps, values, threshold):
    return next((step for step, value in zip(steps, values) if value >= threshold), None)


def value_at_step(steps, values, step):
    index = bisect_left(steps, step)
    if index < len(steps) and steps[index] == step:
        return values[index]
    if index == 0 or index == len(steps):
        return None
    fraction = (step - steps[index - 1]) / (steps[index] - steps[index - 1])
    return values[index - 1] + fraction * (values[index] - values[index - 1])


def save_plot(figure, path):
    try:
        figure.savefig(path, dpi=150, bbox_inches='tight')
    finally:
        plt.close(figure)


def plot_trials(trials, results_dir):
    for filename, ylabel, columns, percent in METRIC_PLOTS:
        figure, ax = plt.subplots()
        for name, series in trials:
            line, = ax.plot(series['step'], series[columns[0]], label=name, marker='.',
                            markersize=2)
            if len(columns) == 2:
                ax.plot(series['step'], series[columns[1]], '--', color=line.get_color(),
                        marker='.', markersize=2)
        ax.set(xlabel='Training step', ylabel=ylabel)
        if len(columns) == 2:
            ax.set_title('Solid = training, dashed = evaluation')
        if percent:
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
        ax.grid(alpha=0.25)
        ax.legend(title='Trial', loc='upper left', bbox_to_anchor=(1.02, 1))
        save_plot(figure, results_dir / f'{filename}.png')


def _pearson_label(x, y):
    try:
        return f"Pearson's r = {correlation(x, y):.3f}"
    except StatisticsError:
        return "Pearson's r undefined"


def plot_grokking_times(
    trials,
    fourier_dir,
    loss_prediction_dir,
    combined_prediction_dir,
    grokking_threshold,
    emergence_threshold,
    early_step,
):
    comparisons = (
        (fourier_dir, 'early_spectral_concentration',
         f'Spectral concentration at step {early_step}', True),
        (fourier_dir, 'early_spectral_entropy',
         f'Normalized spectral entropy at step {early_step}', False),
        (fourier_dir, 'spectral_emergence_time', 'Spectral emergence (training step)', False),
        (fourier_dir, 'early_spectral_concentration_growth_rate',
         f'Mean concentration growth through step {early_step} (fraction per step)', False),
        (loss_prediction_dir, 'early_eval_loss', f'Evaluation loss at step {early_step}', False),
        (loss_prediction_dir, 'early_eval_loss_rate_of_change',
         f'Mean evaluation loss change through step {early_step} (loss per step)', False),
        (loss_prediction_dir, 'early_train_loss', f'Training loss at step {early_step}', False),
        (loss_prediction_dir, 'early_train_loss_rate_of_change',
         f'Mean training loss change through step {early_step} (loss per step)', False),
    )
    points = [[] for _ in comparisons]
    regression_rows = []
    actual_times = []
    for _, series in trials:
        steps = series['step']
        concentration = series[CONCENTRATION]
        grokking = first_crossing(steps, series['eval_accuracy'], grokking_threshold)
        if grokking is None:
            continue
        emergence = first_crossing(steps, concentration, emergence_threshold)
        early_concentration = value_at_step(steps, concentration, early_step)
        early_entropy = value_at_step(steps, series[ENTROPY], early_step)
        elapsed_steps = early_step - steps[0]
        growth_rate = None
        if early_concentration is not None and elapsed_steps > 0:
            growth_rate = (early_concentration - concentration[0]) / elapsed_steps
        loss_features = []
        for column in ('eval_loss', 'train_loss'):
            loss = series[column]
            early_loss = value_at_step(steps, loss, early_step)
            loss_rate = None
            if early_loss is not None and elapsed_steps > 0:
                loss_rate = (early_loss - loss[0]) / elapsed_steps
            loss_features.extend((early_loss, loss_rate))
        values = (early_concentration, early_entropy, emergence, growth_rate, *loss_features)
        for pairs, value in zip(points, values):
            if value is not None:
                pairs.append((value, grokking))
        regression_features = (*loss_features, early_concentration, growth_rate)
        if all(value is not None for value in regression_features):
            regression_rows.append(regression_features)
            actual_times.append(grokking)

    for (output_dir, filename, xlabel, percent), pairs in zip(comparisons, points):
        figure, ax = plt.subplots()
        x, y = zip(*pairs) if pairs else ((), ())
        if pairs:
            ax.scatter(x, y, alpha=0.75)
        else:
            ax.text(0.5, 0.5, 'No trials with both measurements',
                    transform=ax.transAxes, ha='center', va='center')
        ax.set(xlabel=xlabel, ylabel='Grokking time (training step)',
               title=f'{len(pairs)} of {len(trials)} trials plotted · {_pearson_label(x, y)}')
        if percent:
            ax.xaxis.set_major_formatter(PercentFormatter(xmax=1))
        ax.grid(alpha=0.25)
        save_plot(figure, output_dir / f'grokking_time_vs_{filename}.png')

    plot_combined_predictions(regression_rows, actual_times, combined_prediction_dir)


def plot_combined_predictions(rows, actual_times, output_dir):
    models = (
        ('loss', 'Loss metrics', 4),
        ('loss_and_spectral_concentration', 'Loss and spectral concentration metrics', 6),
    )
    for filename, label, feature_count in models:
        figure, ax = plt.subplots()
        predicted_times = []
        if rows:
            features = torch.tensor(rows, dtype=torch.float64)[:, :feature_count]
            actual = torch.tensor(actual_times, dtype=torch.float64)
            design = torch.cat((torch.ones_like(actual[:, None]), features), dim=1)
            coefficients = torch.linalg.lstsq(design, actual, driver='gelsd').solution
            predicted = design @ coefficients
            predicted_times = predicted.tolist()
            ax.scatter(actual_times, predicted_times, alpha=0.75)
            lower = min(actual.min().item(), predicted.min().item())
            upper = max(actual.max().item(), predicted.max().item())
            ax.plot([lower, upper], [lower, upper], '--', color='gray')
            ax.set_aspect('equal', adjustable='box')
        else:
            ax.text(0.5, 0.5, 'No trials with grokking time and complete early metrics',
                    transform=ax.transAxes, ha='center', va='center', wrap=True)
        ax.set(xlabel='Actual grokking time (training step)',
               ylabel='Predicted grokking time (training step)',
               title=f'{label}\nIn-sample linear regression ({len(rows)} trials)'
                     f' · {_pearson_label(actual_times, predicted_times)}')
        ax.grid(alpha=0.25)
        save_plot(figure, output_dir / f'predicted_vs_actual_grokking_time_{filename}.png')
