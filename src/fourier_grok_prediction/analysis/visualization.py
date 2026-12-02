from bisect import bisect_left
from collections.abc import Sequence
from statistics import StatisticsError, correlation, mean, median

import matplotlib.pyplot as plt
import torch
from matplotlib.axes import Axes
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter


MetricSeries = tuple[Sequence[int], Sequence[float]]
CONCENTRATION = 'top_k_spectral_energy_concentration'
ENTROPY = 'normalized_spectral_entropy'
TRAIN_COLOR = '#215C8D'
TEST_COLOR = '#A94719'
SPECTRAL_COLOR = '#196D63'
METRIC_PLOTS = (
    ('accuracy', 'Accuracy', ('train_accuracy', 'eval_accuracy'), True),
    ('loss', 'Loss', ('train_loss', 'eval_loss'), False),
    ('energy_concentration', 'Top-k spectral energy concentration', (CONCENTRATION,), True),
    ('spectral_entropy', 'Normalized spectral entropy', (ENTROPY,), False),
)


def _figure():
    return plt.subplots(figsize=(4.6, 3.3), layout='constrained')


def _style_axes(ax: Axes) -> None:
    ax.set_axisbelow(True)
    ax.spines[['top', 'right']].set_visible(False)
    for spine in ('bottom', 'left'):
        ax.spines[spine].set_color('#68727C')
        ax.spines[spine].set_linewidth(0.7)
    ax.tick_params(labelsize=9, length=3, width=0.7)
    ax.grid(axis='y', color='#DCE1E6', linewidth=0.6)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))


def _plot_metric(
    steps: Sequence[int],
    values: Sequence[float],
    ylabel: str,
    ax: Axes | None,
    evaluation: MetricSeries | None = None,
    *,
    color: str = TRAIN_COLOR,
) -> Axes:
    if ax is None:
        _, ax = _figure()

    ax.plot(steps, values, color=color, linewidth=1.6,
            marker='o' if len(steps) == 1 else None, label='Training')
    if evaluation is not None:
        eval_steps, eval_values = evaluation
        ax.plot(eval_steps, eval_values, '--', color=TEST_COLOR, linewidth=1.6,
                marker='o' if len(eval_steps) == 1 else None, label='Test')
        ax.legend(frameon=False, fontsize=9)

    _style_axes(ax)
    ax.set(xlabel='Training step', ylabel=ylabel)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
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
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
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
    ax = _plot_metric(steps, concentration, 'Top-k spectral energy concentration',
                      ax, color=SPECTRAL_COLOR)
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    return ax


def plot_spectral_entropy(
    steps: Sequence[int], entropy: Sequence[float], *, ax: Axes | None = None
) -> Axes:
    """Plot normalized spectral entropy at the supplied training steps."""
    ax = _plot_metric(steps, entropy, 'Normalized spectral entropy',
                      ax, color=SPECTRAL_COLOR)
    ax.set_ylim(0, 1)
    return ax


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
        with plt.rc_context({'pdf.fonttype': 42}):
            figure.savefig(path, facecolor='white')
    finally:
        plt.close(figure)


def plot_trials(trials, results_dir):
    step_sets = [set(series['step']) for _, series in trials]
    common_steps = sorted(set.intersection(*step_sets)) if step_sets else []
    for filename, ylabel, columns, percent in METRIC_PLOTS:
        figure, ax = _figure()
        _style_axes(ax)
        styles = ((TRAIN_COLOR, '-', 'Training'), (TEST_COLOR, '--', 'Test'))
        if len(columns) == 1:
            styles = ((SPECTRAL_COLOR, '-', 'Across trials'),)
        handles = []
        for column, (color, linestyle, label) in zip(columns, styles):
            values_by_trial = [dict(zip(series['step'], series[column])) for _, series in trials]
            for _, series in trials:
                ax.plot(series['step'], series[column], linestyle, color=color,
                        alpha=0.23, linewidth=0.9,
                        marker='o' if len(series['step']) == 1 else None, markersize=3)
            if common_steps:
                medians = [median(values[step] for values in values_by_trial)
                           for step in common_steps]
                ax.plot(common_steps, medians, linestyle, color=color, linewidth=1.8,
                        marker='o' if len(common_steps) == 1 else None, markersize=4)
            handles.append(Line2D([], [], color=color, linestyle=linestyle,
                                  linewidth=1.8, label=label))
        ax.set(xlabel='Training step', ylabel=ylabel)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        if percent or columns == (ENTROPY,):
            ax.set_ylim(0, 1)
        if percent:
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        title = f'{len(trials)} trials'
        if common_steps:
            title += ' | Median at shared steps'
        ax.set_title(title, loc='left', fontsize=9)
        if len(columns) == 2:
            ax.legend(handles=handles, frameon=False, fontsize=9)
        save_plot(figure, results_dir / f'{filename}.pdf')


def _pearson_label(x, y):
    try:
        return f"Pearson's r = {correlation(x, y):.3f}"
    except StatisticsError:
        return "Pearson's r undefined"


def _plot_time_distribution(times, trial_count, label, color, path):
    figure, ax = _figure()
    _style_axes(ax)
    if times:
        average = mean(times)
        ax.hist(times, bins='auto', color=color, edgecolor='white')
        ax.axvline(average, color='#303840', linestyle='--', linewidth=1.4,
                   label=f'Mean = {average:,.1f} steps')
        ax.legend(frameon=False, fontsize=9)
    else:
        ax.text(0.5, 0.5, 'No trials reached the threshold', transform=ax.transAxes,
                ha='center', va='center', fontsize=9)
    ax.set(xlabel=f'{label} (training step)', ylabel='Trials')
    ax.set_title(f'{len(times)} of {trial_count} trials reached the threshold',
                 loc='left', fontsize=9)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    save_plot(figure, path)


def _plot_points(ax, x, y, empty_label):
    if len(x):
        ax.scatter(x, y, s=30, color=TRAIN_COLOR, alpha=0.8,
                   edgecolors='white', linewidths=0.45, zorder=3)
    else:
        ax.text(0.5, 0.5, empty_label, transform=ax.transAxes,
                ha='center', va='center', fontsize=9)


def _plot_spectral_correlation(trials, fourier_dir):
    entropy = [value for _, series in trials for value in series[ENTROPY]]
    concentration = [value for _, series in trials for value in series[CONCENTRATION]]
    figure, ax = _figure()
    _style_axes(ax)
    ax.scatter(entropy, concentration, s=12, color=SPECTRAL_COLOR, alpha=0.35,
               edgecolors='none', rasterized=True)
    ax.set(xlabel='Normalized spectral entropy',
           ylabel='Top-k spectral energy concentration')
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.set_title(f'{len(entropy):,} checkpoints across {len(trials)} trials\n'
                 f'{_pearson_label(entropy, concentration)}', loc='left', fontsize=9)
    save_plot(figure, fourier_dir / 'spectral_concentration_vs_entropy.pdf')


def plot_grokking_times(
    trials,
    fourier_dir,
    loss_prediction_dir,
    combined_prediction_dir,
    grokking_threshold,
    emergence_threshold,
    early_step,
    *,
    performance_dir=None,
):
    comparisons = (
        (fourier_dir, 'early_spectral_concentration',
         f'Spectral concentration at step {early_step}', True),
        (fourier_dir, 'early_spectral_entropy',
         f'Normalized spectral entropy at step {early_step}', False),
        (fourier_dir, 'spectral_emergence_time', 'Spectral emergence (training step)', False),
        (fourier_dir, 'early_spectral_concentration_growth_rate',
         f'Mean concentration change through step {early_step}\n(fraction per step)', False),
        (loss_prediction_dir, 'early_eval_loss', f'Test loss at step {early_step}', False),
        (loss_prediction_dir, 'early_eval_loss_rate_of_change',
         f'Mean test loss change through step {early_step}\n(loss per step)', False),
        (loss_prediction_dir, 'early_train_loss', f'Training loss at step {early_step}', False),
        (loss_prediction_dir, 'early_train_loss_rate_of_change',
         f'Mean training loss change through step {early_step}\n(loss per step)', False),
    )
    points = [[] for _ in comparisons]
    regression_rows = []
    actual_times = []
    emergence_times = []
    grokking_times = []
    for _, series in trials:
        steps = series['step']
        concentration = series[CONCENTRATION]
        emergence = first_crossing(steps, concentration, emergence_threshold)
        if emergence is not None:
            emergence_times.append(emergence)
        grokking = first_crossing(steps, series['eval_accuracy'], grokking_threshold)
        if grokking is None:
            continue
        grokking_times.append(grokking)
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
        figure, ax = _figure()
        _style_axes(ax)
        x, y = zip(*pairs) if pairs else ((), ())
        _plot_points(ax, x, y, 'No trials with both measurements')
        ax.set(xlabel=xlabel, ylabel='Grokking time (training step)')
        ax.set_title(f'{len(pairs)} of {len(trials)} trials | {_pearson_label(x, y)}',
                     loc='left', fontsize=9)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        if filename == 'spectral_emergence_time':
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        if percent:
            ax.xaxis.set_major_formatter(PercentFormatter(xmax=1))
        save_plot(figure, output_dir / f'grokking_time_vs_{filename}.pdf')

    _plot_spectral_correlation(trials, fourier_dir)
    plot_combined_predictions(regression_rows, actual_times, combined_prediction_dir)
    if performance_dir is not None:
        _plot_time_distribution(emergence_times, len(trials), 'Spectral emergence time',
                                SPECTRAL_COLOR, performance_dir / 'spectral_emergence_time.pdf')
        _plot_time_distribution(grokking_times, len(trials), 'Grokking time',
                                TRAIN_COLOR, performance_dir / 'grokking_time.pdf')


def plot_combined_predictions(rows, actual_times, output_dir):
    models = (
        ('loss', 'Loss metrics', 4),
        ('loss_and_spectral_concentration', 'Loss and spectral concentration', 6),
    )
    for filename, label, feature_count in models:
        figure, ax = _figure()
        _style_axes(ax)
        predicted_times = []
        r_squared_label = 'R² undefined'
        if rows:
            features = torch.tensor(rows, dtype=torch.float64)[:, :feature_count]
            actual = torch.tensor(actual_times, dtype=torch.float64)
            design = torch.cat((torch.ones_like(actual[:, None]), features), dim=1)
            coefficients = torch.linalg.lstsq(design, actual, driver='gelsd').solution
            predicted = design @ coefficients
            predicted_times = predicted.tolist()
            if actual.min() != actual.max():
                residual_sum = (actual - predicted).square().sum()
                total_sum = (actual - actual.mean()).square().sum()
                r_squared_label = f'R² = {1 - residual_sum / total_sum:.3f}'
            lower = min(actual.min().item(), predicted.min().item())
            upper = max(actual.max().item(), predicted.max().item())
            padding = max((upper - lower) * 0.06, 1)
            limits = (lower - padding, upper + padding)
            ax.plot(limits, limits, '--', color='#68727C', linewidth=1, label='Perfect agreement')
            ax.set(xlim=limits, ylim=limits)
            ax.set_aspect('equal', adjustable='box')
            ax.legend(frameon=False, fontsize=8, loc='upper left')
        _plot_points(ax, actual_times, predicted_times, 'No trials with complete early metrics')
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=True, prune='both'))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True, prune='both'))
        ax.set(xlabel='Actual grokking time (training step)',
               ylabel='Predicted grokking time (training step)')
        ax.set_title(f'{label}\nIn-sample fit | {len(rows)} trials | '
                     f'{_pearson_label(actual_times, predicted_times)} | {r_squared_label}',
                     loc='left', fontsize=9)
        save_plot(figure, output_dir / f'predicted_vs_actual_grokking_time_{filename}.pdf')
