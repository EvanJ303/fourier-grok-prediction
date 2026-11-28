import argparse
import csv
import json
import math
from bisect import bisect_left
from pathlib import Path

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[1] / 'config.json'
CONCENTRATION = 'top_k_spectral_energy_concentration'
ENTROPY = 'normalized_spectral_entropy'
METRIC_PLOTS = (
    ('accuracy', 'Accuracy', ('train_accuracy', 'eval_accuracy'), True),
    ('loss', 'Loss', ('train_loss', 'eval_loss'), False),
    ('energy_concentration', 'Top-k spectral energy concentration', (CONCENTRATION,), True),
    ('spectral_entropy', 'Normalized spectral entropy', (ENTROPY,), False),
)


def read_metrics(path):
    columns = [column for _, _, metrics, _ in METRIC_PLOTS for column in metrics]
    series = {column: [] for column in ('step', *columns)}
    with path.open(encoding='utf-8', newline='') as metrics_file:
        reader = csv.DictReader(metrics_file)
        if not set(series).issubset(reader.fieldnames or ()):
            raise ValueError(f'{path} is missing required metric columns')
        for row in reader:
            try:
                step = int(row['step'])
                values = [float(row[column]) for column in columns]
                if step < 0 or (series['step'] and step <= series['step'][-1]):
                    raise ValueError('steps must be nonnegative and strictly increasing')
                if not all(math.isfinite(value) for value in values):
                    raise ValueError('metrics must be finite')
            except (TypeError, ValueError) as error:
                raise ValueError(f'{path}, line {reader.line_num}: {error}') from error
            series['step'].append(step)
            for column, value in zip(columns, values):
                series[column].append(value)
    return series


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


def plot_grokking_times(trials, results_dir, grokking_threshold, emergence_threshold, early_step):
    comparisons = (
        ('early_spectral_concentration', f'Spectral concentration at step {early_step}', True),
        ('early_spectral_entropy', f'Normalized spectral entropy at step {early_step}', False),
        ('spectral_emergence_time', 'Spectral emergence (training step)', False),
        ('early_spectral_concentration_growth_rate',
         f'Mean concentration growth through step {early_step} (fraction per step)', False),
    )
    points = [[] for _ in comparisons]
    for _, series in trials:
        steps = series['step']
        concentration = series[CONCENTRATION]
        grokking = first_crossing(steps, series['eval_accuracy'], grokking_threshold)
        if grokking is None:
            continue
        emergence = first_crossing(steps, concentration, emergence_threshold)
        early_concentration = value_at_step(steps, concentration, early_step)
        early_entropy = value_at_step(steps, series[ENTROPY], early_step)
        growth_rate = None
        if early_concentration is not None and early_step > steps[0]:
            growth_rate = (early_concentration - concentration[0]) / (early_step - steps[0])
        for pairs, value in zip(points, (early_concentration, early_entropy, emergence, growth_rate)):
            if value is not None:
                pairs.append((value, grokking))

    for (filename, xlabel, percent), pairs in zip(comparisons, points):
        figure, ax = plt.subplots()
        if pairs:
            x, y = zip(*pairs)
            ax.scatter(x, y, alpha=0.75)
        else:
            ax.text(0.5, 0.5, 'No trials with both measurements',
                    transform=ax.transAxes, ha='center', va='center')
        ax.set(xlabel=xlabel, ylabel='Grokking time (training step)',
               title=f'{len(pairs)} of {len(trials)} trials plotted')
        if percent:
            ax.xaxis.set_major_formatter(PercentFormatter(xmax=1))
        ax.grid(alpha=0.25)
        save_plot(figure, results_dir / f'grokking_time_vs_{filename}.png')


def main():
    parser = argparse.ArgumentParser(description='Plot metrics across saved training trials.')
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG_PATH)
    config_path = parser.parse_args().config.resolve()
    with config_path.open(encoding='utf-8') as config_file:
        config = json.load(config_file)

    analysis = config['analysis']
    for key in ('grokking_accuracy_threshold', 'spectral_emergence_threshold'):
        value = analysis.get(key)
        if type(value) not in (int, float) or not 0 <= value <= 1:
            parser.error(f'analysis.{key} must be a number between 0 and 1')
    early_step = analysis.get('early_step')
    if type(early_step) is not int or early_step < 1:
        parser.error('analysis.early_step must be a positive integer')

    data_dir = config_path.parent / config['training']['data_path']
    trials_dir = data_dir / 'trials'
    trials = []
    for path in sorted(trials_dir.glob('*/metrics')):
        series = read_metrics(path)
        if series['step']:
            trials.append((path.parent.name, series))
    if not trials:
        parser.error(f'no trial metrics with recorded steps found in {trials_dir}')

    results_dir = data_dir / 'results'
    results_dir.mkdir(parents=True, exist_ok=True)
    plot_trials(trials, results_dir)
    plot_grokking_times(
        trials, results_dir, analysis['grokking_accuracy_threshold'],
        analysis['spectral_emergence_threshold'], early_step,
    )
    print(f'Saved plots for {len(trials)} trials to {results_dir}')


if __name__ == '__main__':
    main()
