import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use('Agg')

from fourier_grok_prediction.analysis import (
    METRIC_PLOTS,
    plot_grokking_times,
    plot_trials,
)


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[1] / 'config.json'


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
    performance_dir = results_dir / 'performance'
    fourier_dir = results_dir / 'fourier-prediction'
    loss_prediction_dir = results_dir / 'loss-prediction'
    combined_prediction_dir = results_dir / 'combined-prediction'
    performance_dir.mkdir(parents=True, exist_ok=True)
    fourier_dir.mkdir(parents=True, exist_ok=True)
    loss_prediction_dir.mkdir(parents=True, exist_ok=True)
    combined_prediction_dir.mkdir(parents=True, exist_ok=True)
    plot_trials(trials, performance_dir)
    plot_grokking_times(
        trials, fourier_dir, loss_prediction_dir, combined_prediction_dir,
        analysis['grokking_accuracy_threshold'],
        analysis['spectral_emergence_threshold'], early_step,
        performance_dir=performance_dir,
    )
    print(f'Saved plots for {len(trials)} trials to {results_dir}')


if __name__ == '__main__':
    main()
