import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt

from fourier_grok_prediction.analysis import (
    embedding_dft,
    normalized_spectral_entropy,
    plot_accuracy,
    plot_energy_concentration,
    plot_loss,
    plot_spectral_entropy,
    power_spectrum,
    top_k_spectral_energy_concentration,
)
from fourier_grok_prediction.grokking import (
    BilinearMLP,
    Trainer,
    generate_dataset,
    split_dataset,
)


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[1] / 'config.json'


def save_plot(ax, path):
    temporary_path = path.with_suffix('.png.tmp')
    try:
        ax.figure.savefig(temporary_path, format='png', bbox_inches='tight')
        temporary_path.replace(path)
    finally:
        plt.close(ax.figure)
        temporary_path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description='Train the modular addition model.')
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG_PATH)
    config_path = parser.parse_args().config.resolve()
    with config_path.open(encoding='utf-8') as config_file:
        training = json.load(config_file)['training']

    num_epochs = training['num_epochs']
    if type(num_epochs) is not int or num_epochs < 1:
        raise ValueError('training.num_epochs must be a positive integer')
    if not training['data_path'].strip():
        raise ValueError('training.data_path must specify an output directory')

    model = BilinearMLP(config_path)
    train_dataset, test_dataset = split_dataset(
        generate_dataset(model.modulus), training.get('train_fraction', 0.5)
    )
    if len(train_dataset) == 0 or len(test_dataset) == 0:
        raise ValueError('training.train_fraction must leave both datasets nonempty')

    timestamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
    run_dir = config_path.parent / training['data_path'] / timestamp
    plots_dir = run_dir / 'plots'
    trainer = Trainer(
        model, train_dataset, test_dataset,
        checkpoint_path=run_dir / 'model_checkpoint.pt', config_path=config_path,
    )
    plots_dir.mkdir(parents=True)
    print(f'Saving training run to {run_dir}', flush=True)

    steps = []
    train_accuracy, eval_accuracy = [], []
    train_loss, eval_loss = [], []
    concentration, entropy = [], []
    for _ in range(num_epochs):
        trainer.train(1)
        if trainer.eval_step != trainer.step:
            trainer.evaluate_test_set()

        spectrum = power_spectrum(embedding_dft(model.embedding.weight.detach()))
        steps.append(trainer.step)
        train_accuracy.append(trainer.train_accuracy)
        eval_accuracy.append(trainer.eval_accuracy)
        train_loss.append(trainer.train_loss)
        eval_loss.append(trainer.eval_loss)
        concentration.append(top_k_spectral_energy_concentration(spectrum, config_path).item())
        entropy.append(normalized_spectral_entropy(spectrum).item())

        save_plot(plot_accuracy(steps, train_accuracy, evaluation=(steps, eval_accuracy)),
                  plots_dir / 'accuracy.png')
        save_plot(plot_loss(steps, train_loss, evaluation=(steps, eval_loss)),
                  plots_dir / 'loss.png')
        save_plot(plot_energy_concentration(steps, concentration),
                  plots_dir / 'energy_concentration.png')
        save_plot(plot_spectral_entropy(steps, entropy), plots_dir / 'spectral_entropy.png')


if __name__ == '__main__':
    main()
