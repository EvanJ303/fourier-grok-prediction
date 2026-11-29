import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

from fourier_grok_prediction.analysis import (
    embedding_dft,
    normalized_spectral_entropy,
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


def run_trial(config_path, trials_dir, num_steps, train_fraction):
    model = BilinearMLP(config_path)
    train_dataset, test_dataset = split_dataset(
        generate_dataset(model.modulus), train_fraction
    )
    if len(train_dataset) == 0 or len(test_dataset) == 0:
        raise ValueError('training.train_fraction must leave both datasets nonempty')

    timestamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
    run_dir = trials_dir / timestamp
    trainer = Trainer(
        model, train_dataset, test_dataset,
        checkpoint_path=run_dir / 'model_checkpoint.pt', config_path=config_path,
        evaluate_during_training=False,
    )
    run_dir.mkdir(parents=True)
    print(f'Saving training run to {run_dir}', flush=True)

    with (run_dir / 'metrics').open('w', encoding='utf-8', newline='') as metrics_file:
        writer = csv.writer(metrics_file)
        writer.writerow((
            'epoch', 'step', 'train_accuracy', 'eval_accuracy', 'train_loss',
            'eval_loss', 'top_k_spectral_energy_concentration', 'normalized_spectral_entropy',
        ))
        metrics_file.flush()
        epoch = 0
        while trainer.step < num_steps:
            epoch += 1
            trainer.train_epoch(
                max_steps=num_steps - trainer.step, save_checkpoint=False,
            )
            trainer.evaluate_test_set()

            spectrum = power_spectrum(embedding_dft(model.embedding.weight.detach()))
            writer.writerow((
                epoch, trainer.step, trainer.train_accuracy, trainer.eval_accuracy,
                trainer.train_loss, trainer.eval_loss,
                top_k_spectral_energy_concentration(spectrum, config_path).item(),
                normalized_spectral_entropy(spectrum).item(),
            ))
            metrics_file.flush()

    trainer.save_checkpoint()


def main():
    parser = argparse.ArgumentParser(description='Train the modular addition model.')
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG_PATH)
    config_path = parser.parse_args().config.resolve()
    with config_path.open(encoding='utf-8') as config_file:
        training = json.load(config_file)['training']

    num_steps = training.get('num_steps')
    if type(num_steps) is not int or num_steps < 1:
        raise ValueError('training.num_steps must be a positive integer')
    num_trials = training.get('num_trials', 1)
    if type(num_trials) is not int or num_trials < 1:
        raise ValueError('training.num_trials must be a positive integer')
    if not training['data_path'].strip():
        raise ValueError('training.data_path must specify an output directory')

    trials_dir = config_path.parent / training['data_path'] / 'trials'
    train_fraction = training.get('train_fraction', 0.5)
    for trial in range(1, num_trials + 1):
        print(f'Starting trial {trial} of {num_trials}', flush=True)
        run_trial(config_path, trials_dir, num_steps, train_fraction)


if __name__ == '__main__':
    main()
