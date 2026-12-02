import json
from collections import deque
from itertools import islice
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[3] / 'config.json'


class Trainer:
    def __init__(
        self, model, train_dataset, test_dataset, batch_size=None, checkpoint_path=None,
        *, config_path: str | Path = DEFAULT_CONFIG_PATH,
        evaluate_during_training: bool = True,
    ):
        if checkpoint_path is None:
            raise TypeError('checkpoint_path is required')
        with Path(config_path).open(encoding='utf-8') as config_file:
            training_config = json.load(config_file)['training']
        metrics_window = training_config['metrics_window']
        if type(metrics_window) is not int or metrics_window < 1:
            raise ValueError('training.metrics_window must be a positive integer')
        if batch_size is None:
            batch_size = training_config['batch_size']

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        self.model = model.to(self.device)
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=training_config.get('learning_rate'),
            weight_decay=training_config.get('weight_decay'),
        )

        if isinstance(train_dataset, torch.Tensor):
            train_dataset = TensorDataset(train_dataset[:, :2], train_dataset[:, 2])
        if isinstance(test_dataset, torch.Tensor):
            test_dataset = TensorDataset(test_dataset[:, :2], test_dataset[:, 2])
        if len(train_dataset) == 0:
            raise ValueError('train_dataset must contain at least one row')

        self.train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        self.test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

        self.checkpoint_path = Path(checkpoint_path)
        self._train_metrics = deque(maxlen=metrics_window)
        self._evaluate_during_training = evaluate_during_training
        self.step = 0
        self.train_loss = None
        self.train_accuracy = None
        self.eval_loss = None
        self.eval_accuracy = None
        self.eval_step = None

    def train_step(self, inputs, targets):
        inputs, targets = inputs.to(self.device), targets.to(self.device)
        self.optimizer.zero_grad()
        logits = self.model(inputs)

        loss = F.cross_entropy(logits, targets)
        loss.backward()

        self.optimizer.step()
        accuracy = (logits.detach().argmax(dim=-1) == targets).float().mean().item()
        self._train_metrics.append((loss.item(), accuracy))
        losses, accuracies = zip(*self._train_metrics)
        self.train_loss = sum(losses) / len(losses)
        self.train_accuracy = sum(accuracies) / len(accuracies)
        self.step += 1
        if self._evaluate_during_training and self.step % self._train_metrics.maxlen == 0:
            self.evaluate_test_set()

    @torch.no_grad()
    def eval(self, inputs, targets):
        return self._eval_batch(inputs, targets)[0]

    def _eval_batch(self, inputs, targets):
        logits = self.model(inputs)
        return F.cross_entropy(logits, targets), logits

    @torch.no_grad()
    def evaluate_test_set(self):
        was_training = self.model.training
        self.model.eval()
        total_loss = 0.0
        total_correct = 0
        total_examples = 0
        try:
            for inputs, targets in self.test_loader:
                inputs, targets = inputs.to(self.device), targets.to(self.device)
                loss, logits = self._eval_batch(inputs, targets)
                batch_size = targets.size(0)
                total_loss += loss.item() * batch_size
                total_correct += (logits.argmax(dim=-1) == targets).sum().item()
                total_examples += batch_size
        finally:
            self.model.train(was_training)

        if total_examples:
            self.eval_loss = total_loss / total_examples
            self.eval_accuracy = total_correct / total_examples
            self.eval_step = self.step
            print(f'Step {self.step}, Test Loss: {self.eval_loss:.4f}, Test Accuracy: {self.eval_accuracy:.2%}')

    def train(self, num_epochs):
        for _ in range(num_epochs):
            self.train_epoch()

    def train_epoch(self, *, max_steps=None, save_checkpoint=True):
        """Train for one pass over the dataset, optionally capped by steps."""
        self.model.train()
        for inputs, targets in islice(self.train_loader, max_steps):
            self.train_step(inputs, targets)
        if save_checkpoint:
            self.save_checkpoint()

    def save_checkpoint(self):
        self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = self.checkpoint_path.with_suffix(
            self.checkpoint_path.suffix + '.tmp'
        )
        try:
            torch.save(self.model.state_dict(), temporary_path)
            temporary_path.replace(self.checkpoint_path)
        finally:
            temporary_path.unlink(missing_ok=True)
        print(f'Model checkpoint saved at {self.checkpoint_path}')
