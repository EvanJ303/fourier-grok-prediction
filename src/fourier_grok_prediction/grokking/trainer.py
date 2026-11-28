import json
from collections import deque
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[3] / 'config.json'


class Trainer:
    def __init__(
        self, model, optimizer, loss_fn, train_dataset, test_dataset, batch_size, checkpoint_path,
        *, config_path: str | Path = DEFAULT_CONFIG_PATH,
    ):
        with Path(config_path).open(encoding='utf-8') as config_file:
            metrics_window = json.load(config_file)['training']['metrics_window']
        if type(metrics_window) is not int or metrics_window < 1:
            raise ValueError('training.metrics_window must be a positive integer')

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        original_parameters = tuple(model.parameters())
        original_devices = tuple(param.device for param in original_parameters)
        self.model = model.to(self.device)
        self.optimizer = optimizer
        parameters = tuple(self.model.parameters())
        parameters_replaced = any(old is not new for old, new in zip(original_parameters, parameters))
        device_changed = original_devices != tuple(param.device for param in parameters)
        if parameters_replaced or device_changed:
            # Rebind parameters and let PyTorch restore optimizer state on their devices.
            replacements = dict(zip(original_parameters, parameters))
            state = optimizer.state_dict()
            for group in optimizer.param_groups:
                group['params'] = [replacements.get(param, param) for param in group['params']]
            optimizer.load_state_dict(state)
        self.loss_fn = loss_fn.to(self.device) if isinstance(loss_fn, torch.nn.Module) else loss_fn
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

        loss = self.loss_fn(logits, targets)
        loss.backward()

        self.optimizer.step()
        accuracy = (logits.detach().argmax(dim=-1) == targets).float().mean().item()
        self._train_metrics.append((loss.item(), accuracy))
        losses, accuracies = zip(*self._train_metrics)
        self.train_loss = sum(losses) / len(losses)
        self.train_accuracy = sum(accuracies) / len(accuracies)
        self.step += 1
        if self.step % self._train_metrics.maxlen == 0:
            self._evaluate_test_set()

    @torch.no_grad()
    def eval(self, inputs, targets):
        return self._eval_batch(inputs, targets)[0]

    def _eval_batch(self, inputs, targets):
        logits = self.model(inputs)
        return self.loss_fn(logits, targets), logits

    @torch.no_grad()
    def _evaluate_test_set(self):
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
        if num_epochs > 0:
            self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        for _ in range(num_epochs):
            self.model.train()
            for inputs, targets in self.train_loader:
                self.train_step(inputs, targets)

            torch.save(self.model.state_dict(), self.checkpoint_path)
            print(f'Model checkpoint saved at {self.checkpoint_path}')
