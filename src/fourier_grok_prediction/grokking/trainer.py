import torch
from torch.utils.data import DataLoader


class Trainer:
    def __init__(self, model, optimizer, loss_fn, train_dataset, test_dataset, batch_size, checkpoint_path):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        self.model = model.to(self.device)
        self.optimizer = optimizer.to(self.device)
        self.loss_fn = loss_fn.to(self.device)

        self.train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        self.test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

        self.checkpoint_path = checkpoint_path

    def train_step(self, inputs, targets):
        self.optimizer.zero_grad()
        logits = self.model(inputs)

        loss = self.loss_fn(logits, targets)
        loss.backward()

        self.optimizer.step()

    def eval(self, inputs, targets):
        with torch.no_grad():
            logits = self.model(inputs)
            loss = self.loss_fn(logits, targets)

        return loss

    def train(self, num_epochs):
        for epoch in range(num_epochs):
            self.model.train()
            for inputs, targets in self.train_loader:
                inputs, targets = inputs.to(self.device), targets.to(self.device)
                self.train_step(inputs, targets)

            self.model.eval()
            total_loss = 0.0
            with torch.no_grad():
                for inputs, targets in self.test_loader:
                    inputs, targets = inputs.to(self.device), targets.to(self.device)
                    loss = self.eval(inputs, targets)
                    total_loss += loss.item()

            avg_loss = total_loss / len(self.test_loader)
            print(f'Epoch [{epoch+1}/{num_epochs}], Test Loss: {avg_loss:.4f}')

            torch.save(self.model.state_dict(), self.checkpoint_path)
            print(f'Model checkpoint saved at {self.checkpoint_path}')
