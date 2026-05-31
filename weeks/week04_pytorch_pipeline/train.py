from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Tuple

try:
    import numpy as np
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset, random_split
except ImportError as exc:
    raise SystemExit("This script needs numpy and torch. Install them with: pip install -r requirements.txt") from exc


class ToyClassifier(nn.Module):
    def __init__(self, input_dim: int = 4, hidden_dim: int = 32, num_classes: int = 3) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Week 4 PyTorch training pipeline.")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--save-path", default="checkpoints/toy_classifier.pt")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_dataset(num_samples: int = 900) -> TensorDataset:
    features = torch.randn(num_samples, 4)
    score_a = features[:, 0] + 0.4 * features[:, 1] - 0.3 * features[:, 2]
    score_b = -0.6 * features[:, 0] + features[:, 2] + 0.2 * features[:, 3]
    score_c = 0.3 * features[:, 0] - 0.2 * features[:, 1] + 0.8 * features[:, 3]
    scores = torch.stack([score_a, score_b, score_c], dim=1)
    labels = scores.argmax(dim=1)
    return TensorDataset(features, labels)


def build_loaders(dataset: TensorDataset, batch_size: int) -> Tuple[DataLoader, DataLoader]:
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)
    return train_loader, val_loader


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    for features, labels in loader:
        features = features.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        logits = model(features)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * features.size(0)

    return total_loss / len(loader.dataset)


def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device) -> Tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_correct = 0

    with torch.no_grad():
        for features, labels in loader:
            features = features.to(device)
            labels = labels.to(device)
            logits = model(features)
            loss = criterion(logits, labels)

            total_loss += loss.item() * features.size(0)
            total_correct += (logits.argmax(dim=1) == labels).sum().item()

    avg_loss = total_loss / len(loader.dataset)
    accuracy = total_correct / len(loader.dataset)
    return avg_loss, accuracy


def save_checkpoint(path: Path, model: nn.Module, args: argparse.Namespace) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "hidden_dim": args.hidden_dim,
        },
        path,
    )


def load_model(path: Path, device: torch.device) -> nn.Module:
    payload = torch.load(path, map_location=device)
    model = ToyClassifier(hidden_dim=payload["hidden_dim"])
    model.load_state_dict(payload["model_state"])
    model.to(device)
    return model


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cpu")

    dataset = build_dataset()
    train_loader, val_loader = build_loaders(dataset, args.batch_size)

    model = ToyClassifier(hidden_dim=args.hidden_dim).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        print(
            f"epoch={epoch:02d} train_loss={train_loss:.4f} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.3f}"
        )

    save_path = Path(args.save_path)
    save_checkpoint(save_path, model, args)
    print(f"Saved checkpoint to {save_path}")

    reloaded_model = load_model(save_path, device)
    reload_loss, reload_acc = evaluate(reloaded_model, val_loader, criterion, device)
    print(f"Reloaded model metrics: val_loss={reload_loss:.4f} val_acc={reload_acc:.3f}")


if __name__ == "__main__":
    main()

