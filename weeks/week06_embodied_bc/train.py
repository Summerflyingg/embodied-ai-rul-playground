from __future__ import annotations

import argparse
import random
from pathlib import Path

try:
    import numpy as np
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, random_split
except ImportError as exc:
    raise SystemExit("This script needs numpy and torch. Install them with: pip install -r requirements.txt") from exc

if __package__ in (None, ""):
    import sys

    sys.path.append(str(Path(__file__).resolve().parent))
    from dataset import TrajectoryDataset
    from model import BehaviorCloningMLP
else:
    from .dataset import TrajectoryDataset
    from .model import BehaviorCloningMLP


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the week 6 behavior cloning model.")
    parser.add_argument("--data-path", default="data/toy_trajectories.json")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--save-path", default="checkpoints/bc_policy.pt")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_loaders(data_path: str, batch_size: int):
    dataset = TrajectoryDataset(data_path)
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
    return (
        DataLoader(train_dataset, batch_size=batch_size, shuffle=True),
        DataLoader(val_dataset, batch_size=batch_size),
    )


def run_epoch(model, loader, criterion, optimizer=None) -> float:
    training = optimizer is not None
    model.train(mode=training)
    total_loss = 0.0

    for observation, action in loader:
        prediction = model(observation)
        loss = criterion(prediction, action)

        if training:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        total_loss += loss.item() * observation.size(0)

    return total_loss / len(loader.dataset)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    train_loader, val_loader = build_loaders(args.data_path, args.batch_size)
    model = BehaviorCloningMLP(hidden_dim=args.hidden_dim)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    for epoch in range(1, args.epochs + 1):
        train_loss = run_epoch(model, train_loader, criterion, optimizer)
        with torch.no_grad():
            val_loss = run_epoch(model, val_loader, criterion)
        print(f"epoch={epoch:02d} train_mse={train_loss:.6f} val_mse={val_loss:.6f}")

    save_path = Path(args.save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "hidden_dim": args.hidden_dim,
        },
        save_path,
    )
    print(f"Saved checkpoint to {save_path}")


if __name__ == "__main__":
    main()

