from __future__ import annotations

import argparse
from pathlib import Path

try:
    import torch
except ImportError as exc:
    raise SystemExit("This script needs torch. Install it with: pip install -r requirements.txt") from exc

if __package__ in (None, ""):
    import sys

    sys.path.append(str(Path(__file__).resolve().parent))
    from dataset import TrajectoryDataset
    from model import BehaviorCloningMLP
else:
    from .dataset import TrajectoryDataset
    from .model import BehaviorCloningMLP


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the week 6 behavior cloning model.")
    parser.add_argument("--data-path", default="data/toy_trajectories.json")
    parser.add_argument("--checkpoint", default="checkpoints/bc_policy.pt")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset = TrajectoryDataset(args.data_path)

    checkpoint = torch.load(Path(args.checkpoint), map_location="cpu")
    model = BehaviorCloningMLP(hidden_dim=checkpoint["hidden_dim"])
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    criterion = torch.nn.MSELoss()
    observations = []
    actions = []
    for index in range(min(12, len(dataset))):
        observation, action = dataset[index]
        observations.append(observation)
        actions.append(action)

    batch_obs = torch.stack(observations)
    batch_actions = torch.stack(actions)
    with torch.no_grad():
        predictions = model(batch_obs)
        mse = criterion(predictions, batch_actions).item()

    print(f"Mini-batch MSE: {mse:.6f}")
    print("\nExample predictions:")
    for index in range(min(5, len(predictions))):
        print(
            f"obs={batch_obs[index].tolist()} "
            f"target={batch_actions[index].tolist()} "
            f"pred={predictions[index].tolist()}"
        )


if __name__ == "__main__":
    main()

