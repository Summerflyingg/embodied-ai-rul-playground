from __future__ import annotations

import json
from pathlib import Path
from typing import List, Tuple

try:
    import torch
    from torch.utils.data import Dataset
except ImportError as exc:
    raise SystemExit("This script needs torch. Install it with: pip install -r requirements.txt") from exc


def load_trajectories(path: Path) -> List[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def flatten_trajectory_pairs(trajectories: List[dict]) -> List[Tuple[List[float], List[float]]]:
    pairs: List[Tuple[List[float], List[float]]] = []
    for trajectory in trajectories:
        observations = trajectory["observations"]
        actions = trajectory["actions"]
        if len(observations) != len(actions):
            raise ValueError("Observations and actions must have the same length.")
        pairs.extend(zip(observations, actions))
    return pairs


class TrajectoryDataset(Dataset):
    def __init__(self, json_path: str) -> None:
        trajectories = load_trajectories(Path(json_path))
        self.samples = flatten_trajectory_pairs(trajectories)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        observation, action = self.samples[index]
        return torch.tensor(observation, dtype=torch.float32), torch.tensor(action, dtype=torch.float32)

