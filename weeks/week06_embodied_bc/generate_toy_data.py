from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate toy trajectories for week 6.")
    parser.add_argument("--output", default="data/toy_trajectories.json")
    parser.add_argument("--num-trajectories", type=int, default=24)
    parser.add_argument("--steps-per-trajectory", type=int, default=12)
    parser.add_argument("--seed", type=int, default=7)
    return parser.parse_args()


def scripted_policy(observation: List[float]) -> List[float]:
    x, y, vx, vy = observation
    action_x = -0.8 * x - 0.25 * vx + 0.05 * y
    action_y = -0.7 * y - 0.20 * vy - 0.04 * x
    return [action_x, action_y]


def rollout_trajectory(rng: random.Random, steps: int, trajectory_id: int) -> dict:
    x = rng.uniform(-1.0, 1.0)
    y = rng.uniform(-1.0, 1.0)
    vx = rng.uniform(-0.3, 0.3)
    vy = rng.uniform(-0.3, 0.3)
    dt = 0.1

    observations = []
    actions = []
    for _ in range(steps):
        observation = [round(x, 4), round(y, 4), round(vx, 4), round(vy, 4)]
        action = scripted_policy(observation)
        observations.append(observation)
        actions.append([round(action[0], 4), round(action[1], 4)])

        vx += action[0] * dt
        vy += action[1] * dt
        x += vx * dt
        y += vy * dt

    return {
        "trajectory_id": trajectory_id,
        "observations": observations,
        "actions": actions,
    }


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)
    trajectories = [
        rollout_trajectory(rng, args.steps_per_trajectory, trajectory_id=index)
        for index in range(args.num_trajectories)
    ]

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(trajectories, handle, indent=2)

    print(f"Saved {len(trajectories)} trajectories to {output_path}")


if __name__ == "__main__":
    main()

