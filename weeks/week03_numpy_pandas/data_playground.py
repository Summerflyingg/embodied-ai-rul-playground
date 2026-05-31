from __future__ import annotations

import argparse

import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Week 3 NumPy and pandas playground.")
    parser.add_argument("--csv-path", default="data/state_action_reward.csv")
    return parser.parse_args()


def array_basics() -> None:
    features = np.array([[1.0, 0.2, -0.3], [0.5, -0.7, 0.8], [1.2, 0.0, 0.4]])
    print("=== Array Basics ===")
    print("features:\n", features)
    print("shape:", features.shape)
    print("dtype:", features.dtype)
    print("first row:", features[0])
    print("last column:", features[:, -1])
    print()


def shape_and_axis_demo() -> None:
    batch = np.arange(24).reshape(2, 3, 4)
    print("=== Shape and Axis Demo ===")
    print("batch shape:", batch.shape)
    print("mean over axis 0:\n", batch.mean(axis=0))
    print("mean over axis 1:\n", batch.mean(axis=1))
    print("flattened shape:", batch.reshape(-1, 4).shape)
    print()


def broadcasting_demo() -> None:
    obs = np.array([[0.2, 0.6], [0.4, 0.1], [0.9, 0.3]])
    mean = obs.mean(axis=0, keepdims=True)
    std = obs.std(axis=0, keepdims=True) + 1e-8
    normalized = (obs - mean) / std
    print("=== Broadcasting Demo ===")
    print("obs:\n", obs)
    print("mean shape:", mean.shape)
    print("normalized:\n", normalized)
    print()


def pandas_demo(csv_path: str) -> None:
    frame = pd.read_csv(csv_path)
    print("=== pandas Demo ===")
    print(frame.head())
    print("\nreward mean by episode:")
    print(frame.groupby("episode")["reward"].mean())
    print("\nmean reward:", frame["reward"].mean())
    print()


def linear_regression_demo(epochs: int = 200, lr: float = 0.2) -> None:
    x = np.linspace(-1, 1, 100).reshape(-1, 1)
    noise = np.random.default_rng(7).normal(0.0, 0.08, size=(100, 1))
    y = 3.0 * x + 0.8 + noise

    weight = np.zeros((1, 1))
    bias = 0.0

    print("=== NumPy Linear Regression ===")
    for step in range(epochs):
        prediction = x @ weight + bias
        error = prediction - y
        loss = np.mean(error ** 2)

        grad_weight = 2 * np.mean(error * x)
        grad_bias = 2 * np.mean(error)

        weight -= lr * grad_weight
        bias -= lr * grad_bias

        if step % 50 == 0 or step == epochs - 1:
            print(f"step={step:03d} loss={loss:.6f} weight={weight.item():.4f} bias={bias:.4f}")
    print()


def main() -> None:
    args = parse_args()
    np.set_printoptions(precision=3, suppress=True)
    array_basics()
    shape_and_axis_demo()
    broadcasting_demo()
    pandas_demo(args.csv_path)
    linear_regression_demo()


if __name__ == "__main__":
    main()

