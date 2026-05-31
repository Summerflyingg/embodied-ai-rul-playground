from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

try:
    import gymnasium as gym
except ImportError as exc:
    raise SystemExit("This script needs gymnasium. Install it with: pip install -r requirements.txt") from exc


ACTION_SYMBOLS = {0: "<", 1: "v", 2: ">", 3: "^"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Week 5 FrozenLake tabular Q-learning.")
    parser.add_argument("--episodes", type=int, default=3000)
    parser.add_argument("--eval-episodes", type=int, default=200)
    parser.add_argument("--learning-rate", type=float, default=0.1)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--epsilon-start", type=float, default=1.0)
    parser.add_argument("--epsilon-end", type=float, default=0.05)
    parser.add_argument("--epsilon-decay", type=float, default=0.998)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--slippery", action="store_true", help="Use the harder stochastic environment.")
    parser.add_argument("--save-path", default="outputs/frozenlake_q_table.npy")
    return parser.parse_args()


def make_env(slippery: bool):
    return gym.make("FrozenLake-v1", is_slippery=slippery)


def choose_action(q_table: np.ndarray, state: int, epsilon: float, rng: np.random.Generator) -> int:
    if rng.random() < epsilon:
        return int(rng.integers(0, q_table.shape[1]))
    return int(np.argmax(q_table[state]))


def train(args: argparse.Namespace) -> np.ndarray:
    env = make_env(args.slippery)
    rng = np.random.default_rng(args.seed)
    q_table = np.zeros((env.observation_space.n, env.action_space.n), dtype=np.float32)
    epsilon = args.epsilon_start

    reward_window = []
    for episode in range(1, args.episodes + 1):
        state, _ = env.reset(seed=args.seed + episode)
        done = False
        episode_reward = 0.0

        while not done:
            action = choose_action(q_table, state, epsilon, rng)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            best_next_value = 0.0 if done else float(np.max(q_table[next_state]))
            td_target = reward + args.gamma * best_next_value
            td_error = td_target - q_table[state, action]
            q_table[state, action] += args.learning_rate * td_error

            state = next_state
            episode_reward += reward

        epsilon = max(args.epsilon_end, epsilon * args.epsilon_decay)
        reward_window.append(episode_reward)

        if episode % 250 == 0:
            mean_reward = np.mean(reward_window[-250:])
            print(f"episode={episode:04d} epsilon={epsilon:.3f} recent_mean_reward={mean_reward:.3f}")

    env.close()
    return q_table


def evaluate(q_table: np.ndarray, eval_episodes: int, slippery: bool, seed: int) -> float:
    env = make_env(slippery)
    rewards = []
    for episode in range(eval_episodes):
        state, _ = env.reset(seed=seed + 10_000 + episode)
        done = False
        total_reward = 0.0

        while not done:
            action = int(np.argmax(q_table[state]))
            state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            total_reward += reward

        rewards.append(total_reward)

    env.close()
    return float(np.mean(rewards))


def print_policy(q_table: np.ndarray) -> None:
    print("\nGreedy policy:")
    symbols = [ACTION_SYMBOLS[int(np.argmax(row))] for row in q_table]
    for row_index in range(0, len(symbols), 4):
        print(" ".join(symbols[row_index : row_index + 4]))


def save_q_table(path: Path, q_table: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, q_table)


def main() -> None:
    args = parse_args()
    q_table = train(args)
    success_rate = evaluate(q_table, args.eval_episodes, args.slippery, args.seed)
    print(f"\nEvaluation success rate over {args.eval_episodes} episodes: {success_rate:.3f}")
    print_policy(q_table)
    save_q_table(Path(args.save_path), q_table)
    print(f"Saved Q-table to {args.save_path}")


if __name__ == "__main__":
    main()

