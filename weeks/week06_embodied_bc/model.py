from __future__ import annotations

try:
    from torch import nn
except ImportError as exc:
    raise SystemExit("This script needs torch. Install it with: pip install -r requirements.txt") from exc


class BehaviorCloningMLP(nn.Module):
    def __init__(self, input_dim: int = 4, hidden_dim: int = 64, action_dim: int = 2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, observation):
        return self.net(observation)

