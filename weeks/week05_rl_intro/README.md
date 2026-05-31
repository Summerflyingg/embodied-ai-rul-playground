# Week 5: RL Introduction

## Theme

Understand the RL loop well enough that an entry-level repo stops feeling magical.

## Daily Cards

- `D1`: inspect Gymnasium `reset` and `step`
- `D2`: write a rollout loop and log transitions
- `D3`: implement FrozenLake Q-learning
- `D4`: add epsilon decay and evaluation
- `D5`: split the logic into collect, update, eval, log
- `D6`: write your own RL loop note
- `D7`: explain the script without reading it

## Deliverable

`q_learning_frozenlake.py` trains a tabular Q-learning agent on FrozenLake.

## Run It

```powershell
python q_learning_frozenlake.py --episodes 3000 --eval-episodes 200
```

## Why This Script Matters

- it shows the minimal RL training loop
- it logs reward and exploration over time
- it prints the final greedy policy from the Q-table

## Beginner-Friendly Choice

The script defaults to `is_slippery=False` so the environment is easier to learn at first.
After you understand the loop, try the slippery version.

