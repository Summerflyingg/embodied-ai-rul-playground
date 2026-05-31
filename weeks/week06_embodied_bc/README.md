# Week 6: Minimal Embodied Behavior Cloning

## Theme

Do not jump straight into a huge embodied stack. First understand the skeleton:

- dataset
- model
- train
- eval

## Daily Cards

- `D1`: read the four main files and map their responsibilities
- `D2`: inspect or regenerate the toy trajectories
- `D3`: understand how `TrajectoryDataset` flattens data
- `D4`: train the behavior cloning model
- `D5`: rewrite the project structure from memory
- `D6`: compare this project to LeRobot or your lab repo
- `D7`: write your personal next-step roadmap

## Deliverable

A tiny behavior cloning project that predicts actions from toy observations.

## Suggested Order

1. Read `generate_toy_data.py`
2. Read `dataset.py`
3. Read `model.py`
4. Run `train.py`
5. Run `eval.py`

## Run It

```powershell
python generate_toy_data.py --output data/toy_trajectories.json --num-trajectories 32
python train.py --data-path data/toy_trajectories.json --epochs 40
python eval.py --data-path data/toy_trajectories.json --checkpoint checkpoints/bc_policy.pt
```

## What This Teaches You

- what a trajectory dataset looks like
- how observations and actions become supervised pairs
- how a small policy network is trained and evaluated
- how this same pattern appears in larger embodied learning repos

