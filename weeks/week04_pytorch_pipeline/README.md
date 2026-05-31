# Week 4: PyTorch Training Pipeline

## Theme

Run the full training loop yourself and understand what each step does.

## Daily Cards

- `D1`: tensor basics and NumPy conversion
- `D2`: autograd and gradients
- `D3`: modules, losses, optimizers
- `D4`: dataset, dataloader, train and eval loops
- `D5`: rewrite the whole file from memory
- `D6`: add seed, logs, save, and load
- `D7`: explain each training step aloud

## Deliverable

A single `train.py` that:

- generates toy data
- builds a small MLP
- trains and evaluates it
- saves a checkpoint
- reloads the checkpoint to prove save/load works

## Run It

```powershell
python train.py --epochs 30 --batch-size 64 --save-path checkpoints/toy_classifier.pt
```

## What To Focus On

- where labels come from
- what the model returns
- where the loss is computed
- why `optimizer.zero_grad()` matters
- why `model.train()` and `model.eval()` are separate

