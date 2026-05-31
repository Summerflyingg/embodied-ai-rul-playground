# Week 3: NumPy and pandas

## Theme

Build your "array brain". This week matters a lot because PyTorch tensors feel much easier after NumPy clicks.

## Daily Cards

- `D1`: arrays, `shape`, `dtype`, slicing
- `D2`: `reshape`, stacking, `axis`
- `D3`: broadcasting, matrix math, random values
- `D4`: pandas basics and `groupby`
- `D5`: clean the sample CSV
- `D6`: implement linear regression with NumPy
- `D7`: review shape reasoning on paper

## Deliverable

`data_playground.py` demonstrates:

- array basics
- shape manipulation
- broadcasting
- pandas summaries
- a tiny linear regression loop

## Run It

```powershell
python data_playground.py --csv-path data/state_action_reward.csv
```

## Mental Model

- `shape` tells you how many numbers exist along each axis
- `axis` tells you which dimension you are reducing or aggregating over
- broadcasting is NumPy stretching a smaller array without copying the full data

