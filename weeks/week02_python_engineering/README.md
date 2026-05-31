# Week 2: Python Engineering

## Theme

Write Python that looks like experiment code instead of a one-off script.

## Daily Cards

- `D1`: classes and `__init__`
- `D2`: comprehensions, sorting, lambda
- `D3`: split code into modules and packages
- `D4`: `argparse`, debugging, traceback reading
- `D5`: build the CLI analyzer
- `D6`: add config support and error handling
- `D7`: annotate a medium-sized Python file

## Deliverable

A command-line log analyzer that:

- loads a CSV experiment log
- summarizes one or more numeric columns
- saves both JSON and CSV output

## Run It

```powershell
python cli_log_analyzer/main.py --input data/sample_experiment_log.csv --output-dir outputs
python cli_log_analyzer/main.py --config config_example.json --output-dir outputs
```

## What To Notice

- `main.py` is only for orchestration
- I/O lives in `io_utils.py`
- numeric analysis lives in `analyzer.py`
- configuration is easier to debug when each file has one job

## Stretch Goal

Add one of these by yourself:

1. sort columns by mean reward
2. filter rows by a threshold
3. output a top-3 episodes table

