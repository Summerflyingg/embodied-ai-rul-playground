# Week 1: Python Basics

## Theme

From "I can kind of read it" to "I can write a small program myself".

## Daily Cards

- `D1`: variables, input/output, basic syntax
- `D2`: `list`, `tuple`, `dict`, `set`
- `D3`: `if`, `for`, `while`, `enumerate`, `zip`
- `D4`: functions, parameters, return values, scope
- `D5`: strings, files, `json`, `csv`
- `D6`: exceptions and `pathlib`
- `D7`: rewrite `log_stats.py` from scratch

## Deliverable

`log_stats.py` reads a text file or CSV file and prints:

- count
- mean
- min
- max

## Run It

```powershell
python log_stats.py --input data/sample_logs.csv --column reward
python log_stats.py --input data/sample_rewards.txt
```

## What To Learn From This File

- how `argparse` passes command-line values into your program
- how `pathlib.Path` replaces string-based path handling
- how Python functions can stay small and readable
- how to read a CSV with column names

## Challenge

After you understand the answer, close the file and rebuild it yourself with:

1. better help text
2. a new statistic such as median
3. support for ignoring empty lines in text files

