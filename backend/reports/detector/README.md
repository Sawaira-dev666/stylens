# Detector report files (read by the Model Report page)

Copy these two files from your detector run into this folder:

| File | Where it comes from |
|---|---|
| `results.csv` | `<run folder>/results.csv`, written by Ultralytics during training |
| `eval_summary.json` | `<run folder>/eval_cpu/eval_summary.json`, written by `training/evaluate_detector.py` |

If a file is missing, the Model Report page says so instead of showing anything.
