"""Build the styling corpus (rule-based templates, Section 4.1) with a leakage-free 80/10/10 split.

Rule-generated targets are a BOOTSTRAP. Per the report, extend with LLM-drafted examples that you review by
hand, and hand-write/verify the gold test set. State the final corpus size and provenance in your report.

    python training/build_corpus.py --n 3000 --out data
"""
import argparse
import itertools
import json
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))
from ml.colours import PALETTE  # noqa: E402
from ml.generator import OCCASIONS, build_prompt, rule_advice  # noqa: E402

TOPS = [("top", "top"), ("top", "shirt"), ("top", "t-shirt"), ("top", "sweater"), ("outerwear", "blazer"), ("outerwear", "jacket")]
BOTTOMS = [("bottom", "trousers"), ("bottom", "jeans"), ("bottom", "skirt"), ("bottom", "shorts")]
SHOES = [("shoes", "sneakers"), ("shoes", "boots"), ("shoes", "loafers")]

p = argparse.ArgumentParser()
p.add_argument("--n", type=int, default=3000)
p.add_argument("--out", default="data")
p.add_argument("--seed", type=int, default=42)
a = p.parse_args()
rnd = random.Random(a.seed)
colours = list(PALETTE)

combos = set()
while len(combos) < a.n:
    parts = [rnd.choice(TOPS), rnd.choice(BOTTOMS)] + ([rnd.choice(SHOES)] if rnd.random() < 0.7 else [])
    items = tuple((cat, lab, rnd.choice(colours)) for cat, lab in parts)
    combos.add((items, rnd.choice(OCCASIONS)))
combos = sorted(combos)
rnd.shuffle(combos)  # split by unique input combination => no leakage across splits

n = len(combos)
splits = {"train": combos[: int(.8 * n)], "val": combos[int(.8 * n): int(.9 * n)], "test": combos[int(.9 * n):]}
os.makedirs(a.out, exist_ok=True)
for name, rows in splits.items():
    with open(os.path.join(a.out, f"{name}.jsonl"), "w") as f:
        for items, occ in rows:
            its = [{"category": c, "label": l, "colour": col} for c, l, col in items]
            f.write(json.dumps({"input": build_prompt(its, occ), "target": rule_advice(its, occ), "items": its, "occasion": occ}) + "\n")
print({k: len(v) for k, v in splits.items()})
