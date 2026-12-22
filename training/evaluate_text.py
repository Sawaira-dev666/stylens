"""Text-generation evaluation on the held-out test split: ROUGE-L, BLEU, BERTScore, grounding rate.

    python training/evaluate_text.py --data data/test.jsonl --model backend/models/flan-t5-styling
Use --model google/flan-t5-small for the zero-shot baseline (ablation A4). Report only numbers produced by your own runs.
"""
import argparse
import json

import evaluate
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

p = argparse.ArgumentParser()
p.add_argument("--data", default="data/test.jsonl")
p.add_argument("--model", required=True)
p.add_argument("--limit", type=int, default=300)
a = p.parse_args()

rows = [json.loads(l) for l in open(a.data)][: a.limit]
tok = AutoTokenizer.from_pretrained(a.model)
model = AutoModelForSeq2SeqLM.from_pretrained(a.model).eval()
preds = []
for r in rows:
    x = tok(r["input"], return_tensors="pt", truncation=True, max_length=128)
    with torch.no_grad():
        y = model.generate(**x, max_new_tokens=160, num_beams=4, no_repeat_ngram_size=3, repetition_penalty=1.2)
    preds.append(tok.decode(y[0], skip_special_tokens=True))
refs = [r["target"] for r in rows]

grounded = sum(all(i["colour"] in p_.lower() and i["label"] in p_.lower() for i in r["items"]) for p_, r in zip(preds, rows)) / len(rows)
res = {
    "rougeL": evaluate.load("rouge").compute(predictions=preds, references=refs)["rougeL"],
    "bleu": evaluate.load("sacrebleu").compute(predictions=preds, references=[[x] for x in refs])["score"],
    "bertscore_f1": sum(evaluate.load("bertscore").compute(predictions=preds, references=refs, lang="en")["f1"]) / len(rows),
    "grounding_rate": grounded,
}
print(json.dumps(res, indent=2))
