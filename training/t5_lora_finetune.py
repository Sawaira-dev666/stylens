"""Fine-tune FLAN-T5-Small with LoRA (r=8, alpha=16, dropout=0.05 on q,v) or fully (--full for ablation A4).

    python training/build_corpus.py && python training/t5_lora_finetune.py --data data --out backend/models/flan-t5-styling
The LoRA adapter is merged before saving so the backend can load the folder directly.
"""
import argparse

from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import (AutoModelForSeq2SeqLM, AutoTokenizer, DataCollatorForSeq2Seq, EarlyStoppingCallback,
                          Seq2SeqTrainer, Seq2SeqTrainingArguments, set_seed)

p = argparse.ArgumentParser()
p.add_argument("--data", default="data")
p.add_argument("--out", default="backend/models/flan-t5-styling")
p.add_argument("--full", action="store_true")
p.add_argument("--epochs", type=int, default=8)
p.add_argument("--seed", type=int, default=42)
a = p.parse_args()
set_seed(a.seed)

tok = AutoTokenizer.from_pretrained("google/flan-t5-small")
model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-small")
if not a.full:
    model = get_peft_model(model, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05, target_modules=["q", "v"], task_type="SEQ_2_SEQ_LM"))
    model.print_trainable_parameters()

ds = load_dataset("json", data_files={s: f"{a.data}/{s}.jsonl" for s in ("train", "val", "test")})


def enc(b):
    x = tok(b["input"], max_length=128, truncation=True)
    x["labels"] = tok(text_target=b["target"], max_length=160, truncation=True)["input_ids"]
    return x


ds = ds.map(enc, batched=True, remove_columns=ds["train"].column_names)
args = Seq2SeqTrainingArguments(
    output_dir="runs/t5", learning_rate=3e-4 if not a.full else 5e-5, per_device_train_batch_size=16, per_device_eval_batch_size=16,
    num_train_epochs=a.epochs, warmup_ratio=0.06, lr_scheduler_type="linear", eval_strategy="epoch", save_strategy="epoch",
    load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False, save_total_limit=2,
    logging_steps=20, report_to="none", seed=a.seed,
)
Seq2SeqTrainer(model=model, args=args, train_dataset=ds["train"], eval_dataset=ds["val"],
               data_collator=DataCollatorForSeq2Seq(tok, model=model),
               callbacks=[EarlyStoppingCallback(early_stopping_patience=2)]).train()
if not a.full:
    model = model.merge_and_unload()
model.save_pretrained(a.out)
tok.save_pretrained(a.out)
print("saved to", a.out)
