"""Styling report generator.

* If a fine-tuned FLAN-T5 (+LoRA merged or adapter) directory exists, it is used (beam search, 4 beams,
  no_repeat_ngram_size=3, repetition_penalty).
* Otherwise a deterministic rule engine built from colour-wheel and formality principles writes the report.
  The same engine is used to bootstrap the training corpus (training/build_corpus.py).
"""
import os
import random

from .colours import hue_of, is_neutral

FORMALITY = {"top": 2, "bottom": 2, "outerwear": 3, "dress": 3, "shoes": 2, "accessory": 2}
ACCESSORY_KEYWORDS = ("belt", "watch", "bag", "tote", "scarf", "jewellery")
OCCASIONS = ["casual", "smart casual", "office", "formal", "party", "date night", "sport"]
ACCESSORIES = {
    "warm": ["a tan leather belt", "a brushed-gold watch", "a cognac leather bag"],
    "cool": ["a silver watch", "a navy knit scarf", "minimal silver jewellery"],
    "neutral": ["a slim black belt", "a simple leather watch", "a structured tote"],
}
OCC_NOTE = {
    "casual": "relaxed and easy for everyday wear",
    "smart casual": "polished enough for dinner or a creative office without feeling stiff",
    "office": "professional and comfortable for a full workday",
    "formal": "restrained enough for formal settings if you keep the fabrics crisp",
    "party": "ready for an evening out, especially if you add one statement piece",
    "date night": "relaxed but intentional, which suits a date night",
    "sport": "practical for movement; choose breathable, stretch fabrics",
}


def build_prompt(items, occasion: str) -> str:
    listing = ", ".join(f"{i['colour']} {i['label']}" for i in items) or "no garments detected"
    return (f"Generate styling advice.\nItems: {listing}.\nOccasion: {occasion}.\n"
            "Include colour coordination, occasion fit, and one accessory suggestion.")


def _article(word: str) -> str:
    return "an" if word[:1].lower() in "aeiou" else "a"


def _hue_gap(a: float, b: float) -> float:
    d = abs(a - b) % 360
    return min(d, 360 - d)


def _harmony(colours):
    chroma = sorted({c for c in colours if not is_neutral(c)})
    if not chroma:
        return "neutral"
    if len(chroma) == 1:
        return "anchor"
    gap = max(_hue_gap(hue_of(a), hue_of(b)) for a in chroma for b in chroma)
    if gap >= 150:
        return "complementary"
    if gap <= 45:
        return "analogous"
    return "contrast"


def _temperature(colours):
    warm = sum(1 for c in colours if not is_neutral(c) and (hue_of(c) < 70 or hue_of(c) > 330))
    cool = sum(1 for c in colours if not is_neutral(c) and 70 <= hue_of(c) <= 330)
    return "warm" if warm > cool else "cool" if cool > warm else "neutral"


def rule_advice(items, occasion: str, seed: int = 0) -> str:
    if not items:
        return ("No garments were detected clearly. Try a well-lit photo where the full outfit is visible "
                "against a simple background, then scan again.")
    rnd = random.Random(seed or sum(ord(c) for c in "".join(i["colour"] + i["label"] for i in items)))
    names = [f"{i['colour']} {i['label']}" for i in items]
    colours = [i["colour"] for i in items]
    listing = ", ".join(names[:-1]) + (" and " if len(names) > 1 else "") + names[-1]
    h = _harmony(colours)
    s1 = f"Your outfit pairs {listing}. "
    if h == "neutral":
        s1 += rnd.choice([
            "Built entirely from neutrals, the palette is cohesive and easy to repeat; texture will add the interest.",
            "An all-neutral palette reads calm and put-together, so vary fabrics and layers to keep it dynamic.",
        ])
    elif h == "anchor":
        s1 += "One colour leads while the neutrals support it, which is a reliable way to make a single piece the focus."
    elif h == "complementary":
        s1 += "The colours sit opposite each other on the colour wheel, giving a confident, high-contrast look; keep one of them in a muted shade."
    elif h == "analogous":
        s1 += "The colours are close on the colour wheel, so the outfit feels harmonious and low effort."
    else:
        s1 += "The colours are fairly distinct, so tying them together with a neutral layer or accessory will help."
    s2 = f"For {_article(occasion)} {occasion} setting this looks {OCC_NOTE.get(occasion, OCC_NOTE['casual'])}."
    cats = {i["category"] for i in items}
    if "outerwear" not in cats and occasion in ("office", "formal", "smart casual"):
        s2 += " Adding a tailored jacket or blazer would raise the formality."
    elif "shoes" in cats and occasion in ("formal", "office"):
        s2 += " Consider leather shoes to match the dress code."
    present = {i["label"].lower() for i in items}
    options = [a for a in ACCESSORIES[_temperature(colours)]
               if not any(kw in a and any(kw in lab for lab in present) for kw in ACCESSORY_KEYWORDS)]
    s3 = f"As an accessory, try {rnd.choice(options or ['minimal jewellery'])} to finish the look."
    return f"{s1} {s2} {s3}"


class StyleGenerator:
    def __init__(self, model_dir: str | None = None):
        self.engine = "rules"
        self.tok = self.model = None
        model_dir = model_dir or os.getenv("T5_DIR", "models/flan-t5-styling")
        if model_dir and os.path.isdir(model_dir):
            try:
                from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

                self.tok = AutoTokenizer.from_pretrained(model_dir)
                self.model = AutoModelForSeq2SeqLM.from_pretrained(model_dir).eval()
                self.engine = "flan-t5-small"
            except Exception as exc:  # pragma: no cover
                print(f"[generator] could not load FLAN-T5 ({exc}); using rule engine")

    def generate(self, items, occasion: str):
        prompt = build_prompt(items, occasion)
        if self.model is None or not items:
            return rule_advice(items, occasion), self.engine if items else "rules", prompt
        import torch

        enc = self.tok(prompt, return_tensors="pt", truncation=True, max_length=128)
        with torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=160, num_beams=4, no_repeat_ngram_size=3,
                                      repetition_penalty=1.2, early_stopping=True)
        return self.tok.decode(out[0], skip_special_tokens=True), self.engine, prompt
