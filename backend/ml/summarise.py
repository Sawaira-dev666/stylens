"""Turn raw detections into the short, de-duplicated item list the styling text is written from.

A real detector returns one box per object (two shoes -> two "shoe" boxes) and Fashionpedia-style labels such as
"bag, wallet". The advice should name each kind of item once, with a readable name. The full detection list is still
what the API returns and the UI draws; this only affects the text stage."""

# small items that sit on skin: colour read from the box is unreliable unless skin pixels are removed
SKIN_ADJACENT = {"glasses", "watch", "glove", "headband", "tights", "sock", "leg warmer"}
CATEGORY_ORDER = {"dress": 0, "top": 1, "outerwear": 2, "bottom": 3, "legwear": 4, "shoes": 5, "accessory": 6, "other": 7}


def display_name(label: str) -> str:
    """"bag, wallet" -> "bag"; "top, t-shirt, sweatshirt" -> "top"."""
    return label.split(",")[0].strip()


def summarise_items(items):
    best = {}
    count = {}
    for it in items:
        if it.get("colour") == "unknown":   # colour could not be read reliably: leave it out of the written advice
            continue
        key = display_name(it["label"])
        count[key] = count.get(key, 0) + 1
        if key not in best or it["confidence"] > best[key]["confidence"]:
            best[key] = it
    out = [dict(it, label=key, count=count[key]) for key, it in best.items()]
    out.sort(key=lambda i: (CATEGORY_ORDER.get(i["category"], 9), -i["confidence"]))
    return out
