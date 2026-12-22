"""Unit + synthetic end-to-end tests for training/prepare_fashionpedia.py (no real dataset needed)."""
import json
import os
import random
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "training"))
import prepare_fashionpedia as pf  # noqa: E402


def test_bbox_conversion_exact():
    cx, cy, w, h = pf.coco_bbox_to_yolo([10, 20, 30, 40], 100, 200)
    assert (cx, cy, w, h) == (0.25, 0.2, 0.3, 0.2)


def test_bbox_is_clipped_and_degenerate_dropped():
    cx, cy, w, h = pf.coco_bbox_to_yolo([-10, -10, 30, 30], 100, 100)   # clipped to x 0..20, y 0..20
    assert (cx, cy, w, h) == (0.1, 0.1, 0.2, 0.2)
    assert pf.coco_bbox_to_yolo([10, 10, 1, 50], 100, 100) is None       # narrower than 2 px
    assert pf.coco_bbox_to_yolo([95, 95, 50, 50], 100, 100) is not None  # partly outside, still 5x5 px


def test_polygon_uses_largest_and_rejects_rle():
    small, big = [0, 0, 1, 0, 1, 1], [0, 0, 50, 0, 50, 50, 0, 50]
    assert pf.polygon_to_yolo([small, big], 100, 100) == [0, 0, .5, 0, .5, .5, 0, .5]
    assert pf.polygon_to_yolo({"counts": "x", "size": [10, 10]}, 100, 100) is None
    assert pf.polygon_to_yolo([[1, 2, 3, 4]], 100, 100) is None


def test_part_classes_removed():
    cats = [{"id": 1, "name": "shirt, blouse"}, {"id": 5, "name": "sleeve"}, {"id": 9, "name": "shoe"}]
    assert pf.main_class_names(cats) == [(1, "shirt, blouse"), (9, "shoe")]


def _img(path, seed, size=(64, 96)):
    Image.frombytes("RGB", size, random.Random(seed).randbytes(size[0] * size[1] * 3)).save(path, quality=95)


def _coco(images, annotations):
    cats = [{"id": 1, "name": "shirt, blouse"}, {"id": 2, "name": "sleeve"}, {"id": 3, "name": "shoe"}]
    return {"info": {}, "licenses": [{"id": 3, "name": "x"}], "categories": cats, "attributes": [],
            "images": images, "annotations": annotations}


def test_end_to_end_synthetic(tmp_path):
    root, out = tmp_path / "raw", tmp_path / "yolo"
    (root / "images" / "train").mkdir(parents=True)
    (root / "images" / "val_test").mkdir(parents=True)
    tr_images, tr_ann, aid = [], [], 0
    for i in range(1, 13):                                       # 12 train images, ids 1..12
        name = f"t{i}.jpg"
        _img(root / "images" / "train" / name, i)
        tr_images.append({"id": i, "file_name": name, "width": 64, "height": 96, "license": 3, "original_url": f"u{i}"})
        for cat in (1, 2, 3):                                    # shirt, sleeve (part, must be dropped), shoe
            aid += 1
            tr_ann.append({"id": aid, "image_id": i, "category_id": cat, "bbox": [5, 5, 30, 40], "iscrowd": 0,
                           "segmentation": [[5, 5, 35, 5, 35, 45, 5, 45]], "attribute_ids": []})
    # image 13 = exact duplicate of val image 101 (must be removed), 14 = corrupt, 15 = tiny box only
    (root / "images" / "val_test" / "v1.jpg").write_bytes((root / "images" / "train" / "t1.jpg").read_bytes())
    _img(root / "images" / "train" / "dup.jpg", 1)
    (root / "images" / "train" / "bad.jpg").write_bytes(b"not a jpeg")
    _img(root / "images" / "train" / "tiny.jpg", 77)
    for iid, name in [(13, "dup.jpg"), (14, "bad.jpg"), (15, "tiny.jpg")]:
        tr_images.append({"id": iid, "file_name": name, "width": 64, "height": 96, "license": 3, "original_url": ""})
    tr_ann.append({"id": 900, "image_id": 13, "category_id": 1, "bbox": [5, 5, 30, 40], "iscrowd": 0, "segmentation": []})
    tr_ann.append({"id": 901, "image_id": 14, "category_id": 1, "bbox": [5, 5, 30, 40], "iscrowd": 0, "segmentation": []})
    tr_ann.append({"id": 902, "image_id": 15, "category_id": 1, "bbox": [5, 5, 1, 1], "iscrowd": 0, "segmentation": []})
    va_images = [{"id": 101, "file_name": "v1.jpg", "width": 64, "height": 96, "license": 3, "original_url": "v"}]
    va_ann = [{"id": 1000, "image_id": 101, "category_id": 3, "bbox": [0, 0, 64, 96], "iscrowd": 0, "segmentation": []}]
    json.dump(_coco(tr_images, tr_ann), open(root / "instances_attributes_train2020.json", "w"))
    json.dump(_coco(va_images, va_ann), open(root / "instances_attributes_val2020.json", "w"))

    m = pf.convert(root, out, test_size=3, seed=1, mode="copy")

    assert m["classes"] == ["shirt, blouse", "shoe"]                   # the part class "sleeve" is gone
    assert m["images"] == {"train": 8, "val": 1, "test": 3}            # 12 good - 3 held out; t1 duplicated by val v1
    assert m["dropped"]["duplicate_image"] == 2                         # t1.jpg and dup.jpg both equal val v1.jpg
    assert m["dropped"]["corrupt_image"] == 1 and m["dropped"]["degenerate_box"] == 1
    assert m["dropped"]["part_class_annotation"] >= 12
    seen = {}
    for split in ("train", "val", "test"):                              # no image appears in two splits
        for f in (out / "images" / split).iterdir():
            assert f.name not in seen, f.name
            seen[f.name] = split
            lab = (out / "labels" / split / (f.stem + ".txt")).read_text().strip().splitlines()
            assert lab and all(len(l.split()) == 5 and 0 <= int(l.split()[0]) < 2 for l in lab)
    assert "t1.jpg" not in seen and "v1.jpg" in seen and seen["v1.jpg"] == "val"
    assert "dup.jpg" not in seen
    yaml = (out / "data.yaml").read_text()
    assert '0: "shirt, blouse"' in yaml and "test: images/test" in yaml
    assert (out / "splits.csv").exists() and json.load(open(out / "manifest.json"))["source_files"]["val"]["sha256"]
