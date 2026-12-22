# Dataset documentation - Fashionpedia

## Source and licence
* Dataset: Fashionpedia (Jia et al., ECCV 2020). Downloaded from the CVDF-hosted files linked on
  https://fashionpedia.github.io/home/Fashionpedia_download.html (`instances_attributes_train2020.json`,
  `instances_attributes_val2020.json`, `train2020.zip`, `val_test2020.zip`).
* Licence (from the official terms page): annotations and ontology are CC BY 4.0. **The images are not owned by
  Fashionpedia** and remain under the terms of their original sources (for example Flickr, Unsplash, Pexels). The images
  are used here only for local training and evaluation and are not redistributed.
* Citation: Jia, M., Shi, M., Sirotenko, M. et al. "Fashionpedia: Ontology, Segmentation, and an Attribute Localization
  Dataset", ECCV 2020.

## Contents
* 46 annotated categories: 27 whole garments / accessories and 19 garment parts (sleeve, collar, zipper, ...).
  **Only the 27 garment/accessory classes are used.** Part classes are dropped.
* 294 attributes exist in the annotations but are **not used** in this project.
* Annotation format: COCO-style JSON with `bbox`, polygon `segmentation`, `category_id`, `attribute_ids`, `iscrowd`.
  Every image carries an original URL and a licence id, which are copied to `splits.csv`.
* 48,823 image files were found after extraction (the paper reports 48,825; two files are absent from the zips, and
  every annotated image was found).

## Preparation (`training/prepare_fashionpedia.py`, seed 42)
| Step | Result |
|---|---|
| Part-class annotations removed | 174,434 annotations |
| Duplicate images removed (64-bit dHash; official validation has priority) | 388 |
| Degenerate boxes removed (< 2 px after clipping) | 5 |
| Images left without a valid box | 1 |
| Corrupt images / EXIF-rotated / size mismatch / missing files | 0 / 0 / 0 / 0 |

## Splits
| Split | Images | Boxes | Origin |
|---|---|---|---|
| train | 43,235 | 154,491 | official train minus the hold-out and duplicates |
| val | 1,157 | 4,686 | official validation split |
| test | 2,000 | 7,114 | seeded random hold-out from the official train split (the public test split has no annotations) |

Limitations of the split: no photographer or scene information exists, so photos from the same shoot may appear on both
sides of the train/test boundary. Duplicate removal catches identical or re-encoded copies, not different photos of the
same scene. The test score is therefore somewhat optimistic compared with the official validation score.

## Class distribution (training boxes, most to least frequent)
shoe 43,985 - dress 17,767 - top 15,668 - pants 11,803 - jacket 7,448 - bag 6,790 - belt 6,495 - shirt 5,863 - skirt 4,795 -
glasses 4,574 - tights 4,071 - headband 3,284 - watch 3,196 - coat 2,947 - shorts 2,561 - sock 2,453 - hat 2,388 -
sweater 1,434 - tie 1,383 - glove 1,330 - scarf 1,286 - cardigan 1,040 - jumpsuit 872 - vest 684 - cape 141 -
umbrella 127 - leg warmer 106. The data is heavily imbalanced (each shoe is a separate box).

## Verification
`training/preview_labels.py` draws converted labels on random images for a visual check. `manifest.json` records every
count above, the source file checksums and the licence note; `splits.csv` records the split of every image.
