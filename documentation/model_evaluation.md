# Model evaluation - garment detector

All numbers come from `training/evaluate_detector.py`, run on the project computer (Intel Core i7-8650U CPU, no GPU),
image size 512, on the **deployed weights**: the stripped 6.5 MB `best.pt` that the application loads (Ultralytics 8.4.232,
PyTorch 2.15.0 CPU). The same evaluation on the unstripped 31.8 MB checkpoint, run earlier, gave identical accuracy to three
decimals, as expected (stripping removes only the optimizer state). They are saved in `eval_summary.json` and shown on the Model
Report page. Metrics are Ultralytics' definitions (see `mathematical_formulations.md`).

## Overall results
| Split | Images | Objects | Precision | Recall | F1 | mAP50 | mAP50-95 |
|---|---|---|---|---|---|---|---|
| Validation (official split) | 1,157 | 4,686 | 0.685 | 0.544 | 0.607 | 0.584 | 0.451 |
| **Test (held-out)** | 2,000 | 7,114 | 0.630 | 0.567 | 0.596 | 0.587 | **0.462** |

* Precision and recall are class means at the confidence that maximises F1; F1 is computed from those two means.
* The validation split was also used by Ultralytics to choose `best.pt` during training, so it is slightly optimistic.
  The test split was never used for selection.
* The test split comes from the same source as the training data (see `dataset_documentation.md`), so it is probably
  somewhat optimistic compared with images from other sources.

## Speed on the CPU (batch size 1, image already decoded, 100 test images, 3 warm-up images excluded)
| Median | Mean | P95 | Throughput (from median) |
|---|---|---|---|
| 69.25 ms | 78.4 ms | 142.61 ms | 14.44 FPS |

CPU timings on a laptop vary with the library build and the load on the machine: the earlier run on the unstripped weights
(different Ultralytics and PyTorch builds) measured a 56.03 ms median, 106.7 ms P95 and 17.85 FPS. Quote the figures above and
treat them as roughly 55 to 70 ms per image.

This covers Ultralytics pre-processing, inference and non-maximum suppression only. In the running application the
detection stage was observed at about 106 to 250 ms per photo. Before garment masks were added the whole pipeline took about
240 to 360 ms (slower scans: 874 ms and 1,067 ms). **With GrabCut masks switched on** (at most 6 per photo) scans took between
843 and 2,298 ms in total, of which the segmentation stage was 209 to 1,133 ms. The same cream-outfit photo took 953, 1,342 and
2,298 ms in three runs. Those are individual observations from the user interface, not a benchmark; they show that masks are
the largest cost per photo and that CPU timings on a laptop can vary by more than a factor of two. The earlier
GrabCut demo detector needed about 3,000 ms in the same interface.

## Per-class results on the test set (mAP50-95)
| Class | Test examples | mAP50-95 | Enough examples to judge? |
|---|---|---|---|
| shoe | 2057 | 0.679 | yes |
| dress | 825 | 0.857 | yes |
| top, t-shirt, sweatshirt | 720 | 0.653 | yes |
| pants | 539 | 0.849 | yes |
| jacket | 340 | 0.790 | yes |
| bag, wallet | 317 | 0.430 | yes |
| belt | 305 | 0.280 | yes |
| shirt, blouse | 275 | 0.513 | yes |
| glasses | 213 | 0.558 | yes |
| skirt | 207 | 0.690 | yes |
| tights, stockings | 190 | 0.497 | yes |
| watch | 152 | 0.309 | yes |
| headband, head covering, hair accessory | 150 | 0.150 | yes |
| shorts | 135 | 0.684 | yes |
| coat | 123 | 0.653 | yes |
| sock | 110 | 0.118 | yes |
| hat | 90 | 0.704 | yes |
| tie | 70 | 0.416 | yes |
| scarf | 62 | 0.236 | yes |
| cardigan | 55 | 0.507 | yes |
| sweater | 51 | 0.464 | yes |
| jumpsuit | 42 | 0.503 | yes |
| glove | 39 | 0.455 | yes |
| vest | 30 | 0.092 | yes |
| cape | 10 | 0.343 | **no (too few examples)** |
| leg warmer | 6 | 0.031 | **no (too few examples)** |
| umbrella | 1 | 0.024 | **no (too few examples)** |

Strong: dress, pants, jacket, hat, skirt, shorts, shoe, top, coat. Weak even with many examples: headband, sock, scarf,
belt, watch - small or thin objects at 512 px. Bag is middling (0.43). Do not rely on the app to find these.
Cape, leg warmer and umbrella have 10, 6 and 1 test examples: their scores are **not meaningful**.

## What was not evaluated
* Colour naming (no ground-truth colour labels exist; Fashionpedia has none).
* The styling text (rule-based; not scored with any text metric).
* Any other module (not implemented).
* Photos from outside Fashionpedia: the application was tried on a few personal photos (a dress, a suit, a snow parka,
  a white outfit, a cream co-ord). Garments were found in all of them, but this is anecdotal, not an evaluation.

## Earlier experiment
A one-epoch pilot on 1% of the training data (CPU) reached mAP50-95 of about 0.006 on the test set, which only confirmed
that the pipeline ran. A CPU epoch over the full data was estimated at about 7 hours from the measured speed, which is why
training was done on a GPU.

## Garment segmentation (classical GrabCut baseline)
Run `python training\evaluate_segmentation.py --root <fashionpedia folder>`. For a seeded sample of Fashionpedia **validation**
images, every ground-truth garment (the 27 whole-garment classes) gets a mask computed exactly as the app does (512 px
letterbox, GrabCut inside the box) and is compared with the ground-truth polygon mask. The same metrics are computed for the
baseline "the whole box is the garment", so the score shows whether GrabCut adds anything. Reported: mean and median IoU,
Dice, precision, recall, pixel accuracy inside the box, share of garments with IoU >= 0.5, per-class IoU with example counts,
the rate at which GrabCut failed its sanity check and fell back to the box, and the time per mask.

The numbers are saved in `backend/reports/segmentation/segmentation_eval.json` and shown on the Model Report page. Limits: ground-truth boxes are the input (so
the score isolates mask quality from detection); the GrabCut settings were fixed beforehand and not tuned on this sample;
per-class results with fewer than 30 instances are unreliable; no deep-learning segmentation model was trained.

### Results (run on the project laptop CPU; seed 42)
300 randomly sampled validation images gave **1,043 garments** (125 boxes under 16 px and 44 annotations without a polygon mask
were skipped). Ground-truth boxes were the input.

| Method | Mean IoU | Dice | Precision | Recall | Share with IoU >= 0.5 |
|---|---|---|---|---|---|
| GrabCut inside the box | **0.640** | 0.749 | 0.723 | 0.874 | 71.0% |
| Whole box (baseline) | 0.540 | 0.682 | 0.543 | 0.988 | 60.8% |

* Median IoU is 0.685 for GrabCut and 0.559 for the box.
* GrabCut gives a higher mean IoU than simply taking the box (+0.10) and beats the box on 57.9% of garments; for the other
  garments the box was as good or better.
* GrabCut failed its sanity check and fell back to the plain box on **32.3%** of garments; those cases are counted in the GrabCut
  row. A third of the garments therefore receive no real mask.
* Precision rises (the mask excludes background) while recall falls (it also loses some garment pixels).
* Time per mask on this CPU: median 80 ms, mean 148 ms, P95 533 ms. With up to 8 masks per photo the stage can add up to roughly a
  second; it was not benchmarked end to end.
* No confidence intervals were computed; the figures come from one sample of 300 images.

### Per-class mean IoU (GrabCut / whole box)
| Class | Garments | GrabCut | Whole box | Enough examples to judge (30 or more)? |
|---|---|---|---|---|
| shoe | 312 | 0.535 | 0.515 | yes |
| dress | 144 | 0.784 | 0.592 | yes |
| top, t-shirt, sweatshirt | 114 | 0.708 | 0.538 | yes |
| pants | 93 | 0.778 | 0.595 | yes |
| jacket | 53 | 0.654 | 0.519 | yes |
| bag, wallet | 50 | 0.527 | 0.437 | yes |
| belt | 39 | 0.482 | 0.441 | yes |
| shirt, blouse | 30 | 0.626 | 0.464 | yes |
| skirt | 27 | 0.880 | 0.728 | **no (too few)** |
| tights, stockings | 26 | 0.720 | 0.608 | **no (too few)** |
| shorts | 25 | 0.688 | 0.540 | **no (too few)** |
| coat | 24 | 0.648 | 0.532 | **no (too few)** |
| glasses | 22 | 0.618 | 0.622 | **no (too few)** |
| hat | 19 | 0.531 | 0.483 | **no (too few)** |
| headband, head covering, hair accessory | 15 | 0.543 | 0.508 | **no (too few)** |
| scarf | 11 | 0.507 | 0.439 | **no (too few)** |
| glove | 7 | 0.586 | 0.574 | **no (too few)** |
| jumpsuit | 6 | 0.698 | 0.616 | **no (too few)** |
| sock | 6 | 0.637 | 0.630 | **no (too few)** |
| sweater | 5 | 0.633 | 0.496 | **no (too few)** |
| watch | 5 | 0.612 | 0.576 | **no (too few)** |
| leg warmer | 4 | 0.396 | 0.620 | **no (too few)** |
| vest | 3 | 0.659 | 0.565 | **no (too few)** |
| cape | 2 | 0.706 | 0.638 | **no (too few)** |
| cardigan | 1 | 0.398 | 0.341 | **no (too few)** |

The gain is largest for big garments (dress +0.19, pants +0.18, top +0.17, shirt +0.16, jacket +0.14) and negligible for shoes
(+0.02) and belts (+0.04), where the box is already a reasonable mask. Classes marked "no" have too few examples; leg warmer
(4 garments) is the only class where the box clearly wins, and nothing should be concluded from it.

## Visual embeddings (pretrained OpenCLIP / CLIP)
Run `python training\evaluate_embeddings.py --root <fashionpedia folder>` (needs `pip install open_clip_torch`). Garments from a
seeded sample of Fashionpedia **validation** images are cropped with their ground-truth boxes (5% padding, padded to a
square), embedded by OpenAI CLIP ViT-B/32 and OpenCLIP ViT-B/32 (LAION-2B), and every garment is used as a query against all the
others. A result is relevant when it has the same category. Reported: precision, recall, MAP and NDCG at K, MRR, per-class
precision with example counts, embedding time per image (batched and batch 1) and brute-force search time. Two baselines are
evaluated the same way: a colour histogram (non-deep) and random vectors (chance).

The numbers are saved in `backend/reports/embeddings/embedding_eval.json` and shown on the Model Report page. They are
quoted in this document only after the script has been run on the project computer. Limits: category-level relevance only;
ground-truth boxes instead of detected boxes; pretrained models, no fine-tuning; for a class with fewer than 11 garments even a
perfect ranking cannot reach P@10 = 1.
