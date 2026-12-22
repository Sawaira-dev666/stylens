# Model training - garment detector

* Task: object detection, 27 classes. Model: **YOLOv8n**, **fine-tuned (transfer learning)** from COCO-pretrained
  weights (355 of 355 weight tensors transferred; the head was rebuilt for 27 classes, with 2 class rows initialised by Ultralytics from COCO classes of the same name).
* Not trained from scratch. Trained once, not tuned: no hyper-parameter search was done.
* Script: `training/train_detector.py`, run through `notebooks/stylelens_detector_colab.ipynb`.

| Setting | Value |
|---|---|
| Image size / batch / workers | 512 px / 32 / 2 |
| Epochs planned / completed | 30 / **27** (the Colab session ended during epoch 28; Colab then refused a new GPU because of its usage limits) |
| Optimizer | AdamW, initial learning rate 0.001, cosine schedule, weight decay 0.0005 |
| Augmentation | mosaic (switched off for the last 10 epochs), horizontal flip 0.5, HSV jitter, scale 0.5, translate 0.1 |
| Mixed precision | on |
| Seed | 42 |
| Hardware | Tesla T4 (15 GB), Ultralytics 8.4.240, PyTorch 2.14.1 (CUDA 13), Python 3.13, Google Colab |
| Time per epoch | about 7.5 to 8 minutes (about 3.5 hours for 27 epochs) |
| Model size | 3,016,113 parameters, 8.2 GFLOPs; weights file 31.8 MB as saved by Ultralytics (includes optimizer state); the deployed stripped file is 6.5 MB and gives identical metrics |

## Loss
Ultralytics' YOLOv8 loss: box regression (CIoU) + distribution focal loss (DFL) + classification (binary cross-entropy),
with task-aligned label assignment. Logged per epoch in `results.csv` (box, class and DFL loss, for train and validation).

## Training behaviour (from `results.csv`)
Validation mAP50-95 rose from 0.138 (epoch 1) to 0.453 (epoch 27). Over the last 7 epochs it moved only from 0.448 to
0.453, so the three missing epochs would probably have added little; this was not measured. The curves are shown on the
Model Report page.

## Interrupted run
The run stopped before its final epochs and before the automatic evaluation step. The weights `best.pt` are the best
validation checkpoint among the 27 completed epochs. All reported evaluation numbers were computed afterwards, locally,
by `training/evaluate_detector.py`.

## Not done
YOLOv8s was not trained, so there is no YOLOv8n vs YOLOv8s comparison. No segmentation, attribute, embedding,
compatibility, recommendation or language models were trained.
