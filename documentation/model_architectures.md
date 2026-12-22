# Model architecture - YOLOv8n

YOLOv8n is a single-stage, anchor-free detector. It predicts boxes and classes for the whole image in one forward pass.

| Part | What it does | In this model |
|---|---|---|
| Backbone | Extracts features at 3 scales | strided convolutions and C2f blocks (cross-stage blocks with split-and-merge paths), ending in SPPF (fast spatial pyramid pooling) |
| Neck | Mixes features across scales | upsample + concatenate (top-down) and strided convolution + concatenate (bottom-up) |
| Head | Predicts per location | decoupled branches: box offsets as distributions (16 bins per edge) and 27 class scores |

Printed summary of the trained network: 129 layers, 3,016,113 parameters, 8.2 GFLOPs, head channels 64 / 128 / 256,
27 classes. The head holds 756,577 of the parameters.

Why it was chosen: it is small and fast enough for CPU inference (median about 69 ms per image on the project laptop's CPU), has maintained pretrained
weights for transfer learning, and fits a project with limited hardware. Its limits: small objects and thin accessories
are detected poorly at 512 px, and a larger model (YOLOv8s) was not tried.

Earlier approaches it improves on: two-stage detectors such as Faster R-CNN need a separate region-proposal step and are
slower; anchor-based YOLO versions need hand-tuned anchor boxes. Unsolved problems it leaves: it gives boxes, not
garment pixels (segmentation models do), and it only knows its 27 training classes.
