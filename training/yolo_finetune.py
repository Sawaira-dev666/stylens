"""Fine-tune YOLOv8n on DeepFashion2 / Fashionpedia (YOLO-format export). Run on a free Colab/Kaggle GPU.

    pip install -r backend/requirements-ml.txt
    python training/yolo_finetune.py --data data/deepfashion2/data.yaml
Copy runs/stylelens_yolov8n/weights/best.pt to backend/weights/best.pt to enable real detection.
"""
import argparse

from ultralytics import YOLO

p = argparse.ArgumentParser()
p.add_argument("--data", required=True, help="YOLO data.yaml")
p.add_argument("--model", default="yolov8n.pt", help="use yolov8s.pt for ablation A3")
p.add_argument("--epochs", type=int, default=100)
p.add_argument("--seed", type=int, default=42)
a = p.parse_args()

model = YOLO(a.model)  # COCO-pretrained initialisation (transfer learning)
model.train(
    data=a.data, imgsz=512, epochs=a.epochs, patience=15, batch=16, optimizer="AdamW", lr0=0.001,
    cos_lr=True, weight_decay=0.0005, seed=a.seed, project="runs", name="stylelens_" + a.model.split(".")[0],
    mosaic=1.0, fliplr=0.5, hsv_h=0.015, hsv_s=0.5, hsv_v=0.3, scale=0.5, translate=0.1,
)
m = model.val(data=a.data, split="test")
print(f"precision={m.box.mp:.3f} recall={m.box.mr:.3f} mAP50={m.box.map50:.3f} mAP50-95={m.box.map:.3f}")
