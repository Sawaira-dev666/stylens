# System architecture

```
Browser (Next.js 14, React 18)  --HTTP/JSON-->  FastAPI backend  -->  SQLite (users, scans, feedback)
                                                    |
                                                    +--> ml.pipeline.Pipeline
                                                           preprocess -> YOLOv8n (Ultralytics, CPU) -> GrabCut masks -> colours -> rules
                                                    +--> ml.reporting  (reads reports/detector/*.json|csv)
Training (offline, Colab GPU):  training/prepare_fashionpedia.py -> training/train_detector.py -> best.pt
Evaluation (local CPU):         training/evaluate_detector.py -> eval_summary.json
```

* Everything runs locally: frontend on http://localhost:3000, backend on http://localhost:8000 (docs at /docs).
* Models are loaded once at start-up. The detector runs one warm-up inference at load, because the first inference
  otherwise took about 7 s while later ones took about 0.1 s.
* Training never runs inside a web request. It runs offline in a notebook/script and produces files.
* Colour and advice stages are deliberately separate from detection, so each can be replaced independently.
* Segmentation runs only with a trained detector (never on the demo heuristic's boxes), for at most the 8 most confident
  detections (`MAX_SEGMENTS`). It can be switched off with the environment variable `SEGMENTATION=off`. If GrabCut fails a
  sanity check (mask under 8% or over 97% of its box) the box is used instead and colour reads the box centre as before.
* The detector receives the letterboxed image in BGR order (Ultralytics' convention for NumPy arrays).
* For the language stage, detections are de-duplicated (two shoe boxes become one "shoe") and given short names;
  items whose colour could not be read reliably are left out of the written advice.
