# StyleLens AI - project overview

StyleLens AI is a locally run web application that looks at a photo of an outfit, finds the garments in it with a
trained deep-learning detector, measures their colours, and writes short styling advice.

## What is implemented and what is not

| Module | Status | Evidence |
|---|---|---|
| Garment detection | **Implemented, deep learning.** YOLOv8n fine-tuned on Fashionpedia (27 garment/accessory classes) | `model_evaluation.md` |
| Colour extraction | Implemented, **classical algorithm** (LAB k-means + CIEDE2000 naming) on the pixels of the GrabCut mask, not deep learning. Not evaluated against ground-truth colour labels | `limitations.md` |
| Styling advice | Implemented, **rule-based templates**, not a neural model | `limitations.md` |
| User accounts, scan history, export, feedback | Implemented (FastAPI + SQLite + JWT) | `api_documentation.md` |
| Model Report page | Implemented. Draws real training curves and evaluation results from run files | see Frontend pages below |
| Garment segmentation | Implemented as a **classical GrabCut baseline inside each detected box (not deep learning)**; its masks outline garments in the UI and supply the pixels used for colour. Scored against Fashionpedia ground-truth masks by `training/evaluate_segmentation.py`: mean IoU 0.640 vs 0.540 for a plain box (1,043 validation garments) | Model Report page, `backend/reports/segmentation/` |
| Attribute recognition | **Not implemented** | - |
| Visual embeddings / search | **Partly implemented**: pretrained OpenCLIP/CLIP embeddings, retrieval metrics and an evaluation script exist (results are on the Model Report page once `training/evaluate_embeddings.py` has been run). **No search page yet.** | Model Report page, `backend/reports/embeddings/` |
| Outfit compatibility | **Not implemented** (no compatibility dataset was used) | - |
| Personalised recommendations | **Not implemented** | - |
| FLAN-T5 LoRA stylist | Training scripts exist in `training/` from the original project; **no model was trained or evaluated** | - |

The application shows this same honest status on its Model Report page. When no trained weights are loaded it falls back
to a heuristic demo detector and labels itself "Demo detector".

## Pipeline

upload -> validation -> preprocessing (letterbox to 512 px) -> YOLOv8n detection -> GrabCut mask per detected garment ->
colour extraction from mask pixels -> rule-based advice -> database storage -> result with per-stage timing.

## Frontend pages

Landing, sign in / register, dashboard (upload, detections, advice, scan history with search, export and delete),
and the Model Report page (module status, training curves, test metrics, per-class scores, CPU speed).
