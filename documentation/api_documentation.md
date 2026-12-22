# API documentation (FastAPI, http://localhost:8000, interactive docs at /docs)

| Method | Path | Auth | Purpose |
|---|---|---|---|
| GET | /health | no | Status, which detector (`yolov8` or `demo`) and which text engine are loaded |
| POST | /auth/register | no | Create an account (rate limited), returns a JWT |
| POST | /auth/login | no | Log in, returns a JWT |
| GET | /auth/me | yes | Current user |
| DELETE | /auth/me | yes | Delete the account and all its scans |
| POST | /scans | yes | Upload a photo (JPEG/PNG/WebP, max 8 MB) with an `occasion`; runs the pipeline and stores the result |
| GET | /scans | yes | List own scans; filters `q` (text/colour) and `occasion` |
| GET | /scans/export | yes | Export own scans as JSON or CSV (`format`) |
| GET | /scans/{id} | yes | One scan with detections, colours, advice and timings |
| GET | /scans/{id}/image | yes | The stored photo (own scans only) |
| POST | /scans/{id}/feedback | yes | Thumbs up/down (`rating` 1 or -1) |
| DELETE | /scans/{id} | yes | Delete a scan |
| GET | /models | no | Honest status of every module (evaluated, demo, classical, rule-based, not implemented) |
| GET | /models/detector/report | no | Training curve and evaluation results read from `backend/reports/detector/` |
| GET | /models/segmentation/report | no | GrabCut segmentation evaluation read from `backend/reports/segmentation/` |
| GET | /models/embeddings/report | no | Embedding retrieval evaluation read from `backend/reports/embeddings/` |

Each detection in a scan contains: `label` (full Fashionpedia name), `name` (short name), `category`, `confidence`,
`box` (normalised x, y, width, height in the original image), `colour` (name or "unknown"), `hex`, `polygon` (garment outline as
normalised [x, y] points in the original image; empty when no mask was computed) and `mask_method` (`grabcut`, `box` or null).
The scan also carries per-stage latencies in milliseconds (preprocess, detection, segmentation, colour, generation, total), the
detector `mode` and the text engine.

The model report endpoints return files' contents only. Local file paths and OS details are removed before sending.
