# StyleLens AI

> **Status of this build (read first).** Only the garment detector is a trained deep-learning model: YOLOv8n fine-tuned on
> Fashionpedia (27 classes), **test mAP50-95 0.462, validation 0.451**, about 69 ms per image on a laptop CPU. Colour extraction
> and garment segmentation (GrabCut masks) are classical algorithms, not deep learning, and the advice is rule-based text.
> The GrabCut masks reach a mean IoU of 0.64 against Fashionpedia ground truth (0.54 for the plain box). Attributes, visual search,
> outfit compatibility and recommendations are **not implemented**. Evidence and limits: the `documentation/` folder and the **Model report** page in the app.
> The DeepFashion2 and FLAN-T5 instructions further down come from the original project and were **not** used for the reported
> results; those come from `training/prepare_fashionpedia.py`, `train_detector.py` and `evaluate_detector.py`.


Photo → garment detection → colour measurement → styling advice. Blue-themed Next.js frontend, FastAPI backend, SQLite (local) or Supabase PostgreSQL.

```
stylelens/
  backend/    FastAPI app (app/) + ML pipeline (ml/) + tests/
  frontend/   Next.js 14 app (landing, auth, dashboard)
  training/   YOLOv8n fine-tune, corpus builder, FLAN-T5 LoRA fine-tune, text evaluation
```

## Run it locally

**Backend** (Python 3.10+)
```bash
cd backend
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt -r requirements-dev.txt
cp .env.example .env                                   # set JWT_SECRET
pytest                                                 # optional: run the API tests
uvicorn app.main:app --reload --port 8000              # docs at http://localhost:8000/docs
```

**Frontend** (Node 18+)
```bash
cd frontend
cp .env.local.example .env.local
npm install
npm run dev                                            # http://localhost:3000
```
Register an account, upload an outfit photo, pick an occasion, and press **Analyse outfit**.

## Two operating modes (shown in the UI badge and `/health`)

| Stage | Without trained models (default) | With trained models |
|---|---|---|
| Detection | **Demo mode**: GrabCut finds the person/object and splits it into top / trousers / shoes regions. Not a learned detector. | Put `best.pt` in `backend/weights/` → fine-tuned YOLOv8n (`pip install -r requirements-ml.txt`) |
| Colour | LAB k-means (k=3) + CIEDE2000 naming (always real) | same |
| Advice | Rule engine (colour-wheel harmony, occasion, accessory) | Put the model folder in `backend/models/flan-t5-styling` → FLAN-T5-Small, beam search |

Demo mode lets the whole product work immediately; it is not a substitute for the trained detector described in the report. Real accuracy figures must come from your own training runs.

## Train the models (free Colab/Kaggle GPU)
```bash
pip install -r backend/requirements-ml.txt
python training/yolo_finetune.py --data path/to/deepfashion2/data.yaml   # → backend/weights/best.pt
python training/build_corpus.py --n 3000 --out data                      # bootstrap corpus, leakage-free split
python training/t5_lora_finetune.py --data data                          # → backend/models/flan-t5-styling
python training/evaluate_text.py --model backend/models/flan-t5-styling  # ROUGE-L, BLEU, BERTScore, grounding
```
Rule-generated targets are a bootstrap; extend with reviewed LLM-drafted examples and a hand-verified gold set as the report requires.

## Deploy (free tiers)
- **Supabase**: create a project, set `DATABASE_URL` to its Postgres URI. Images are stored in the database, so ephemeral hosts are safe.
- **Backend** (Render / Hugging Face Spaces): `uvicorn app.main:app --host 0.0.0.0 --port $PORT`; set `JWT_SECRET`, `DATABASE_URL`, `FRONTEND_ORIGIN`.
- **Frontend** (Vercel): set `NEXT_PUBLIC_API_URL` to the backend URL.

## API
`POST /auth/register` · `POST /auth/login` · `DELETE /auth/me` · `POST /scans` · `GET /scans?q=&occasion=` · `GET /scans/export?format=json|csv` · `GET|DELETE /scans/{id}` · `GET /scans/{id}/image` · `POST /scans/{id}/feedback`

## Security notes
bcrypt hashes, short-lived JWT, per-user query filtering, upload type/size/decode validation, EXIF stripped by re-encoding, in-memory rate limiting (use a shared store if you run multiple instances), CORS limited to `FRONTEND_ORIGIN`. Use HTTPS and a strong `JWT_SECRET` in production. Store the JWT in `localStorage` is a simplification; consider httpOnly cookies for production hardening.
