# Installation and execution (Windows, PowerShell)

Tested with Python 3.14, Node.js 24, Windows 11. A GPU is not required for running the application.

## Backend
```powershell
cd stylelens\backend
py -3.14 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt -r requirements-dev.txt
pip install ultralytics                     # needed for the trained detector
Copy-Item .env.example .env
New-Item -ItemType Directory -Force weights | Out-Null
Copy-Item <path>\best.pt weights\best.pt   # without this the app runs in Demo mode
uvicorn app.main:app --port 8000
```
Check http://localhost:8000/health: `"detector":"yolov8"` means the trained model is loaded.

## Optional: visual embeddings
```powershell
pip install -r requirements-embeddings.txt      # open_clip_torch; downloads model weights on first use (several hundred MB each)
cd ..
python training\evaluate_embeddings.py --root <fashionpedia folder>
```

## Model report files
Copy `results.csv` and `eval_summary.json` from your detector run into `backend\reports\detector\`.

## Frontend
```powershell
cd stylelens\frontend
Copy-Item .env.local.example .env.local
npm install
npm run dev
```
Open http://localhost:3000, register, upload a photo. The Model report page is linked from the dashboard.

## Tests
```powershell
cd stylelens\backend
pytest
```

## Reproducing the detector
1. Download Fashionpedia (see `dataset_documentation.md`) and extract the images.
2. `python training\prepare_fashionpedia.py --root <fashionpedia folder> --out <yolo folder>`
3. `python training\preview_labels.py --out <yolo folder>` to inspect the labels.
4. Train on a GPU with `notebooks/stylelens_detector_colab.ipynb` (or `training/train_detector.py`).
5. `python training\evaluate_detector.py --weights <best.pt> --data <yolo folder>\data.yaml` (CPU is fine).
