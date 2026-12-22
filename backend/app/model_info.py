"""Read-only endpoints behind the Model Report page. Public: they expose model metadata and published metrics only."""
import os
from pathlib import Path

from fastapi import APIRouter, Request

from ml.reporting import build_report, load_embedding_report, load_seg_report, registry

router = APIRouter(prefix="/models", tags=["models"])
_REPORTS = Path(os.getenv("REPORT_DIR", Path(__file__).resolve().parents[1] / "reports"))
REPORT_DIR = _REPORTS / "detector"
SEG_DIR = _REPORTS / "segmentation"
EMB_DIR = _REPORTS / "embeddings"


@router.get("")
def list_models(request: Request):
    pipeline = getattr(request.app.state, "pipeline", None)
    mode = getattr(getattr(pipeline, "detector", None), "mode", "unknown")
    seg_mode = getattr(pipeline, "segmentation", "off")
    return {"detector_mode": mode, "segmentation_mode": seg_mode,
            "models": registry(mode, build_report(REPORT_DIR), load_seg_report(SEG_DIR), seg_mode, load_embedding_report(EMB_DIR))}


@router.get("/detector/report")
def detector_report():
    return build_report(REPORT_DIR)


@router.get("/segmentation/report")
def segmentation_report():
    return load_seg_report(SEG_DIR)


@router.get("/embeddings/report")
def embedding_report():
    return load_embedding_report(EMB_DIR)
