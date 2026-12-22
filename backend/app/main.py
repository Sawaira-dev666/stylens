import csv
import io
import json
import os
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager

import cv2
from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from sqlalchemy import or_
from sqlalchemy.orm import Session

from ml.pipeline import Pipeline

from .auth import create_token, current_user, hash_password, verify_password
from .db import Base, engine, get_db
from .models import Feedback, Scan, User
from .model_info import router as model_router
from .schemas import Credentials, FeedbackIn, TokenOut

MAX_BYTES = int(os.getenv("MAX_UPLOAD_MB", "8")) * 1024 * 1024
ALLOWED = {"image/jpeg", "image/png", "image/webp"}
FRONTEND_ORIGIN = os.getenv("FRONTEND_ORIGIN", "http://localhost:3000")


@asynccontextmanager
async def lifespan(app: FastAPI):
    Base.metadata.create_all(engine)
    app.state.pipeline = Pipeline()  # models are loaded once at start-up
    yield


app = FastAPI(title="StyleLens AI", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in FRONTEND_ORIGIN.split(",")],
    allow_credentials=True, allow_methods=["*"], allow_headers=["*"],
)

app.include_router(model_router)

# ---- simple in-memory rate limiter (use Redis / a gateway in multi-instance production) ----
_hits: dict = defaultdict(deque)


def rate_limit(name: str, limit: int, window: int = 60):
    def dep(request: Request):
        key = (name, request.client.host if request.client else "?")
        q, now = _hits[key], time.time()
        while q and now - q[0] > window:
            q.popleft()
        if len(q) >= limit:
            raise HTTPException(429, "Too many requests, please slow down")
        q.append(now)
    return dep


def scan_out(s: Scan, full: bool = True) -> dict:
    rating = s.feedback[-1].rating if s.feedback else None
    out = {
        "id": s.id, "created_at": s.created_at.isoformat() if s.created_at else None,
        "occasion": s.occasion, "mode": s.mode, "engine": s.engine, "width": s.width, "height": s.height,
        "detections": s.detections, "advice": s.advice_text, "latency_ms": s.latency_ms, "feedback": rating,
    }
    return out


@app.get("/health")
def health(request: Request):
    p = request.app.state.pipeline
    return {"status": "ok", "detector": p.detector.mode, "generator": p.generator.engine}


# ------------------------------------------------------------------ auth
@app.post("/auth/register", response_model=TokenOut, status_code=201, dependencies=[Depends(rate_limit("auth", 20))])
def register(body: Credentials, db: Session = Depends(get_db)):
    email = body.email.strip().lower()
    if db.query(User).filter(User.email == email).first():
        raise HTTPException(409, "An account with this email already exists")
    user = User(email=email, password_hash=hash_password(body.password))
    db.add(user); db.commit(); db.refresh(user)
    return TokenOut(access_token=create_token(user.id), email=user.email)


@app.post("/auth/login", response_model=TokenOut, dependencies=[Depends(rate_limit("auth", 20))])
def login(body: Credentials, db: Session = Depends(get_db)):
    user = db.query(User).filter(User.email == body.email.strip().lower()).first()
    if not user or not verify_password(body.password, user.password_hash):
        raise HTTPException(401, "Incorrect email or password")
    return TokenOut(access_token=create_token(user.id), email=user.email)


@app.get("/auth/me")
def me(user: User = Depends(current_user)):
    return {"id": user.id, "email": user.email}


@app.delete("/auth/me", status_code=204)
def delete_account(user: User = Depends(current_user), db: Session = Depends(get_db)):
    db.delete(user); db.commit()  # cascades to scans, images and feedback


# ------------------------------------------------------------------ scans
@app.post("/scans", status_code=201, dependencies=[Depends(rate_limit("scan", 30))])
def create_scan(
    request: Request,
    file: UploadFile = File(...),
    occasion: str = Form("casual"),
    user: User = Depends(current_user),
    db: Session = Depends(get_db),
):
    if file.content_type not in ALLOWED:
        raise HTTPException(415, "Only JPEG, PNG or WebP images are accepted")
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, f"Image exceeds {MAX_BYTES // 1024 // 1024} MB limit")
    pipe: Pipeline = request.app.state.pipeline
    try:
        img = pipe.decode(data)
    except ValueError as e:
        raise HTTPException(400, str(e))
    result = pipe.run(img, occasion)
    # store a re-encoded, size-capped JPEG (strips metadata such as GPS EXIF)
    h, w = img.shape[:2]
    scale = min(1.0, 1024 / max(h, w))
    small = cv2.resize(img, (int(w * scale), int(h * scale))) if scale < 1 else img
    ok, jpg = cv2.imencode(".jpg", cv2.cvtColor(small, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
    scan = Scan(
        user_id=user.id, image_data=jpg.tobytes(), detections=result["detections"], colours=result["colours"],
        advice_text=result["advice"], latency_ms=result["latency_ms"], occasion=result["occasion"],
        mode=result["mode"], engine=result["engine"], width=result["width"], height=result["height"],
    )
    db.add(scan); db.commit(); db.refresh(scan)
    return scan_out(scan)


@app.get("/scans")
def list_scans(
    q: str = Query("", max_length=60), occasion: str = "", limit: int = Query(50, ge=1, le=200), offset: int = Query(0, ge=0),
    user: User = Depends(current_user), db: Session = Depends(get_db),
):
    query = db.query(Scan).filter(Scan.user_id == user.id)
    if occasion:
        query = query.filter(Scan.occasion == occasion)
    rows = query.order_by(Scan.created_at.desc()).all()
    if q:
        ql = q.lower()
        rows = [r for r in rows if ql in r.advice_text.lower() or any(ql in (d["label"] + d["colour"]).lower() for d in r.detections)]
    total = len(rows)
    return {"total": total, "items": [scan_out(r) for r in rows[offset : offset + limit]]}


@app.get("/scans/export")
def export_scans(format: str = Query("json", pattern="^(json|csv)$"), user: User = Depends(current_user), db: Session = Depends(get_db)):
    rows = db.query(Scan).filter(Scan.user_id == user.id).order_by(Scan.created_at.desc()).all()
    data = [scan_out(r) for r in rows]
    if format == "json":
        return Response(json.dumps(data, indent=2), media_type="application/json",
                        headers={"Content-Disposition": "attachment; filename=stylelens_history.json"})
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["id", "created_at", "occasion", "items", "advice", "total_ms"])
    for d in data:
        items = "; ".join(f"{x['colour']} {x['label']}" for x in d["detections"])
        w.writerow([d["id"], d["created_at"], d["occasion"], items, d["advice"], d["latency_ms"].get("total")])
    return Response(buf.getvalue(), media_type="text/csv",
                    headers={"Content-Disposition": "attachment; filename=stylelens_history.csv"})


def _own_scan(db: Session, scan_id: int, user: User) -> Scan:
    s = db.query(Scan).filter(Scan.id == scan_id, Scan.user_id == user.id).first()
    if not s:
        raise HTTPException(404, "Scan not found")
    return s


@app.get("/scans/{scan_id}")
def get_scan(scan_id: int, user: User = Depends(current_user), db: Session = Depends(get_db)):
    return scan_out(_own_scan(db, scan_id, user))


@app.get("/scans/{scan_id}/image")
def get_scan_image(scan_id: int, user: User = Depends(current_user), db: Session = Depends(get_db)):
    return Response(_own_scan(db, scan_id, user).image_data, media_type="image/jpeg",
                    headers={"Cache-Control": "private, no-store"})   # private photos; scan ids can be reused, so never cache by URL


@app.delete("/scans/{scan_id}", status_code=204)
def delete_scan(scan_id: int, user: User = Depends(current_user), db: Session = Depends(get_db)):
    db.delete(_own_scan(db, scan_id, user)); db.commit()


@app.post("/scans/{scan_id}/feedback")
def feedback(scan_id: int, body: FeedbackIn, user: User = Depends(current_user), db: Session = Depends(get_db)):
    if body.rating not in (1, -1):
        raise HTTPException(422, "rating must be 1 or -1")
    s = _own_scan(db, scan_id, user)
    db.add(Feedback(scan_id=s.id, rating=body.rating, comment=body.comment or ""))
    db.commit()
    return {"ok": True, "rating": body.rating}
