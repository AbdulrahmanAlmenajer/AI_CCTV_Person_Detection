"""FastAPI server for YOLO11n person detection, YuNet+SFace identity, OSNet Re-ID, tracking, and zone alerts."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

from .pipeline import CCTVAnalyzer
from .zones import ZoneDefinition

ROOT_DIR = Path(__file__).resolve().parents[1]

app = FastAPI(
    title="AI CCTV Person Detection & Identity API",
    version="2.0.0",
    description="Zero-training ONNX pipeline: YOLO11n person detection + YuNet/SFace face ID + OSNet Re-ID + Tracking + Zones.",
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

_analyzer: CCTVAnalyzer | None = None


def get_analyzer() -> CCTVAnalyzer:
    global _analyzer
    if _analyzer is None:
        _analyzer = CCTVAnalyzer()
    return _analyzer


def _decode_upload_image(raw_bytes: bytes) -> np.ndarray:
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Invalid or unsupported image file.")
    return img


@app.get("/", include_in_schema=False)
def serve_web_app():
    html = ROOT_DIR / "ai_cctv_target_search_yolo11n.html"
    if not html.is_file():
        return JSONResponse({"status": "ok", "docs": "/docs"})
    return FileResponse(html)


@app.get("/lab", include_in_schema=False)
def serve_detector_lab():
    html = ROOT_DIR / "cctv_person_detector.html"
    if not html.is_file():
        raise HTTPException(status_code=404, detail="Lab HTML not found.")
    return FileResponse(html)


@app.get("/weights/{filename}", include_in_schema=False)
def serve_onnx_weight(filename: str):
    weights_dir = (ROOT_DIR / "weights").resolve()
    target = (weights_dir / filename).resolve()
    if not target.is_relative_to(weights_dir) or target.suffix.lower() != ".onnx" or not target.is_file():
        raise HTTPException(status_code=404, detail="ONNX weight not found.")
    return FileResponse(target, media_type="application/octet-stream")


@app.get("/health")
def health():
    az = get_analyzer()
    return {
        "status": "ok",
        "models": {
            "yolo_onnx": az.detector.model_path.exists(),
            "yunet_face_detector": az.identity.face_detector is not None,
            "sface_face_recognizer": az.identity.face_recognizer is not None,
            "osnet_reid": az.identity.reid_session is not None,
        },
        "enrolled_identities": len(az.identity.gallery.profiles),
    }


@app.get("/identities")
def list_identities():
    az = get_analyzer()
    return {"identities": az.identity.gallery.list_identities()}


@app.post("/identities/enroll")
async def enroll_identity(
    name: str = Form(...),
    image: UploadFile = File(...),
    note: str = Form(""),
):
    az = get_analyzer()
    img = _decode_upload_image(await image.read())
    try:
        profile = az.identity.enroll_from_image(name=name, image_bgr=img, note=note)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"status": "enrolled", "profile": profile}


@app.delete("/identities/{name}")
def delete_identity(name: str):
    az = get_analyzer()
    removed = az.identity.gallery.remove(name)
    if not removed:
        raise HTTPException(status_code=404, detail=f"Identity '{name}' not found.")
    return {"status": "deleted", "name": name}


@app.post("/predict")
async def predict_single(
    image: UploadFile = File(...),
    conf: float = Form(0.25),
    iou: float = Form(0.45),
    identify: bool = Form(True),
    enhance_low_light: bool = Form(False),
    sahi: bool = Form(False),
):
    az = get_analyzer()
    img = _decode_upload_image(await image.read())
    return az.analyze_image(
        img,
        conf=conf,
        iou=iou,
        identify=identify,
        enhance_low_light=enhance_low_light,
        sahi=sahi,
    )


@app.post("/search-video")
async def search_video(
    target_image: UploadFile = File(...),
    video: UploadFile = File(...),
    conf: float = Form(0.25),
    sim_threshold: float = Form(0.68),
    fps: float = Form(1.0),
    enhance_low_light: bool = Form(False),
    sahi: bool = Form(False),
):
    az = get_analyzer()
    target_img = _decode_upload_image(await target_image.read())
    suffix = Path(video.filename or "video.mp4").suffix or ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(await video.read())
        vid_path = tmp.name

    try:
        return az.search_target_in_video(
            target_bgr=target_img,
            video_path=vid_path,
            conf=conf,
            sim_threshold=sim_threshold,
            sample_fps=fps,
            enhance_low_light=enhance_low_light,
            sahi=sahi,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        if os.path.exists(vid_path):
            os.remove(vid_path)


@app.post("/analyze-video")
async def analyze_video(
    video: UploadFile = File(...),
    conf: float = Form(0.25),
    fps: float = Form(3.0),
    identify: bool = Form(True),
    enhance_low_light: bool = Form(False),
    sahi: bool = Form(False),
    zones_json: str = Form("[]"),
):
    az = get_analyzer()
    try:
        raw_zones = json.loads(zones_json or "[]")
        zones = [
            ZoneDefinition(
                name=str(z["name"]),
                points=[(float(pt[0]), float(pt[1])) for pt in z["points"]],
                normalized=bool(z.get("normalized", True)),
                max_occupancy=int(z.get("max_occupancy", 0)),
            )
            for z in raw_zones
        ]
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid zones_json: {exc}") from exc

    suffix = Path(video.filename or "video.mp4").suffix or ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(await video.read())
        vid_path = tmp.name

    try:
        return az.analyze_video_stream(
            source=vid_path,
            conf=conf,
            sample_fps=fps,
            identify=identify,
            enhance_low_light=enhance_low_light,
            sahi=sahi,
            zones=zones,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        if os.path.exists(vid_path):
            os.remove(vid_path)


def main() -> None:
    import uvicorn

    host = os.environ.get("CCTV_HOST", "127.0.0.1")
    port = int(os.environ.get("CCTV_PORT", "8000"))
    uvicorn.run("cctv_ai.server:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    main()
