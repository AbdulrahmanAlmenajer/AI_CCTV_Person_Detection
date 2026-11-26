"""Lightweight YOLO11n ONNX person detector with optional low-light CLAHE and tiled (SAHI) inference."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

DEFAULT_YOLO_ONNX = Path(__file__).resolve().parents[1] / "weights" / "EXP001_best_final.onnx"


@dataclass
class Detection:
    """Single detected person bounding box in pixel coordinates (x1, y1, x2, y2)."""

    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    label: str = "person"

    def to_xyxy_int(self, width: int | None = None, height: int | None = None) -> tuple[int, int, int, int]:
        x1, y1, x2, y2 = int(round(self.x1)), int(round(self.y1)), int(round(self.x2)), int(round(self.y2))
        if width is not None:
            x1 = max(0, min(x1, width - 1))
            x2 = max(0, min(x2, width))
        if height is not None:
            y1 = max(0, min(y1, height - 1))
            y2 = max(0, min(y2, height))
        return x1, y1, x2, y2


def apply_clahe_bgr(image_bgr: np.ndarray, clip_limit: float = 2.0) -> np.ndarray:
    """Enhance dark/low-light CCTV frames on the luminance channel without distorting colors."""
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
    enhanced = cv2.merge((clahe.apply(l_chan), a_chan, b_chan))
    return cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)


def nms_boxes(detections: list[Detection], iou_threshold: float) -> list[Detection]:
    """Apply Non-Maximum Suppression across detections."""
    if not detections:
        return []
    boxes = [[d.x1, d.y1, d.x2 - d.x1, d.y2 - d.y1] for d in detections]
    scores = [d.confidence for d in detections]
    indices = cv2.dnn.NMSBoxes(boxes, scores, score_threshold=0.0, nms_threshold=iou_threshold)
    if len(indices) == 0:
        return []
    flat = np.asarray(indices).reshape(-1).tolist()
    return [detections[i] for i in flat]


class PersonDetectorONNX:
    """ONNX Runtime wrapper for the trained YOLO11n person detector."""

    def __init__(self, model_path: str | Path = DEFAULT_YOLO_ONNX, imgsz: int = 640) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(f"YOLO ONNX model not found: {self.model_path}")
        self.imgsz = imgsz
        providers = ort.get_available_providers()
        preferred = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in providers]
        self.session = ort.InferenceSession(str(self.model_path), providers=preferred or ["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def _letterbox(self, image_bgr: np.ndarray) -> tuple[np.ndarray, float, float, float]:
        h, w = image_bgr.shape[:2]
        scale = min(self.imgsz / w, self.imgsz / h)
        new_w, new_h = int(round(w * scale)), int(round(h * scale))
        resized = cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        pad_w, pad_h = (self.imgsz - new_w) / 2.0, (self.imgsz - new_h) / 2.0
        top, bottom = int(round(pad_h - 0.1)), int(round(pad_h + 0.1))
        left, right = int(round(pad_w - 0.1)), int(round(pad_w + 0.1))
        canvas = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = np.transpose(rgb, (2, 0, 1))[None, ...]
        return blob, scale, left, top

    def _decode(
        self, raw_output: np.ndarray, scale: float, pad_x: float, pad_y: float, width: int, height: int, conf: float
    ) -> list[Detection]:
        arr = np.squeeze(raw_output, axis=0)
        if arr.ndim != 2:
            return []
        if arr.shape[0] < arr.shape[1]:
            arr = arr.T  # (8400, 5) -> [cx, cy, w, h, conf]
        scores = arr[:, 4]
        mask = scores >= conf
        if not np.any(mask):
            return []
        filtered = arr[mask]
        cx, cy, bw, bh, sc = filtered[:, 0], filtered[:, 1], filtered[:, 2], filtered[:, 3], filtered[:, 4]
        x1 = np.clip((cx - bw / 2.0 - pad_x) / scale, 0.0, float(width))
        y1 = np.clip((cy - bh / 2.0 - pad_y) / scale, 0.0, float(height))
        x2 = np.clip((cx + bw / 2.0 - pad_x) / scale, 0.0, float(width))
        y2 = np.clip((cy + bh / 2.0 - pad_y) / scale, 0.0, float(height))
        dets: list[Detection] = []
        for idx in range(len(sc)):
            if x2[idx] - x1[idx] >= 2.0 and y2[idx] - y1[idx] >= 2.0:
                dets.append(Detection(float(x1[idx]), float(y1[idx]), float(x2[idx]), float(y2[idx]), float(sc[idx])))
        return dets

    def _detect_single(self, image_bgr: np.ndarray, conf: float, iou: float) -> list[Detection]:
        h, w = image_bgr.shape[:2]
        blob, scale, pad_x, pad_y = self._letterbox(image_bgr)
        raw = self.session.run([self.output_name], {self.input_name: blob})[0]
        candidates = self._decode(raw, scale, pad_x, pad_y, w, h, conf)
        return nms_boxes(candidates, iou)

    def detect(
        self,
        image_bgr: np.ndarray,
        conf: float = 0.25,
        iou: float = 0.45,
        enhance_low_light: bool = False,
        sahi: bool = False,
        tile_overlap: float = 0.2,
    ) -> list[Detection]:
        """Run person detection with optional low-light CLAHE and 2x2 SAHI tiled inference."""
        if image_bgr is None or image_bgr.size == 0:
            return []
        frame = apply_clahe_bgr(image_bgr) if enhance_low_light else image_bgr
        detections = self._detect_single(frame, conf=conf, iou=iou)
        if not sahi:
            return detections

        h, w = frame.shape[:2]
        if w < 640 and h < 640:
            return detections

        tile_w = int(round(w * (0.5 + tile_overlap / 2.0)))
        tile_h = int(round(h * (0.5 + tile_overlap / 2.0)))
        xs = [0, max(0, w - tile_w)]
        ys = [0, max(0, h - tile_h)]
        for ty in ys:
            for tx in xs:
                crop = frame[ty : ty + tile_h, tx : tx + tile_w]
                for det in self._detect_single(crop, conf=conf, iou=iou):
                    detections.append(
                        Detection(
                            x1=det.x1 + tx,
                            y1=det.y1 + ty,
                            x2=det.x2 + tx,
                            y2=det.y2 + ty,
                            confidence=det.confidence,
                        )
                    )
        return nms_boxes(detections, iou)
