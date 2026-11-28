"""High-level CCTV analysis pipeline: image, video/RTSP stream, target search, and annotations."""

from __future__ import annotations

import base64
import time
from pathlib import Path

import cv2
import numpy as np

from .detector import DEFAULT_YOLO_ONNX, Detection, PersonDetectorONNX
from .identity import IdentityEngine, IdentityMatch, cosine_similarity
from .tracker import PersonTracker, TrackedPerson
from .zones import ZoneDefinition, ZoneMonitor


def annotate_frame(
    frame_bgr: np.ndarray,
    persons: list[TrackedPerson] | list[Detection],
    zones: list[ZoneDefinition] | None = None,
) -> np.ndarray:
    """Draw bounding boxes, track IDs, identities, and watch zones on a BGR frame."""
    canvas = frame_bgr.copy()
    h, w = canvas.shape[:2]

    if zones:
        for z in zones:
            if len(z.points) >= 3:
                poly = z.to_pixel_polygon(w, h)
                cv2.polylines(canvas, [poly], isClosed=True, color=(0, 195, 255), thickness=2)
                cv2.putText(canvas, z.name, tuple(poly[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 195, 255), 2)

    for item in persons:
        x1, y1, x2, y2 = int(round(item.x1)), int(round(item.y1)), int(round(item.x2)), int(round(item.y2))
        if isinstance(item, TrackedPerson):
            known = item.identity != "Unknown"
            color = (16, 185, 129) if known else (56, 189, 248)
            label = f"#{item.track_id} {item.identity}" if known else f"#{item.track_id} person"
            label += f" {item.confidence:.0%}"
        else:
            color = (56, 189, 248)
            label = f"person {item.confidence:.0%}"
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        ty = max(th + 6, y1)
        cv2.rectangle(canvas, (x1, ty - th - 6), (x1 + tw + 8, ty), color, -1)
        cv2.putText(canvas, label, (x1 + 4, ty - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (15, 23, 42), 1, cv2.LINE_AA)
    return canvas


def _encode_jpeg_data_url(crop_bgr: np.ndarray, max_size: tuple[int, int] = (140, 180)) -> str:
    h, w = crop_bgr.shape[:2]
    scale = min(max_size[0] / max(w, 1), max_size[1] / max(h, 1), 1.0)
    if scale < 1.0:
        crop_bgr = cv2.resize(crop_bgr, (max(1, int(w * scale)), max(1, int(h * scale))))
    ok, buf = cv2.imencode(".jpg", crop_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
    if not ok:
        return ""
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


class CCTVAnalyzer:
    """Unified analyzer combining YOLO11n detection, YuNet+SFace identity, OSNet Re-ID, tracking, and zones."""

    def __init__(
        self,
        yolo_path: str | Path = DEFAULT_YOLO_ONNX,
        gallery_dir: str | Path | None = None,
    ) -> None:
        self.detector = PersonDetectorONNX(yolo_path)
        self.identity = IdentityEngine(gallery_dir=gallery_dir) if gallery_dir else IdentityEngine()

    def analyze_image(
        self,
        image_bgr: np.ndarray,
        conf: float = 0.25,
        iou: float = 0.45,
        identify: bool = True,
        enhance_low_light: bool = False,
        sahi: bool = False,
        face_threshold: float = 0.363,
        reid_threshold: float = 0.68,
    ) -> dict:
        """Detect persons in a single BGR image and optionally recognize identities."""
        t0 = time.perf_counter()
        h, w = image_bgr.shape[:2]
        dets = self.detector.detect(image_bgr, conf=conf, iou=iou, enhance_low_light=enhance_low_light, sahi=sahi)
        results = []
        for det in dets:
            x1, y1, x2, y2 = det.to_xyxy_int(w, h)
            entry = {
                "x1": round(det.x1, 2),
                "y1": round(det.y1, 2),
                "x2": round(det.x2, 2),
                "y2": round(det.y2, 2),
                "confidence": round(det.confidence, 4),
                "label": "person",
            }
            if identify:
                match, _ = self.identity.identify_crop(
                    image_bgr,
                    (x1, y1, x2, y2),
                    face_threshold=face_threshold,
                    reid_threshold=reid_threshold,
                )
                entry["identity"] = match.name
                entry["identity_score"] = round(match.similarity, 4)
                entry["identity_source"] = match.source
                if match.face_bbox is not None:
                    entry["face_bbox"] = list(match.face_bbox)
            results.append(entry)

        return {
            "detections": results,
            "person_count": len(results),
            "inference_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def search_target_in_video(
        self,
        target_bgr: np.ndarray,
        video_path: str | Path,
        conf: float = 0.25,
        sim_threshold: float = 0.68,
        sample_fps: float = 1.0,
        enhance_low_light: bool = False,
        sahi: bool = False,
    ) -> dict:
        """Find all appearances of a target person image inside a video using Face + OSNet Re-ID."""
        target_face, _ = self.identity.extract_face_embedding(target_bgr)
        target_reid = self.identity.extract_reid_embedding(target_bgr)
        if target_face is None and target_reid is None:
            raise ValueError("Could not extract face or body features from the target image.")

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"Could not open video source: {video_path}")

        src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        step = max(1, int(round(src_fps / max(sample_fps, 0.25))))
        matches = []
        frame_idx = 0
        scanned = 0
        t0 = time.perf_counter()

        try:
            while True:
                ok, frame_bgr = cap.read()
                if not ok:
                    break
                if frame_idx % step == 0:
                    scanned += 1
                    ts = frame_idx / src_fps
                    h, w = frame_bgr.shape[:2]
                    dets = self.detector.detect(
                        frame_bgr, conf=conf, enhance_low_light=enhance_low_light, sahi=sahi
                    )
                    for det in dets:
                        x1, y1, x2, y2 = det.to_xyxy_int(w, h)
                        crop = frame_bgr[y1:y2, x1:x2]
                        if crop.shape[0] < 12 or crop.shape[1] < 12:
                            continue

                        reid_sim = 0.0
                        if target_reid is not None:
                            cand_reid = self.identity.extract_reid_embedding(crop)
                            if cand_reid is not None:
                                reid_sim = cosine_similarity(target_reid, cand_reid)

                        face_sim = 0.0
                        if target_face is not None:
                            cand_face, _ = self.identity.extract_face_embedding(crop)
                            if cand_face is not None:
                                face_sim = cosine_similarity(target_face, cand_face)

                        if target_face is not None and face_sim >= 0.363:
                            # Boost normalized score when face matches directly
                            score = max(reid_sim, min(1.0, 0.55 + face_sim * 0.65))
                            match_source = "face+reid" if reid_sim > 0 else "face"
                        else:
                            score = reid_sim
                            match_source = "reid"

                        if score >= sim_threshold:
                            matches.append(
                                {
                                    "timestamp": round(ts, 2),
                                    "frame_index": frame_idx,
                                    "similarity": round(float(score), 4),
                                    "face_similarity": round(float(face_sim), 4),
                                    "reid_similarity": round(float(reid_sim), 4),
                                    "match_source": match_source,
                                    "confidence": round(det.confidence, 4),
                                    "bbox": [x1, y1, x2, y2],
                                    "snapshot": _encode_jpeg_data_url(crop),
                                }
                            )
                frame_idx += 1
        finally:
            cap.release()

        return {
            "scanned_frames": scanned,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "matches": matches,
        }

    def analyze_video_stream(
        self,
        source: str | int,
        conf: float = 0.25,
        sample_fps: float = 5.0,
        max_frames: int | None = None,
        identify: bool = True,
        enhance_low_light: bool = False,
        sahi: bool = False,
        zones: list[ZoneDefinition] | None = None,
        save_video_path: str | Path | None = None,
    ) -> dict:
        """Run tracking, identity locking, and zone monitoring on a video file, webcam, or RTSP stream."""
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise ValueError(f"Could not open video/stream source: {source}")

        src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)
        step = max(1, int(round(src_fps / max(sample_fps, 0.25))))

        writer = None
        if save_video_path is not None:
            out_path = Path(save_video_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            writer = cv2.VideoWriter(
                str(out_path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                max(1.0, min(src_fps, sample_fps)),
                (width, height),
            )

        tracker = PersonTracker()
        zone_monitor = ZoneMonitor(zones)
        events = []
        alerts = []
        seen_identities: dict[int, str] = {}
        track_summaries: dict[int, dict] = {}
        frame_idx = 0
        scanned = 0
        t0 = time.perf_counter()

        try:
            while True:
                ok, frame_bgr = cap.read()
                if not ok:
                    break
                if frame_idx % step == 0:
                    scanned += 1
                    ts = frame_idx / src_fps
                    dets = self.detector.detect(
                        frame_bgr, conf=conf, enhance_low_light=enhance_low_light, sahi=sahi
                    )
                    embs: list[np.ndarray | None] = []
                    matches: list[IdentityMatch | None] = []
                    for det in dets:
                        x1, y1, x2, y2 = det.to_xyxy_int(width, height)
                        if identify:
                            m, emb = self.identity.identify_crop(frame_bgr, (x1, y1, x2, y2))
                            embs.append(emb)
                            matches.append(m)
                        else:
                            crop = frame_bgr[y1:y2, x1:x2]
                            embs.append(self.identity.extract_reid_embedding(crop))
                            matches.append(None)

                    tracked = tracker.update(dets, embs, matches)
                    for person in tracked:
                        if person.identity != "Unknown":
                            seen_identities[person.track_id] = person.identity
                        elif person.track_id not in seen_identities:
                            seen_identities[person.track_id] = "Unknown"

                        ts_r = round(ts, 2)
                        summary = track_summaries.get(person.track_id)
                        bbox_round = [round(person.x1, 1), round(person.y1, 1), round(person.x2, 1), round(person.y2, 1)]
                        should_snap = summary is None or person.confidence > summary["best_confidence"]
                        snap = ""
                        if should_snap:
                            bx1 = max(0, min(width - 1, int(round(person.x1))))
                            by1 = max(0, min(height - 1, int(round(person.y1))))
                            bx2 = max(bx1 + 1, min(width, int(round(person.x2))))
                            by2 = max(by1 + 1, min(height, int(round(person.y2))))
                            crop = frame_bgr[by1:by2, bx1:bx2]
                            if crop.size > 0:
                                snap = _encode_jpeg_data_url(crop)

                        if summary is None:
                            track_summaries[person.track_id] = {
                                "track_id": person.track_id,
                                "identity": person.identity,
                                "identity_score": round(person.identity_score, 4),
                                "first_seen": ts_r,
                                "last_seen": ts_r,
                                "first_frame": frame_idx,
                                "appearances": 1,
                                "best_confidence": round(person.confidence, 4),
                                "best_bbox": bbox_round,
                                "snapshot": snap,
                            }
                        else:
                            summary["last_seen"] = ts_r
                            summary["appearances"] += 1
                            if person.identity != "Unknown":
                                summary["identity"] = person.identity
                                summary["identity_score"] = max(summary["identity_score"], round(person.identity_score, 4))
                            if person.confidence > summary["best_confidence"]:
                                summary["best_confidence"] = round(person.confidence, 4)
                                summary["best_bbox"] = bbox_round
                                if snap:
                                    summary["snapshot"] = snap

                    frame_alerts = zone_monitor.evaluate(tracked, width, height, timestamp=ts)
                    for al in frame_alerts:
                        alerts.append(
                            {
                                "zone_name": al.zone_name,
                                "alert_type": al.alert_type,
                                "timestamp": al.timestamp,
                                "track_ids": al.track_ids,
                                "identities": al.identities,
                                "occupancy": al.occupancy,
                            }
                        )

                    events.append(
                        {
                            "frame_index": frame_idx,
                            "timestamp": round(ts, 2),
                            "person_count": len(tracked),
                            "persons": [
                                {
                                    "track_id": p.track_id,
                                    "identity": p.identity,
                                    "identity_score": p.identity_score,
                                    "identity_source": p.identity_source,
                                    "confidence": round(p.confidence, 4),
                                    "bbox": [round(p.x1, 1), round(p.y1, 1), round(p.x2, 1), round(p.y2, 1)],
                                }
                                for p in tracked
                            ],
                        }
                    )

                    if writer is not None:
                        writer.write(annotate_frame(frame_bgr, tracked, zones))

                    if max_frames is not None and scanned >= max_frames:
                        break
                frame_idx += 1
        finally:
            cap.release()
            if writer is not None:
                writer.release()

        return {
            "scanned_frames": scanned,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "unique_tracks": len(seen_identities),
            "identified_persons": sorted({name for name in seen_identities.values() if name != "Unknown"}),
            "tracks": [track_summaries[tid] for tid in sorted(track_summaries)],
            "alerts": alerts,
            "timeline": events,
        }
