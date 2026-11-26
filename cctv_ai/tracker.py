"""Lightweight IoU + OSNet Re-ID multi-object tracker with persistent identity voting."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from .detector import Detection
from .identity import IdentityMatch, cosine_similarity


def bbox_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(0.0, (b[2] - b[0]) * (b[3] - b[1]))
    union = area_a + area_b - inter
    return float(inter / union) if union > 0.0 else 0.0


@dataclass
class _TrackState:
    track_id: int
    bbox: tuple[float, float, float, float]
    confidence: float
    velocity: tuple[float, float] = (0.0, 0.0)
    age: int = 1
    missed: int = 0
    reid_ema: np.ndarray | None = None
    identity_votes: dict[str, float] = field(default_factory=dict)
    locked_identity: str = "Unknown"
    locked_source: str = "unknown"
    locked_score: float = 0.0

    def predict_bbox(self) -> tuple[float, float, float, float]:
        vx, vy = self.velocity
        return (self.bbox[0] + vx, self.bbox[1] + vy, self.bbox[2] + vx, self.bbox[3] + vy)

    def update_identity(self, match: IdentityMatch | None) -> None:
        if match is None or match.name == "Unknown":
            return
        weight = 2.0 if match.source == "face" else 0.8
        self.identity_votes[match.name] = self.identity_votes.get(match.name, 0.0) + max(0.1, match.similarity) * weight
        top_name = max(self.identity_votes, key=self.identity_votes.get)
        self.locked_identity = top_name
        if match.name == top_name:
            self.locked_source = match.source
            self.locked_score = max(self.locked_score, match.similarity)


@dataclass
class TrackedPerson:
    """Tracked person output per frame with stable track_id and resolved identity."""

    track_id: int
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    identity: str = "Unknown"
    identity_score: float = 0.0
    identity_source: str = "unknown"


class PersonTracker:
    """Associates detections across frames using IoU + OSNet Re-ID cosine similarity."""

    def __init__(self, max_missed: int = 15, iou_weight: float = 0.65, min_match_score: float = 0.25) -> None:
        self.max_missed = max_missed
        self.iou_weight = iou_weight
        self.min_match_score = min_match_score
        self._next_id = 1
        self._tracks: list[_TrackState] = []

    def reset(self) -> None:
        self._next_id = 1
        self._tracks.clear()

    def update(
        self,
        detections: list[Detection],
        embeddings: list[np.ndarray | None] | None = None,
        identities: list[IdentityMatch | None] | None = None,
    ) -> list[TrackedPerson]:
        """Match current frame detections to existing tracks and return active tracked persons."""
        if embeddings is None:
            embeddings = [None] * len(detections)
        if identities is None:
            identities = [None] * len(detections)

        if not self._tracks:
            results = []
            for det, emb, ident in zip(detections, embeddings, identities):
                tr = self._create_track(det, emb, ident)
                results.append(self._to_tracked_person(tr))
            return results

        if not detections:
            for tr in self._tracks:
                tr.missed += 1
            self._tracks = [tr for tr in self._tracks if tr.missed <= self.max_missed]
            return []

        n_tr, n_det = len(self._tracks), len(detections)
        score_matrix = np.zeros((n_tr, n_det), dtype=np.float32)

        for i, tr in enumerate(self._tracks):
            pred = tr.predict_bbox()
            for j, det in enumerate(detections):
                det_box = (det.x1, det.y1, det.x2, det.y2)
                iou = bbox_iou(pred, det_box)
                if tr.reid_ema is not None and embeddings[j] is not None:
                    app_sim = max(0.0, cosine_similarity(tr.reid_ema, embeddings[j]))
                    score = self.iou_weight * iou + (1.0 - self.iou_weight) * app_sim
                else:
                    score = iou
                score_matrix[i, j] = score

        row_ind, col_ind = linear_sum_assignment(1.0 - score_matrix)
        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()
        results_by_det: dict[int, TrackedPerson] = {}

        for r, c in zip(row_ind.tolist(), col_ind.tolist()):
            if score_matrix[r, c] >= self.min_match_score:
                tr = self._tracks[r]
                det = detections[c]
                old_cx = (tr.bbox[0] + tr.bbox[2]) / 2.0
                old_cy = (tr.bbox[1] + tr.bbox[3]) / 2.0
                new_cx = (det.x1 + det.x2) / 2.0
                new_cy = (det.y1 + det.y2) / 2.0
                tr.velocity = (0.5 * tr.velocity[0] + 0.5 * (new_cx - old_cx), 0.5 * tr.velocity[1] + 0.5 * (new_cy - old_cy))
                tr.bbox = (det.x1, det.y1, det.x2, det.y2)
                tr.confidence = det.confidence
                tr.age += 1
                tr.missed = 0
                if embeddings[c] is not None:
                    if tr.reid_ema is None:
                        tr.reid_ema = embeddings[c]
                    else:
                        blended = 0.7 * tr.reid_ema + 0.3 * embeddings[c]
                        norm = float(np.linalg.norm(blended))
                        tr.reid_ema = (blended / norm).astype(np.float32) if norm > 1e-8 else embeddings[c]
                tr.update_identity(identities[c])
                matched_tracks.add(r)
                matched_dets.add(c)
                results_by_det[c] = self._to_tracked_person(tr)

        for i, tr in enumerate(self._tracks):
            if i not in matched_tracks:
                tr.missed += 1

        self._tracks = [tr for tr in self._tracks if tr.missed <= self.max_missed]

        for j, det in enumerate(detections):
            if j not in matched_dets:
                tr = self._create_track(det, embeddings[j], identities[j])
                results_by_det[j] = self._to_tracked_person(tr)

        return [results_by_det[j] for j in range(len(detections))]

    def _create_track(self, det: Detection, emb: np.ndarray | None, ident: IdentityMatch | None) -> _TrackState:
        tr = _TrackState(
            track_id=self._next_id,
            bbox=(det.x1, det.y1, det.x2, det.y2),
            confidence=det.confidence,
            reid_ema=emb,
        )
        tr.update_identity(ident)
        self._next_id += 1
        self._tracks.append(tr)
        return tr

    @staticmethod
    def _to_tracked_person(tr: _TrackState) -> TrackedPerson:
        return TrackedPerson(
            track_id=tr.track_id,
            x1=tr.bbox[0],
            y1=tr.bbox[1],
            x2=tr.bbox[2],
            y2=tr.bbox[3],
            confidence=tr.confidence,
            identity=tr.locked_identity,
            identity_score=round(tr.locked_score, 4),
            identity_source=tr.locked_source,
        )
