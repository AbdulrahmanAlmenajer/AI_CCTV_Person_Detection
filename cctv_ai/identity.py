"""Zero-training Person Identity Recognition (YuNet + SFace) and Appearance Re-ID (OSNet x0.25)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

WEIGHTS_DIR = Path(__file__).resolve().parents[1] / "weights"
DEFAULT_YUNET_ONNX = WEIGHTS_DIR / "face_detection_yunet_2023mar.onnx"
DEFAULT_SFACE_ONNX = WEIGHTS_DIR / "face_recognition_sface_2021dec.onnx"
DEFAULT_OSNET_ONNX = WEIGHTS_DIR / "osnet_x0_25_msmt17.onnx"
DEFAULT_GALLERY_DIR = Path(__file__).resolve().parents[1] / "identities"


@dataclass
class IdentityMatch:
    """Identity recognition result for a detected person."""

    name: str
    similarity: float
    source: str  # "face" | "reid" | "unknown"
    face_bbox: tuple[int, int, int, int] | None = None


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two 1D vectors."""
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom < 1e-8:
        return 0.0
    return float(np.dot(a, b) / denom)


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    return (vec / norm).astype(np.float32) if norm > 1e-8 else vec.astype(np.float32)


class IdentityGallery:
    """Persistent gallery storing enrolled people's face and body Re-ID embeddings."""

    def __init__(self, gallery_dir: str | Path = DEFAULT_GALLERY_DIR) -> None:
        self.gallery_dir = Path(gallery_dir)
        self.gallery_dir.mkdir(parents=True, exist_ok=True)
        self.meta_path = self.gallery_dir / "gallery.json"
        self.emb_path = self.gallery_dir / "embeddings.npz"
        self.profiles: dict[str, dict] = {}
        self.face_vectors: dict[str, np.ndarray] = {}
        self.reid_vectors: dict[str, np.ndarray] = {}
        self.load()

    def load(self) -> None:
        if self.meta_path.is_file():
            self.profiles = json.loads(self.meta_path.read_text(encoding="utf-8"))
        else:
            self.profiles = {}
        self.face_vectors = {}
        self.reid_vectors = {}
        if self.emb_path.is_file():
            with np.load(self.emb_path, allow_pickle=False) as data:
                for key in data.files:
                    if key.startswith("face::"):
                        self.face_vectors[key[6:]] = data[key].astype(np.float32)
                    elif key.startswith("reid::"):
                        self.reid_vectors[key[6:]] = data[key].astype(np.float32)

    def save(self) -> None:
        self.gallery_dir.mkdir(parents=True, exist_ok=True)
        self.meta_path.write_text(json.dumps(self.profiles, ensure_ascii=False, indent=2), encoding="utf-8")
        arrays: dict[str, np.ndarray] = {}
        for name, vec in self.face_vectors.items():
            arrays[f"face::{name}"] = vec.astype(np.float32)
        for name, vec in self.reid_vectors.items():
            arrays[f"reid::{name}"] = vec.astype(np.float32)
        np.savez(self.emb_path, **arrays)

    def enroll(
        self,
        name: str,
        face_embedding: np.ndarray | None = None,
        reid_embedding: np.ndarray | None = None,
        note: str = "",
    ) -> dict:
        """Add or update an identity by averaging new samples with existing embeddings."""
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("Identity name must not be empty.")
        if face_embedding is None and reid_embedding is None:
            raise ValueError("At least one face or body embedding is required to enroll an identity.")

        profile = self.profiles.get(clean_name, {"samples": 0, "has_face": False, "has_reid": False, "note": ""})
        if face_embedding is not None:
            if clean_name in self.face_vectors:
                combined = self.face_vectors[clean_name] * max(1, profile["samples"]) + _l2_normalize(face_embedding)
                self.face_vectors[clean_name] = _l2_normalize(combined)
            else:
                self.face_vectors[clean_name] = _l2_normalize(face_embedding)
            profile["has_face"] = True

        if reid_embedding is not None:
            if clean_name in self.reid_vectors:
                combined = self.reid_vectors[clean_name] * max(1, profile["samples"]) + _l2_normalize(reid_embedding)
                self.reid_vectors[clean_name] = _l2_normalize(combined)
            else:
                self.reid_vectors[clean_name] = _l2_normalize(reid_embedding)
            profile["has_reid"] = True

        profile["samples"] = int(profile.get("samples", 0)) + 1
        if note:
            profile["note"] = note
        self.profiles[clean_name] = profile
        self.save()
        return {"name": clean_name, **profile}

    def remove(self, name: str) -> bool:
        existed = name in self.profiles or name in self.face_vectors or name in self.reid_vectors
        self.profiles.pop(name, None)
        self.face_vectors.pop(name, None)
        self.reid_vectors.pop(name, None)
        if existed:
            self.save()
        return existed

    def list_identities(self) -> list[dict]:
        return [{"name": name, **meta} for name, meta in sorted(self.profiles.items())]


class IdentityEngine:
    """Lightweight ONNX engine combining YuNet + SFace (Face ID) and OSNet x0.25 (Body Re-ID)."""

    _IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
    _IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)

    def __init__(
        self,
        yunet_path: str | Path = DEFAULT_YUNET_ONNX,
        sface_path: str | Path = DEFAULT_SFACE_ONNX,
        osnet_path: str | Path = DEFAULT_OSNET_ONNX,
        gallery_dir: str | Path = DEFAULT_GALLERY_DIR,
        face_score_threshold: float = 0.6,
    ) -> None:
        self.yunet_path = Path(yunet_path)
        self.sface_path = Path(sface_path)
        self.osnet_path = Path(osnet_path)
        self.gallery = IdentityGallery(gallery_dir)

        self.face_detector = (
            cv2.FaceDetectorYN.create(str(self.yunet_path), "", (320, 320), face_score_threshold, 0.3, 5000)
            if self.yunet_path.is_file()
            else None
        )
        self.face_recognizer = (
            cv2.FaceRecognizerSF.create(str(self.sface_path), "")
            if self.sface_path.is_file()
            else None
        )
        self.reid_session = (
            ort.InferenceSession(str(self.osnet_path), providers=["CPUExecutionProvider"])
            if self.osnet_path.is_file()
            else None
        )
        self.reid_input_name = self.reid_session.get_inputs()[0].name if self.reid_session else None

    def extract_face_embedding(self, image_bgr: np.ndarray) -> tuple[np.ndarray | None, tuple[int, int, int, int] | None]:
        """Detect the largest face in image_bgr and extract its 128-d L2-normalized SFace embedding."""
        if self.face_detector is None or self.face_recognizer is None:
            return None, None
        if image_bgr is None or image_bgr.size == 0:
            return None, None
        h, w = image_bgr.shape[:2]
        if w < 24 or h < 24:
            return None, None
        self.face_detector.setInputSize((w, h))
        _, faces = self.face_detector.detect(image_bgr)
        if faces is None or len(faces) == 0:
            return None, None
        # Choose largest/highest-confidence face
        best_face = max(faces, key=lambda f: float(f[2] * f[3]) * float(f[-1]))
        aligned = self.face_recognizer.alignCrop(image_bgr, best_face)
        feat = self.face_recognizer.feature(aligned).reshape(-1)
        x, y, fw, fh = [int(round(v)) for v in best_face[:4]]
        return _l2_normalize(feat), (x, y, x + fw, y + fh)

    def extract_reid_embedding(self, person_crop_bgr: np.ndarray) -> np.ndarray | None:
        """Extract 512-d L2-normalized OSNet x0.25 MSMT17 appearance embedding from a person crop."""
        if self.reid_session is None or self.reid_input_name is None:
            return None
        if person_crop_bgr is None or person_crop_bgr.size == 0:
            return None
        if person_crop_bgr.shape[0] < 16 or person_crop_bgr.shape[1] < 12:
            return None
        resized = cv2.resize(person_crop_bgr, (128, 256), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        norm = (rgb - self._IMAGENET_MEAN) / self._IMAGENET_STD
        blob = np.transpose(norm, (2, 0, 1))[None, ...].astype(np.float32)
        emb = self.reid_session.run(None, {self.reid_input_name: blob})[0]
        return _l2_normalize(emb.reshape(-1))

    def enroll_from_image(self, name: str, image_bgr: np.ndarray, note: str = "") -> dict:
        """Enroll a person from a face portrait or full-body photo."""
        face_emb, _ = self.extract_face_embedding(image_bgr)
        reid_emb = self.extract_reid_embedding(image_bgr)
        return self.gallery.enroll(name=name, face_embedding=face_emb, reid_embedding=reid_emb, note=note)

    def identify_crop(
        self,
        frame_bgr: np.ndarray,
        bbox: tuple[int, int, int, int],
        face_threshold: float = 0.363,
        reid_threshold: float = 0.68,
        use_reid_fallback: bool = True,
    ) -> tuple[IdentityMatch, np.ndarray | None]:
        """Identify a person crop using face first, then optional OSNet Re-ID fallback."""
        h, w = frame_bgr.shape[:2]
        x1, y1, x2, y2 = bbox
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        crop = frame_bgr[y1:y2, x1:x2]
        if crop.size == 0:
            return IdentityMatch("Unknown", 0.0, "unknown"), None

        reid_emb = self.extract_reid_embedding(crop)

        # 1. Primary identity match via Face Recognition (YuNet + SFace)
        face_emb, local_face_box = self.extract_face_embedding(crop)
        global_face_box = None
        if local_face_box is not None:
            global_face_box = (
                local_face_box[0] + x1,
                local_face_box[1] + y1,
                local_face_box[2] + x1,
                local_face_box[3] + y1,
            )
        if face_emb is not None and self.gallery.face_vectors:
            best_name, best_sim = "Unknown", -1.0
            for name, ref in self.gallery.face_vectors.items():
                sim = cosine_similarity(face_emb, ref)
                if sim > best_sim:
                    best_name, best_sim = name, sim
            if best_sim >= face_threshold:
                return IdentityMatch(best_name, best_sim, "face", global_face_box), reid_emb

        # 2. Secondary fallback via OSNet Body Re-ID (useful when face is hidden/turned)
        if use_reid_fallback and reid_emb is not None and self.gallery.reid_vectors:
            best_name, best_sim = "Unknown", -1.0
            for name, ref in self.gallery.reid_vectors.items():
                sim = cosine_similarity(reid_emb, ref)
                if sim > best_sim:
                    best_name, best_sim = name, sim
            if best_sim >= reid_threshold:
                return IdentityMatch(best_name, best_sim, "reid", global_face_box), reid_emb

        return IdentityMatch("Unknown", 0.0, "unknown", global_face_box), reid_emb
