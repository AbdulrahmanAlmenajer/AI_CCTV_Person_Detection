"""Lightweight ONNX-based CCTV person detection, identity recognition, tracking, and zone monitoring."""

from .detector import Detection, PersonDetectorONNX
from .identity import IdentityEngine, IdentityGallery, IdentityMatch
from .pipeline import CCTVAnalyzer
from .tracker import PersonTracker, TrackedPerson
from .zones import ZoneAlert, ZoneDefinition, ZoneMonitor

__all__ = [
    "CCTVAnalyzer",
    "Detection",
    "IdentityEngine",
    "IdentityGallery",
    "IdentityMatch",
    "PersonDetectorONNX",
    "PersonTracker",
    "TrackedPerson",
    "ZoneAlert",
    "ZoneDefinition",
    "ZoneMonitor",
]
