"""ROI Watch-Zone intrusion and crowd density monitoring."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .tracker import TrackedPerson


@dataclass
class ZoneDefinition:
    """Polygon watch zone defined in normalized (0..1) or absolute pixel coordinates."""

    name: str
    points: list[tuple[float, float]]
    normalized: bool = True
    max_occupancy: int = 0  # 0 = intrusion alert on any entry; >0 = crowd alert when exceeded

    def to_pixel_polygon(self, width: int, height: int) -> np.ndarray:
        if self.normalized:
            pts = [(int(round(x * width)), int(round(y * height))) for x, y in self.points]
        else:
            pts = [(int(round(x)), int(round(y))) for x, y in self.points]
        return np.array(pts, dtype=np.int32)


@dataclass
class ZoneAlert:
    """Alert generated when a person enters a restricted zone or exceeds occupancy."""

    zone_name: str
    alert_type: str  # "intrusion" | "crowd_exceeded"
    timestamp: float
    track_ids: list[int]
    identities: list[str]
    occupancy: int


class ZoneMonitor:
    """Evaluates tracked persons against configured watch zones."""

    def __init__(self, zones: list[ZoneDefinition] | None = None) -> None:
        self.zones = zones or []

    def evaluate(
        self,
        tracked: list[TrackedPerson],
        width: int,
        height: int,
        timestamp: float = 0.0,
    ) -> list[ZoneAlert]:
        """Check footpoints (cx, y2) of tracked persons against each configured zone."""
        alerts: list[ZoneAlert] = []
        for zone in self.zones:
            if len(zone.points) < 3:
                continue
            poly = zone.to_pixel_polygon(width, height)
            inside_ids: list[int] = []
            inside_names: list[str] = []
            for person in tracked:
                foot_x = float((person.x1 + person.x2) / 2.0)
                foot_y = float(person.y2)
                if cv2.pointPolygonTest(poly, (foot_x, foot_y), False) >= 0:
                    inside_ids.append(person.track_id)
                    inside_names.append(person.identity)

            count = len(inside_ids)
            if zone.max_occupancy == 0 and count > 0:
                alerts.append(ZoneAlert(zone.name, "intrusion", round(timestamp, 2), inside_ids, inside_names, count))
            elif zone.max_occupancy > 0 and count > zone.max_occupancy:
                alerts.append(
                    ZoneAlert(zone.name, "crowd_exceeded", round(timestamp, 2), inside_ids, inside_names, count)
                )
        return alerts
