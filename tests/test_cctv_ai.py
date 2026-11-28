import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from cctv_ai import CCTVAnalyzer, Detection, IdentityEngine, PersonTracker, ZoneDefinition, ZoneMonitor
from cctv_ai.server import app


def _dummy_person_image(width: int = 320, height: int = 320, color: tuple[int, int, int] = (40, 140, 220)) -> np.ndarray:
    img = np.full((height, width, 3), 25, dtype=np.uint8)
    cv2.rectangle(img, (110, 60), (210, 290), color, -1)
    cv2.circle(img, (160, 45), 22, (200, 180, 160), -1)
    return img


class TestCCTVAI(unittest.TestCase):
    def test_detector_loads_and_runs_with_clahe_and_sahi(self):
        az = CCTVAnalyzer()
        img = _dummy_person_image(640, 640)
        res = az.analyze_image(img, conf=0.25, identify=False, enhance_low_light=True, sahi=True)
        self.assertIn("detections", res)
        self.assertIn("inference_ms", res)
        self.assertIsInstance(res["detections"], list)

    def test_identity_gallery_enroll_identify_and_delete(self):
        with tempfile.TemporaryDirectory() as tmp:
            engine = IdentityEngine(gallery_dir=tmp)
            person_a = _dummy_person_image(200, 320, color=(20, 40, 220))
            person_b = _dummy_person_image(200, 320, color=(220, 200, 20))

            profile = engine.enroll_from_image("Ahmed", person_a, note="Security")
            self.assertEqual(profile["name"], "Ahmed")
            self.assertTrue(profile["has_reid"])
            self.assertEqual(len(engine.gallery.list_identities()), 1)

            match_same, _ = engine.identify_crop(person_a, (0, 0, 200, 320), reid_threshold=0.75)
            self.assertEqual(match_same.name, "Ahmed")
            self.assertEqual(match_same.source, "reid")
            self.assertGreater(match_same.similarity, 0.95)

            match_diff, _ = engine.identify_crop(person_b, (0, 0, 200, 320), reid_threshold=0.98)
            self.assertEqual(match_diff.name, "Unknown")

            self.assertTrue(engine.gallery.remove("Ahmed"))
            self.assertEqual(len(engine.gallery.list_identities()), 0)

    def test_tracker_preserves_id_and_locks_identity(self):
        tracker = PersonTracker(max_missed=5)
        emb = np.ones(512, dtype=np.float32) / np.sqrt(512.0)

        from cctv_ai.identity import IdentityMatch

        det1 = [Detection(50, 50, 150, 250, 0.92)]
        res1 = tracker.update(det1, [emb], [IdentityMatch("Sara", 0.72, "face")])
        self.assertEqual(len(res1), 1)
        self.assertEqual(res1[0].track_id, 1)
        self.assertEqual(res1[0].identity, "Sara")

        # Next frame: shifted box, face no longer visible -> track_id & locked identity preserved
        det2 = [Detection(58, 52, 158, 252, 0.89)]
        res2 = tracker.update(det2, [emb], [IdentityMatch("Unknown", 0.0, "unknown")])
        self.assertEqual(res2[0].track_id, 1)
        self.assertEqual(res2[0].identity, "Sara")

    def test_zone_monitor_intrusion_and_crowd(self):
        zones = [
            ZoneDefinition(name="Gate", points=[(0.0, 0.0), (0.5, 0.0), (0.5, 1.0), (0.0, 1.0)], max_occupancy=0),
            ZoneDefinition(name="Lobby", points=[(0.5, 0.0), (1.0, 0.0), (1.0, 1.0), (0.5, 1.0)], max_occupancy=1),
        ]
        monitor = ZoneMonitor(zones)
        from cctv_ai.tracker import TrackedPerson

        persons = [
            TrackedPerson(1, 50, 100, 150, 400, 0.9, identity="Ali"),
            TrackedPerson(2, 600, 100, 700, 400, 0.9, identity="Unknown"),
            TrackedPerson(3, 750, 100, 850, 400, 0.9, identity="Omar"),
        ]
        alerts = monitor.evaluate(persons, width=1000, height=500, timestamp=2.5)
        self.assertEqual(len(alerts), 2)
        self.assertEqual(alerts[0].zone_name, "Gate")
        self.assertEqual(alerts[0].alert_type, "intrusion")
        self.assertEqual(alerts[0].identities, ["Ali"])
        self.assertEqual(alerts[1].zone_name, "Lobby")
        self.assertEqual(alerts[1].alert_type, "crowd_exceeded")
        self.assertEqual(alerts[1].occupancy, 2)

    def test_fastapi_endpoints(self):
        client = TestClient(app)
        health = client.get("/health")
        self.assertEqual(health.status_code, 200)
        payload = health.json()
        self.assertEqual(payload["status"], "ok")
        self.assertTrue(payload["models"]["yolo_onnx"])
        self.assertTrue(payload["models"]["yunet_face_detector"])
        self.assertTrue(payload["models"]["sface_face_recognizer"])
        self.assertTrue(payload["models"]["osnet_reid"])

        img = _dummy_person_image(320, 320)
        ok, buf = cv2.imencode(".jpg", img)
        self.assertTrue(ok)
        pred = client.post(
            "/predict",
            files={"image": ("test.jpg", buf.tobytes(), "image/jpeg")},
            data={"conf": "0.25", "iou": "0.45", "identify": "true"},
        )
        self.assertEqual(pred.status_code, 200)
        self.assertIn("detections", pred.json())

        w_ok = client.get("/weights/EXP001_best_final.onnx")
        self.assertEqual(w_ok.status_code, 200)
        self.assertEqual(client.get("/weights/EXP001_best_final.pt").status_code, 404)
        self.assertEqual(client.get("/weights/..%2FREADME.md").status_code, 404)

        with tempfile.TemporaryDirectory() as tmp:
            vid_path = Path(tmp) / "sample.mp4"
            writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 5.0, (320, 320))
            for _ in range(4):
                writer.write(_dummy_person_image(320, 320))
            writer.release()

            av = client.post(
                "/analyze-video",
                files={"video": ("sample.mp4", vid_path.read_bytes(), "video/mp4")},
                data={"conf": "0.25", "fps": "2.0", "identify": "false", "sahi": "true"},
            )
            self.assertEqual(av.status_code, 200)
            av_json = av.json()
            self.assertIn("unique_tracks", av_json)
            self.assertIn("tracks", av_json)
            self.assertIn("timeline", av_json)


if __name__ == "__main__":
    unittest.main()
