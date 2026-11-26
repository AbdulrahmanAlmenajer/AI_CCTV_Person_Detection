"""Unified CLI for serving FastAPI, enrolling person identities, and running video/RTSP/image analysis."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# Prevent scripts/inspect.py from shadowing standard library 'inspect'
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if sys.path and os.path.abspath(sys.path[0]) == _SCRIPT_DIR:
    sys.path.pop(0)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2

from cctv_ai import CCTVAnalyzer, ZoneDefinition
from cctv_ai.pipeline import annotate_frame
from cctv_ai.tracker import TrackedPerson


def _load_zones(path: str | None) -> list[ZoneDefinition]:
    if not path:
        return []
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return [
        ZoneDefinition(
            name=str(z["name"]),
            points=[(float(pt[0]), float(pt[1])) for pt in z["points"]],
            normalized=bool(z.get("normalized", True)),
            max_occupancy=int(z.get("max_occupancy", 0)),
        )
        for z in raw
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="AI CCTV Person Detection & Identity CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_serve = sub.add_parser("serve", help="Run the FastAPI server and Web UI")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)

    p_enroll = sub.add_parser("enroll", help="Enroll a person identity from an image")
    p_enroll.add_argument("--name", required=True)
    p_enroll.add_argument("--image", required=True)
    p_enroll.add_argument("--note", default="")

    sub.add_parser("list-identities", help="List enrolled identities")

    p_remove = sub.add_parser("remove-identity", help="Delete an enrolled identity")
    p_remove.add_argument("--name", required=True)

    p_img = sub.add_parser("predict-image", help="Detect and identify people in an image")
    p_img.add_argument("--image", required=True)
    p_img.add_argument("--conf", type=float, default=0.25)
    p_img.add_argument("--low-light", action="store_true")
    p_img.add_argument("--sahi", action="store_true")
    p_img.add_argument("--out", default=None, help="Optional annotated output image path")

    p_vid = sub.add_parser("analyze-stream", help="Track, identify, and monitor zones in a video or RTSP URL")
    p_vid.add_argument("--source", required=True, help="Video file path, camera index (0), or rtsp:// URL")
    p_vid.add_argument("--conf", type=float, default=0.25)
    p_vid.add_argument("--fps", type=float, default=3.0)
    p_vid.add_argument("--max-frames", type=int, default=None)
    p_vid.add_argument("--low-light", action="store_true")
    p_vid.add_argument("--zones", default=None, help="Optional JSON file with watch zones")
    p_vid.add_argument("--save-video", default=None)
    p_vid.add_argument("--save-json", default=None)

    p_search = sub.add_parser("search-video", help="Search for a target person image inside a video")
    p_search.add_argument("--target", required=True)
    p_search.add_argument("--video", required=True)
    p_search.add_argument("--conf", type=float, default=0.25)
    p_search.add_argument("--sim", type=float, default=0.68)
    p_search.add_argument("--fps", type=float, default=1.0)
    p_search.add_argument("--save-json", default=None)

    args = parser.parse_args()

    if args.cmd == "serve":
        import uvicorn

        uvicorn.run("cctv_ai.server:app", host=args.host, port=args.port, reload=False)
        return

    az = CCTVAnalyzer()

    if args.cmd == "enroll":
        img = cv2.imread(args.image)
        if img is None:
            raise SystemExit(f"Cannot read image: {args.image}")
        res = az.identity.enroll_from_image(args.name, img, note=args.note)
        print(json.dumps(res, ensure_ascii=False, indent=2))
    elif args.cmd == "list-identities":
        print(json.dumps(az.identity.gallery.list_identities(), ensure_ascii=False, indent=2))
    elif args.cmd == "remove-identity":
        ok = az.identity.gallery.remove(args.name)
        print(json.dumps({"removed": ok, "name": args.name}, ensure_ascii=False))
    elif args.cmd == "predict-image":
        img = cv2.imread(args.image)
        if img is None:
            raise SystemExit(f"Cannot read image: {args.image}")
        res = az.analyze_image(img, conf=args.conf, enhance_low_light=args.low_light, sahi=args.sahi)
        if args.out:
            persons = [
                TrackedPerson(
                    track_id=i + 1,
                    x1=d["x1"],
                    y1=d["y1"],
                    x2=d["x2"],
                    y2=d["y2"],
                    confidence=d["confidence"],
                    identity=d.get("identity", "Unknown"),
                    identity_score=d.get("identity_score", 0.0),
                    identity_source=d.get("identity_source", "unknown"),
                )
                for i, d in enumerate(res["detections"])
            ]
            cv2.imwrite(args.out, annotate_frame(img, persons))
        print(json.dumps(res, ensure_ascii=False, indent=2))
    elif args.cmd == "analyze-stream":
        source = int(args.source) if args.source.isdigit() else args.source
        zones = _load_zones(args.zones)
        res = az.analyze_video_stream(
            source=source,
            conf=args.conf,
            sample_fps=args.fps,
            max_frames=args.max_frames,
            enhance_low_light=args.low_light,
            zones=zones,
            save_video_path=args.save_video,
        )
        if args.save_json:
            Path(args.save_json).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({k: v for k, v in res.items() if k != "timeline"}, ensure_ascii=False, indent=2))
    elif args.cmd == "search-video":
        target = cv2.imread(args.target)
        if target is None:
            raise SystemExit(f"Cannot read target image: {args.target}")
        res = az.search_target_in_video(target, args.video, conf=args.conf, sim_threshold=args.sim, sample_fps=args.fps)
        if args.save_json:
            Path(args.save_json).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        summary = {"scanned_frames": res["scanned_frames"], "elapsed_ms": res["elapsed_ms"], "matches": len(res["matches"])}
        print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
