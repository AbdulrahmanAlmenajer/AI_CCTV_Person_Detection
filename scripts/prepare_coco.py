"""Convert separate COCO train2017/val2017 samples into aligned person-only YOLO splits."""
import argparse
import hashlib
import json
import random
import shutil
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "datasets/raw/coco2017"
OUT = ROOT / "datasets/processed"


def yolo_box(bbox, width, height):
    """Clip COCO xywh to image bounds; return normalized YOLO xywh or None."""
    try:
        x, y, bw, bh = map(float, bbox)
    except (TypeError, ValueError):
        return None
    if width <= 0 or height <= 0 or not all(v == v and abs(v) != float("inf") for v in (x, y, bw, bh)) or bw <= 0 or bh <= 0:
        return None
    x1, y1 = max(0.0, x), max(0.0, y)
    x2, y2 = min(float(width), x + bw), min(float(height), y + bh)
    if x2 <= x1 or y2 <= y1:
        return None
    xc, yc = ((x1+x2)/2/width, (y1+y2)/2/height)
    nw, nh = ((x2-x1)/width, (y2-y1)/height)
    if not (0 <= xc <= 1 and 0 <= yc <= 1 and 0 < nw <= 1 and 0 < nh <= 1):
        return None
    return xc, yc, nw, nh


def _read_split(split, annotation_path, image_root, out, limit, seed):
    coco = json.loads(annotation_path.read_text(encoding="utf-8"))
    cats = {c["id"] for c in coco.get("categories", []) if c.get("name") == "person"}
    by_id = {i["id"]: i for i in coco.get("images", [])}
    grouped = {}
    for ann in coco.get("annotations", []):
        if ann.get("category_id") in cats and not ann.get("iscrowd", 0):
            grouped.setdefault(ann.get("image_id"), []).append(ann)
    # Process only images actually imported from this split.
    available = {p.name for p in image_root.iterdir() if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg")}
    candidates = [image_id for image_id, meta in by_id.items() if meta.get("file_name") in available]
    candidates.sort()
    random.Random(seed).shuffle(candidates)
    candidates = candidates[:limit]
    plan, rows, invalid, hashes = [], [], [], {}
    stats = Counter(); bins = Counter()
    for image_id in candidates:
        meta = by_id[image_id]
        src = image_root / meta["file_name"]
        try:
            with Image.open(src) as im:
                im.verify()
            with Image.open(src) as im:
                width, height = im.size
            sha = hashlib.sha256(src.read_bytes()).hexdigest()
            if sha in hashes:
                invalid.append({"split": split, "image": meta["file_name"], "issue": f"duplicate bytes of {hashes[sha]}"})
                continue
            hashes[sha] = meta["file_name"]
            lines = []
            for ann in grouped.get(image_id, []):
                box = yolo_box(ann.get("bbox"), width, height)
                if box is None:
                    invalid.append({"split": split, "image": meta["file_name"], "annotation_id": ann.get("id"), "issue": "invalid or zero-area person bbox"})
                    continue
                lines.append("0 " + " ".join(f"{v:.6f}" for v in box))
                area = box[2] * box[3]
                bins["tiny_<0.001" if area < .001 else "small_0.001-0.01" if area < .01 else "medium_0.01-0.1" if area < .1 else "large_>=0.1"] += 1
            dest_name = f"coco_{'train' if split == 'train2017' else 'val'}_{image_id:012d}.jpg"
            rel = Path(dest_name)
            plan.append((src, out / "images" / ("train" if split == "train2017" else "val") / rel,
                         out / "labels" / ("train" if split == "train2017" else "val") / rel.with_suffix(".txt"),
                         "\n".join(lines) + ("\n" if lines else "")))
            stats["images"] += 1; stats["person_images"] += bool(lines); stats["negative_images"] += not bool(lines); stats["boxes"] += len(lines)
            rows.append({"file": dest_name, "split": "train" if split == "train2017" else "val", "coco_split": split, "image_id": image_id, "width": width, "height": height, "persons": len(lines)})
        except Exception as exc:
            invalid.append({"split": split, "image": meta.get("file_name"), "issue": str(exc)})
    return {"plan": plan, "rows": rows, "invalid": invalid, "stats": stats, "area_bins": bins, "source": split}


def prepare(train_annotation, train_images, val_annotation, val_images, out=OUT, train_limit=1000, val_limit=300, seed=42, dry_run=False, report_dir=None, budget_bytes=2 * 1024**3):
    existing_data = [p for top in ("images", "labels") for split in ("train", "val")
                     for p in (out / top / split).rglob("*") if p.is_file() and p.name != ".gitkeep"]
    if not dry_run and existing_data:
        raise FileExistsError(f"Refusing to overwrite existing processed train/val data under {out}")
    results = [
        _read_split("train2017", train_annotation, train_images, out, train_limit, seed),
        _read_split("val2017", val_annotation, val_images, out, val_limit, seed),
    ]
    plan = [item for result in results for item in result["plan"]]
    needed = sum(src.stat().st_size for src, *_ in plan) + sum(len(text.encode("utf-8")) for *_, text in plan)
    raw_root = train_images.parent.parent if train_images.parent.name == "images" else train_images.parent
    metadata_path = raw_root / "acquisition_metadata.json"
    archived_bytes = json.loads(metadata_path.read_text(encoding="utf-8")).get("archive_bytes", 0) if metadata_path.is_file() else 0
    raw_bytes = sum(p.stat().st_size for p in raw_root.rglob("*") if p.is_file())
    preview_reserve = int(sum(item[0].stat().st_size for item in plan[:24]) * 1.1)
    total_projected = archived_bytes + raw_bytes + needed + preview_reserve
    free = shutil.disk_usage(out.parent).free
    print(f"Selected: train2017={len(results[0]['plan']):,}, val2017={len(results[1]['plan']):,}")
    print(f"Processed image + label bytes required: {needed:,}; preview reserve: {preview_reserve:,}")
    print(f"Total projected dataset bytes: {total_projected:,}/{budget_bytes:,}; free disk: {free:,}")
    for item in plan:
        print(f"PREPARE {item[1].relative_to(out)} + {item[2].relative_to(out)} ({item[0].stat().st_size:,} image bytes)")
    if total_projected > budget_bytes:
        raise SystemExit(f"Dataset budget exceeded: projected {total_projected:,}, limit is {budget_bytes:,} bytes")
    if needed + preview_reserve > free:
        raise SystemExit(f"Not enough free disk: need {needed + preview_reserve:,}, have {free:,} bytes")
    if dry_run:
        return {"plan": plan, "results": results, "required_bytes": needed, "free_bytes": free}
    for src, img_dst, label_dst, label_text in plan:
        img_dst.parent.mkdir(parents=True, exist_ok=True); label_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, img_dst); label_dst.write_text(label_text, encoding="utf-8")
    rows = [r for result in results for r in result["rows"]]
    invalid = [i for result in results for i in result["invalid"]]
    totals = Counter()
    bins = Counter()
    for result in results:
        totals.update(result["stats"]); bins.update(result["area_bins"])
    reports = Path(report_dir) if report_dir else ROOT / "reports/dataset_statistics"
    reports.mkdir(parents=True, exist_ok=True)
    summary = {**totals, "by_coco_split": {r["source"]: dict(r["stats"]) for r in results}, "images_without_person": [r["file"] for r in rows if r["persons"] == 0], "bbox_area_fraction_distribution": dict(bins), "invalid_images_and_annotations": invalid}
    (reports / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    lines = ["# COCO train2017 / val2017 preparation report", "", f"- Total images: {totals['images']}", f"- Images with persons: {totals['person_images']}", f"- Person boxes: {totals['boxes']}", f"- Images without persons: {totals['negative_images']}", f"- Per source split: {summary['by_coco_split']}", f"- Person box area distribution: {dict(bins)}", f"- Invalid images/annotations: {len(invalid)}", "", "## Images without persons", *[f"- {r['split']}: {r['file']}" for r in rows if r["persons"] == 0], "", "## Invalid images and annotations", *[f"- {row}" for row in invalid], "", "train2017 is written only to train; val2017 is written only to val. No validation image is copied into training.", ""]
    (reports / "dataset_report.md").write_text("\n".join(lines), encoding="utf-8")
    (reports / "summary.csv").write_text("file,split,coco_split,width,height,persons\n" + "\n".join(f"{r['file']},{r['split']},{r['coco_split']},{r['width']},{r['height']},{r['persons']}" for r in rows), encoding="utf-8")
    manifests = out / "manifests"
    manifests.mkdir(parents=True, exist_ok=True)
    manifest_rows = [
        f"images/{r['split']}/{r['file']},labels/{r['split']}/{Path(r['file']).with_suffix('.txt')},COCO 2017 {r['coco_split']},{r['image_id']},{r['split']},{r['width']},{r['height']},{r['persons']}"
        for r in rows
    ]
    (manifests / "dataset_manifest.csv").write_text(
        "image_path,label_path,dataset_source,original_image_id,split,original_width,original_height,person_count\n" + "\n".join(manifest_rows) + "\n",
        encoding="utf-8",
    )
    preview = reports / "preview"; preview.mkdir(exist_ok=True)
    for row in rows[:24]:
        image = out / "images" / row["split"] / row["file"]
        label = out / "labels" / row["split"] / Path(row["file"]).with_suffix(".txt")
        with Image.open(image) as im:
            draw = ImageDraw.Draw(im)
            for line in label.read_text(encoding="utf-8").splitlines():
                _, xc, yc, bw, bh = map(float, line.split())
                draw.rectangle(((xc-bw/2)*im.width, (yc-bh/2)*im.height, (xc+bw/2)*im.width, (yc+bh/2)*im.height), outline="lime", width=3)
            im.save(preview / f"{row['split']}_{row['file']}")
    print((reports / "dataset_report.md").read_text(encoding="utf-8"))
    return summary


def main():
    parser = argparse.ArgumentParser(description="Prepare separate COCO train2017/train and val2017/val samples")
    parser.add_argument("--train-limit", type=int, default=1000)
    parser.add_argument("--val-limit", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--budget-bytes", type=int, default=2 * 1024**3)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if min(args.train_limit, args.val_limit) < 1:
        parser.error("--train-limit and --val-limit must be positive")
    if not 1 <= args.budget_bytes <= 2 * 1024**3:
        parser.error("--budget-bytes must not exceed 2 GiB")
    train_ann = RAW / "annotations/annotations/instances_train2017.json"
    val_ann = RAW / "annotations/annotations/instances_val2017.json"
    train_images, val_images = RAW / "images/train2017", RAW / "images/val2017"
    if not all(p.exists() for p in (train_ann, val_ann, train_images, val_images)):
        raise SystemExit("Limited train2017/val2017 imports missing. Run scripts/import_coco_zip.py first; no downloads are performed.")
    prepare(train_ann, train_images, val_ann, val_images, train_limit=args.train_limit, val_limit=args.val_limit, seed=args.seed, dry_run=args.dry_run, budget_bytes=args.budget_bytes)


if __name__ == "__main__":
    main()
