"""Safely import limited samples from manually acquired official COCO 2017 ZIPs."""
import argparse
import hashlib
import json
import random
import shutil
import stat
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "datasets/raw/coco2017"
MAX_FILES = 150_000
MAX_MEMBER_SIZE = 2 * 1024**3
MAX_TOTAL_SIZE = 25 * 1024**3
MAX_RATIO = 10_000
MAX_DATASET_BUDGET = 2 * 1024**3


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe_name(info):
    name = info.filename
    rel = PurePosixPath(name)
    mode = info.external_attr >> 16
    if (not name or rel.is_absolute() or ".." in rel.parts or
            any(":" in part or "\\" in part for part in rel.parts) or
            name.startswith(("/", "\\")) or stat.S_ISLNK(mode)):
        raise ValueError(f"Unsafe ZIP member: {name!r}")
    return name


def validate_zip(path: Path, required: str, expected_sha: str | None = None):
    actual = digest(path)
    if expected_sha and actual.lower() != expected_sha.lower():
        raise ValueError(f"SHA-256 mismatch for {path.name}: got {actual}")
    with zipfile.ZipFile(path) as zf:
        infos = zf.infolist()
        if len(infos) > MAX_FILES:
            raise ValueError(f"Too many ZIP members: {len(infos)} > {MAX_FILES}")
        total = 0
        for info in infos:
            _safe_name(info)
            total += info.file_size
            if info.file_size > MAX_MEMBER_SIZE:
                raise ValueError(f"Oversized ZIP member: {info.filename}")
            if info.file_size and info.compress_size == 0:
                raise ValueError(f"Invalid compression size: {info.filename}")
            if info.compress_size and info.file_size / info.compress_size > MAX_RATIO:
                raise ValueError(f"Suspicious compression ratio: {info.filename}")
        if total > MAX_TOTAL_SIZE:
            raise ValueError(f"ZIP expands to {total:,} bytes; limit is {MAX_TOTAL_SIZE:,}")
        bad = zf.testzip()
        if bad:
            raise ValueError(f"CRC failure in {path.name}: {bad}")
        if not any(n.rstrip("/") == required or n.startswith(required + "/") or n.endswith("/" + required) for n in (i.filename for i in infos)):
            raise ValueError(f"Required member {required!r} missing from {path.name}")
        return actual, total


def safe_extract(path: Path, target: Path):
    """Extract all members with traversal and overwrite protection (utility/test API)."""
    with zipfile.ZipFile(path) as zf:
        _extract_selected(path, target, zf.infolist())


def sample_plan(image_zip: Path, annotation_zip: Path, split: str, limit: int, seed: int):
    """Return annotation JSON and a deterministic list of matching ZIP image members."""
    annotation_name = f"instances_{split}.json"
    with zipfile.ZipFile(annotation_zip) as az:
        matches = [i for i in az.infolist() if PurePosixPath(i.filename).name == annotation_name]
        if len(matches) != 1:
            raise ValueError(f"Expected exactly one {annotation_name} in annotation ZIP")
        coco = json.loads(az.read(matches[0]))
    records = coco.get("images")
    if not isinstance(records, list):
        raise ValueError(f"Invalid COCO images list in {annotation_name}")
    by_name = {row["file_name"]: row for row in records}
    if len(by_name) != len(records):
        raise ValueError(f"Duplicate file_name records in {annotation_name}")
    names = sorted(by_name)
    random.Random(seed).shuffle(names)
    selected = set(names[:limit])
    with zipfile.ZipFile(image_zip) as iz:
        members = [i for i in iz.infolist() if not i.is_dir() and i.filename.lower().endswith((".jpg", ".jpeg"))]
        normalized = {}
        for info in members:
            member_name = info.filename.replace("\\", "/")
            if not member_name.startswith(split + "/"):
                raise ValueError(f"Expected only {split}/ JPEG members, found {info.filename}")
            basename = PurePosixPath(member_name).name
            if basename in normalized:
                raise ValueError(f"Duplicate image basename in {split} archive: {basename}")
            normalized[basename] = info
        missing = selected - normalized.keys()
        if missing:
            raise ValueError(f"Selected annotation images missing from {split} ZIP: {sorted(missing)[:5]}")
        chosen = [normalized[name] for name in sorted(selected)]
        return coco, matches[0].filename, chosen


def _extract_selected(archive: Path, target: Path, members):
    target.mkdir(parents=True, exist_ok=True)
    base = target.resolve()
    with zipfile.ZipFile(archive) as zf:
        for info in members:
            name = _safe_name(info)
            dest = (base / Path(*PurePosixPath(name).parts)).resolve()
            if dest != base and base not in dest.parents:
                raise ValueError(f"Archive path escaped extraction root: {name}")
            if dest.exists():
                raise FileExistsError(f"Refusing to overwrite: {dest}")
        for info in members:
            dest = base / Path(*PurePosixPath(info.filename).parts)
            dest.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, dest.open("xb") as dst:
                shutil.copyfileobj(src, dst, 1024 * 1024)


def main():
    ap = argparse.ArgumentParser(description="Import limited COCO train2017/val2017 samples; never downloads")
    ap.add_argument("--train-images", type=Path, required=True)
    ap.add_argument("--val-images", type=Path, required=True)
    ap.add_argument("--annotations", type=Path, required=True, help="Official annotations_trainval2017.zip")
    ap.add_argument("--train-limit", type=int, default=1000)
    ap.add_argument("--val-limit", type=int, default=300)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--budget-bytes", type=int, default=MAX_DATASET_BUDGET,
                    help="hard total dataset budget including supplied ZIPs and extracted sample (max 2 GiB)")
    ap.add_argument("--sha256-train-images")
    ap.add_argument("--sha256-val-images")
    ap.add_argument("--sha256-annotations")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if args.train_limit < 1 or args.val_limit < 1:
        ap.error("--train-limit and --val-limit must be positive")
    if not 1 <= args.budget_bytes <= MAX_DATASET_BUDGET:
        ap.error(f"--budget-bytes must be between 1 and {MAX_DATASET_BUDGET}")
    for path in (args.train_images, args.val_images, args.annotations):
        if not path.is_file():
            raise SystemExit(f"Missing ZIP: {path}")

    validation = (
        (args.train_images, "train2017", args.sha256_train_images),
        (args.val_images, "val2017", args.sha256_val_images),
        (args.annotations, "annotations", args.sha256_annotations),
    )
    hashes = {}
    for path, required, sha in validation:
        hashes[path] = validate_zip(path, required, sha)
    plans = {}
    for split, archive, limit in (("train2017", args.train_images, args.train_limit), ("val2017", args.val_images, args.val_limit)):
        plans[split] = sample_plan(archive, args.annotations, split, limit, args.seed)

    selected_names = {s: {i.filename for i in plan[2]} for s, plan in plans.items()}
    if selected_names["train2017"] & selected_names["val2017"]:
        raise SystemExit("Train/validation member collision detected")
    annotation_members = {}
    with zipfile.ZipFile(args.annotations) as zf:
        for split in plans:
            expected = f"instances_{split}.json"
            match = [i for i in zf.infolist() if PurePosixPath(i.filename).name == expected]
            if len(match) != 1:
                raise SystemExit(f"Expected exactly one {expected} in annotation ZIP")
            annotation_members[split] = match[0]

    compressed_bytes = sum(path.stat().st_size for path in (args.train_images, args.val_images, args.annotations))
    raw_image_bytes = sum(i.file_size for _, _, members in plans.values() for i in members)
    annotation_bytes = sum(i.file_size for i in annotation_members.values())
    extracted_bytes = raw_image_bytes + annotation_bytes
    box_count = 0
    for coco, _, members in plans.values():
        person_categories = {c["id"] for c in coco.get("categories", []) if c.get("name") == "person"}
        selected_files = {PurePosixPath(i.filename).name for i in members}
        selected_ids = {i["id"] for i in coco.get("images", []) if i.get("file_name") in selected_files}
        box_count += sum(1 for a in coco.get("annotations", [])
                         if a.get("image_id") in selected_ids and a.get("category_id") in person_categories
                         and not a.get("iscrowd", 0))
    # Reserve for processed image copies, YOLO label text and at most 24 previews.
    processed_reserve = raw_image_bytes + box_count * 80
    preview_reserve = int(sum(i.file_size for _, _, members in plans.values() for i in members[:24]) * 1.1)
    required = compressed_bytes + extracted_bytes + processed_reserve + preview_reserve
    free = shutil.disk_usage(RAW.parent).free
    print(f"Limited sample: train2017={len(plans['train2017'][2]):,}, val2017={len(plans['val2017'][2]):,}")
    print(f"Compressed input ZIPs: {compressed_bytes:,}; extracted raw files: {extracted_bytes:,}; processed + preview reserve: {processed_reserve + preview_reserve:,}")
    print(f"Total dataset budget use: {required:,}/{args.budget_bytes:,} bytes; free disk: {free:,} bytes")
    print("Archives SHA-256: " + "; ".join(f"{p.name}={hashes[p][0]}" for p, _, _ in validation))
    for split, (_, annotation_member, image_members) in plans.items():
        print(f"{split}: extract {annotation_members[split].filename} ({annotation_members[split].file_size:,} bytes)")
        for member in image_members:
            print(f"EXTRACT {split}: {member.filename} ({member.file_size:,} bytes)")
    if required > args.budget_bytes:
        raise SystemExit(f"Dataset budget exceeded: need {required:,}, limit is {args.budget_bytes:,} bytes")
    peak_output = extracted_bytes + processed_reserve + preview_reserve
    if peak_output > free:
        raise SystemExit(f"Not enough free disk for extracted and processed data: need {peak_output:,}, have {free:,} bytes")
    if any((RAW / "images" / s).exists() for s in plans) or (RAW / "annotations" / "annotations").exists() or (RAW / "acquisition_metadata.json").exists():
        raise SystemExit(f"Refusing to overwrite existing COCO data under {RAW}")
    if args.dry_run:
        print("Dry run complete; no files were written.")
        return

    stage = RAW / "limited_import_staging"
    if stage.exists():
        raise SystemExit(f"Refusing to overwrite staging folder: {stage}")
    RAW.mkdir(parents=True, exist_ok=True)
    stage.mkdir(parents=True)
    try:
        for split, archive in (("train2017", args.train_images), ("val2017", args.val_images)):
            _extract_selected(archive, stage / "images", plans[split][2])
        for split, plan in plans.items():
            ann_target = stage / "annotations" / "annotations" / f"instances_{split}.json"
            ann_target.parent.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(args.annotations) as zf, ann_target.open("xb") as out:
                shutil.copyfileobj(zf.open(annotation_members[split]), out)
        for split in plans:
            expected = {PurePosixPath(i.filename).name for i in plans[split][2]}
            extracted = {p.name for p in (stage / "images" / split).glob("*.jpg")}
            if extracted != expected:
                raise ValueError(f"Extracted {split} file list differs from validated sample")
        (stage / "images").replace(RAW / "images")
        (stage / "annotations").replace(RAW / "annotations")
    except Exception:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    stage.rmdir()
    (RAW / "acquisition_metadata.json").write_text(json.dumps({
        "source": "COCO 2017 official archives", "archive_bytes": compressed_bytes,
        "raw_extracted_bytes": extracted_bytes, "budget_bytes": args.budget_bytes,
        "train_images": len(plans["train2017"][2]), "val_images": len(plans["val2017"][2]),
        "seed": args.seed, "sha256": {p.name: hashes[p][0] for p, _, _ in validation},
    }, indent=2), encoding="utf-8")
    print(f"Limited import complete: {RAW / 'images'} and {RAW / 'annotations'}")


if __name__ == "__main__":
    main()
