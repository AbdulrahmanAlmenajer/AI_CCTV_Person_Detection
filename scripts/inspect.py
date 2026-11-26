from collections import Counter
import math
from pathlib import Path

from PIL import Image, UnidentifiedImageError

ROOT = Path(__file__).resolve().parents[1] / "datasets/processed"
EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def valid_box(box: list[float]) -> bool:
    if len(box) != 4 or not all(map(math.isfinite, box)):
        return False
    x, y, w, h = box
    return w > 0 and h > 0 and w <= 1 and h <= 1 and w / 2 <= x <= 1 - w / 2 and h / 2 <= y <= 1 - h / 2


def main() -> None:
    sizes, errors, boxes = Counter(), [], 0
    for split in ("train", "val", "test"):
        images = sorted(p for p in (ROOT / "images" / split).rglob("*") if p.suffix.lower() in EXT)
        missing, count = 0, 0
        for image in images:
            label = ROOT / "labels" / split / image.relative_to(ROOT / "images" / split).with_suffix(".txt")
            try:
                with Image.open(image) as im:
                    sizes[f"{im.width}x{im.height}"] += 1
                if not label.is_file():
                    missing += 1
                    continue
                for line_no, line in enumerate(label.read_text(encoding="utf-8").splitlines(), 1):
                    values = line.split()
                    if len(values) != 5 or values[0] != "0":
                        errors.append(f"{label}:{line_no}: expected class 0 and four coordinates")
                        continue
                    try:
                        coords = list(map(float, values[1:]))
                    except ValueError:
                        errors.append(f"{label}:{line_no}: non-numeric coordinate")
                        continue
                    if not valid_box(coords):
                        errors.append(f"{label}:{line_no}: invalid normalized box")
                        continue
                    count += 1
            except (OSError, UnidentifiedImageError) as exc:
                errors.append(f"{image}: unreadable image ({exc})")
        boxes += count
        print(f"{split}: images={len(images)}, boxes={count}, missing_labels={missing}")
    print(f"resolutions={dict(sizes)} | valid_boxes={boxes} | errors={len(errors)}")
    for error in errors[:30]:
        print(error)
    if not sizes:
        print(f"No images found under {ROOT}; add a YOLO dataset first.")


if __name__ == "__main__":
    main()
