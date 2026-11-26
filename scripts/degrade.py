import argparse
import random
from pathlib import Path

from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parents[1] / "datasets/processed"
EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SIZES = ((320, 240), (256, 144), (640, 360), (640, 480))


def main() -> None:
    parser = argparse.ArgumentParser(description="Add low-resolution JPEG variants to train only")
    parser.add_argument("--copies", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.copies < 1:
        parser.error("--copies must be positive")
    rng = random.Random(args.seed)
    source = ROOT / "images/train"
    made = skipped = 0
    for image in sorted(p for p in source.rglob("*") if p.suffix.lower() in EXT):
        rel = image.relative_to(source)
        label = ROOT / "labels/train" / rel.with_suffix(".txt")
        if not label.is_file():
            skipped += 1
            continue
        for index in range(args.copies):
            out = image.with_name(f"{image.stem}_lowres{index}.jpg")
            if out.exists():
                continue
            target_w, target_h = rng.choice(SIZES)
            with Image.open(image) as im:
                im = im.convert("RGB")
                width, height = im.size
                scale = min(target_w / width, target_h / height, 1.0)
                small = (max(1, int(width * scale)), max(1, int(height * scale)))
                im = im.resize(small, Image.Resampling.BILINEAR).resize((width, height), Image.Resampling.BILINEAR)
                if rng.random() < 0.4:
                    im = im.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.2, 1.0)))
                im.save(out, "JPEG", quality=rng.randint(35, 70), optimize=True)
            out_label = ROOT / "labels/train" / out.relative_to(source).with_suffix(".txt")
            out_label.parent.mkdir(parents=True, exist_ok=True)
            out_label.write_text(label.read_text(encoding="utf-8"), encoding="utf-8")
            made += 1
    print(f"Created {made} training variants; skipped {skipped} images without labels.")


if __name__ == "__main__":
    main()
