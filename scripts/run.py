from __future__ import annotations

import argparse
import platform
import shutil
from pathlib import Path

import yaml
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def settings(path: str) -> dict:
    return yaml.safe_load((ROOT / path).read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train, evaluate, or run person detection")
    parser.add_argument("action", choices=("train", "eval", "predict", "info"))
    parser.add_argument("--model", default=None, help="Weights path; defaults to training config")
    parser.add_argument("--source", help="Image, video, or folder for prediction")
    parser.add_argument("--conf", type=float, default=0.25)
    args = parser.parse_args()
    data = str(ROOT / "configs/data.yaml")
    train = settings("configs/training.yaml")

    if args.action == "info":
        import torch

        print(f"Python: {platform.python_version()} | OS: {platform.platform()}")
        print(f"PyTorch: {torch.__version__} | CUDA: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"GPU: {torch.cuda.get_device_name(0)} | VRAM: {torch.cuda.get_device_properties(0).total_memory // 2**30} GB")
        print(f"Free disk: {shutil.disk_usage(ROOT).free // 2**30} GB")
        return

    model = YOLO(args.model or train["model"])
    if args.action == "train":
        train.pop("model")
        model.train(data=data, **train)
    elif args.action == "eval":
        model.val(data=data, split="test", imgsz=train["imgsz"], device=train["device"])
    else:
        if not args.source:
            parser.error("predict requires --source")
        model.predict(source=args.source, classes=[0], conf=args.conf, imgsz=train["imgsz"], save=True)


if __name__ == "__main__":
    main()
