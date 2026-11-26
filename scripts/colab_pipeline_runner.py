"""
Google Colab GPU Training and Evaluation Pipeline Runner
Project: AI_CCTV_Person_Detection
Experiment: EXP-001-Clean-Baseline-GPU

This script is designed to run inside Google Colab (or any Linux GPU environment).
It retrieves the dataset from Google Drive, unpacks to high-speed local NVMe SSD,
executes training with atomic Drive checkpoint backups, and supports auto-resume.
"""

import os
import sys

# Prevent scripts/inspect.py from shadowing standard library 'inspect'
current_script_dir = os.path.dirname(os.path.abspath(__file__))
if sys.path and os.path.abspath(sys.path[0]) == current_script_dir:
    sys.path.pop(0)

import shutil
import time
import json
import argparse
import zipfile
from pathlib import Path

def parse_args():
    parser = argparse.ArgumentParser(description="EXP-001 Google Colab GPU Pipeline Runner")
    parser.add_argument("--drive-dir", type=str, default="/content/drive/MyDrive/AI_CCTV_Person_Detection",
                        help="Root path to persistent project folder in Google Drive")
    parser.add_argument("--local-ssd-dir", type=str, default="/content/datasets",
                        help="Fast local SSD directory for staging dataset")
    parser.add_argument("--model", type=str, default="yolo11n.pt",
                        help="Model architecture or pretrained weights path")
    parser.add_argument("--epochs", type=int, default=50,
                        help="Number of training epochs")
    parser.add_argument("--batch", type=int, default=16,
                        help="Batch size for training")
    parser.add_argument("--imgsz", type=int, default=640,
                        help="Image resolution")
    parser.add_argument("--device", type=str, default="0",
                        help="CUDA device ID (e.g. 0)")
    parser.add_argument("--workers", type=int, default=4,
                        help="DataLoader worker count")
    parser.add_argument("--eval-test", action="store_true",
                        help="Run final independent test evaluation after training (ONLY when explicitly authorized)")
    parser.add_argument("--eval-only", action="store_true",
                        help="Skip training and run ONLY independent test evaluation using existing weights")
    parser.add_argument("--rebuild-train-val", action="store_true",
                        help="Rebuild clean Train and Val sets directly from Roboflow if archive missing in Drive")
    parser.add_argument("--roboflow-api-key", type=str, default=None,
                        help="Roboflow API Key (optional, can also be provided securely via prompt/env)")
    return parser.parse_args()

def verify_gpu():
    import torch
    print("=" * 70)
    print("1. HARDWARE GPU ACCELERATOR VERIFICATION")
    print("=" * 70)
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA Available: {torch.cuda.is_available()}")
    if not torch.cuda.is_available():
        raise SystemError("CUDA GPU not detected! Please ensure Google Colab runtime is set to GPU.")
    print(f"Device Name: {torch.cuda.get_device_name(0)}")
    print(f"Total VRAM: {torch.cuda.get_device_properties(0).total_memory / (1024**3):.2f} GB")

def verify_and_stage_dataset(args):
    print("\n" + "=" * 70)
    print("2. DATASET RETRIEVAL FROM GOOGLE DRIVE & LOCAL SSD STAGING")
    print("=" * 70)

    drive_tv_zip = os.path.join(args.drive_dir, "datasets", "EXP001_Clean_Train_Val.zip")
    drive_tv_folder = os.path.join(args.drive_dir, "datasets", "EXP001_Clean_Train_Val")
    local_tv_dir = os.path.join(args.local_ssd_dir, "EXP001_Clean_Train_Val")

    os.makedirs(args.local_ssd_dir, exist_ok=True)

    t0 = time.time()
    if os.path.exists(drive_tv_zip) and not args.rebuild_train_val:
        print(f"Discovered solid archive in Drive: {drive_tv_zip}")
        print("Copying archive to Colab high-speed local NVMe SSD...")
        local_zip = os.path.join(args.local_ssd_dir, "dataset_tv.zip")
        shutil.copy2(drive_tv_zip, local_zip)
        print(f"Archive copied in {time.time() - t0:.1f}s. Unpacking...")
        t_unzip = time.time()
        with zipfile.ZipFile(local_zip, 'r') as z:
            z.extractall(local_tv_dir)
        os.remove(local_zip)
        print(f"Unpacked in {time.time() - t_unzip:.1f}s.")
    elif os.path.exists(drive_tv_folder) and not args.rebuild_train_val:
        print(f"Discovered uncompressed dataset folder in Drive: {drive_tv_folder}")
        print("Copying folder to Colab local SSD...")
        shutil.copytree(drive_tv_folder, local_tv_dir, dirs_exist_ok=True)
    else:
        print("EXP001_Clean_Train_Val.zip not found in Drive (or rebuild requested).")
        print("Initiating automated Roboflow download and Phase 2 Clean Split reconstruction...")
        from scripts.rebuild_roboflow_dataset import (
            get_roboflow_api_key, download_roboflow_dataset, rebuild_clean_splits,
            verify_zero_leakage_and_quality, package_train_val
        )
        api_key = get_roboflow_api_key(args.roboflow_api_key)
        raw_scratch = "/content/raw_roboflow"
        download_roboflow_dataset(api_key, raw_scratch)

        manifests_p = "datasets/clean_splits/manifests"
        if not os.path.exists(manifests_p):
            manifests_p = "/content/datasets/clean_splits/manifests"

        rebuild_clean_splits(raw_scratch, local_tv_dir, manifests_p)

        drive_test_zip = os.path.join(args.drive_dir, "datasets", "EXP001_Clean_Test.zip")
        temp_test_dir = "/content/temp_test_verify"
        verify_zero_leakage_and_quality(local_tv_dir, drive_test_zip, manifests_p, temp_test_dir)

        package_train_val(local_tv_dir, args.drive_dir)

        shutil.rmtree(raw_scratch, ignore_errors=True)
        shutil.rmtree(temp_test_dir, ignore_errors=True)
        
    print(f"Local SSD staging completed in {time.time() - t0:.1f} seconds.")
    
    # Pre-flight integrity verification on local SSD
    print("\nVerifying local SSD dataset integrity...")
    train_imgs = len(os.listdir(os.path.join(local_tv_dir, "images", "train")))
    train_lbls = len(os.listdir(os.path.join(local_tv_dir, "labels", "train")))
    val_imgs = len(os.listdir(os.path.join(local_tv_dir, "images", "val")))
    val_lbls = len(os.listdir(os.path.join(local_tv_dir, "labels", "val")))
    
    print(f"  Train: {train_imgs} images, {train_lbls} labels (Expected: 18288)")
    print(f"  Val:   {val_imgs} images, {val_lbls} labels (Expected: 3841)")
    
    assert train_imgs == 18288 and train_lbls == 18288, f"Train count mismatch: {train_imgs}"
    assert val_imgs == 3841 and val_lbls == 3841, f"Val count mismatch: {val_imgs}"
    
    # Generate local data.yaml pointing to Colab SSD
    local_yaml = os.path.join(local_ssd_dir, "data_colab_local.yaml")
    with open(local_yaml, "w", encoding="utf-8") as f:
        f.write(f"""path: {local_tv_dir}
train: manifests/train.txt
val: manifests/val.txt

nc: 1
names:
  0: person
""")
    print(f"Configured local data configuration: {local_yaml}")
    return local_yaml

def run_training(args, local_yaml):
    from ultralytics import YOLO
    
    print("\n" + "=" * 70)
    print("3. EXECUTING EXP-001 TRAINING WITH GOOGLE DRIVE BACKUPS")
    print("=" * 70)
    
    drive_exp_dir = os.path.join(args.drive_dir, "experiments", "EXP-001-Clean-Baseline-GPU")
    os.makedirs(drive_exp_dir, exist_ok=True)
    drive_weights_dir = os.path.join(drive_exp_dir, "weights")
    os.makedirs(drive_weights_dir, exist_ok=True)
    
    # Check for resumable checkpoint in Google Drive
    drive_last = os.path.join(drive_weights_dir, "last.pt")
    resume = False
    if os.path.exists(drive_last):
        print(f"Found existing checkpoint in Google Drive: {drive_last}")
        print("Resuming training from checkpoint...")
        model = YOLO(drive_last)
        resume = True
    else:
        print(f"Loading pretrained weights: {args.model}")
        model = YOLO(args.model)
        
    # Atomic Drive backup callback
    def on_epoch_end_callback(trainer):
        try:
            local_w = os.path.join(trainer.save_dir, "weights")
            for w in ["last.pt", "best.pt"]:
                src = os.path.join(local_w, w)
                if os.path.exists(src):
                    tmp = os.path.join(drive_weights_dir, w + ".tmp")
                    final = os.path.join(drive_weights_dir, w)
                    shutil.copy2(src, tmp)
                    os.replace(tmp, final)
            for meta in ["results.csv", "args.yaml"]:
                src_m = os.path.join(trainer.save_dir, meta)
                if os.path.exists(src_m):
                    shutil.copy2(src_m, os.path.join(drive_exp_dir, meta))
        except Exception as e:
            print(f"Warning during Drive checkpoint sync: {e}")
            
    model.add_callback("on_train_epoch_end", on_epoch_end_callback)
    model.add_callback("on_fit_epoch_end", on_epoch_end_callback)
    
    # Execute training
    print(f"Launching training: epochs={args.epochs}, batch={args.batch}, imgsz={args.imgsz}, device={args.device}...")
    if resume:
        results = model.train(resume=True)
    else:
        results = model.train(
            data=local_yaml,
            epochs=args.epochs,
            batch=args.batch,
            imgsz=args.imgsz,
            device=args.device,
            workers=args.workers,
            optimizer="AdamW",
            lr0=0.001,
            lrf=0.01,
            seed=42,
            patience=10,
            project="/content/runs",
            name="EXP-001-Clean-Baseline-GPU",
            exist_ok=True
        )
    
    print("\nTraining completed successfully!")
    print("Performing final backup to Google Drive...")
    on_epoch_end_callback(model.trainer)
    
    # Backup all final plots and logs to Drive
    local_run_dir = "/content/runs/EXP-001-Clean-Baseline-GPU"
    if os.path.exists(local_run_dir):
        shutil.copytree(local_run_dir, drive_exp_dir, dirs_exist_ok=True)
    
    # Save best model to permanent weights directory
    drive_final_weights = os.path.join(args.drive_dir, "weights")
    os.makedirs(drive_final_weights, exist_ok=True)
    if os.path.exists(os.path.join(drive_weights_dir, "best.pt")):
        shutil.copy2(os.path.join(drive_weights_dir, "best.pt"), os.path.join(drive_final_weights, "EXP001_best.pt"))
        print(f"Permanent best weights saved to: {os.path.join(drive_final_weights, 'EXP001_best.pt')}")

def run_test_evaluation(args):
    from ultralytics import YOLO
    print("\n" + "=" * 70)
    print("4. EXECUTING INDEPENDENT TEST EVALUATION (EXPLICITLY AUTHORIZED)")
    print("=" * 70)

    drive_test_zip = os.path.join(args.drive_dir, "datasets", "EXP001_Clean_Test.zip")
    drive_test_folder = os.path.join(args.drive_dir, "datasets", "EXP001_Clean_Test")
    local_test_dir = os.path.join(args.local_ssd_dir, "EXP001_Clean_Test")
    os.makedirs(args.local_ssd_dir, exist_ok=True)

    if os.path.exists(drive_test_zip):
        print(f"Staging test archive from Drive: {drive_test_zip}")
        local_zip = os.path.join(args.local_ssd_dir, "dataset_test.zip")
        shutil.copy2(drive_test_zip, local_zip)
        with zipfile.ZipFile(local_zip, 'r') as z:
            z.extractall(local_test_dir)
        os.remove(local_zip)
    elif os.path.exists(drive_test_folder):
        print(f"Staging test folder from Drive: {drive_test_folder}")
        shutil.copytree(drive_test_folder, local_test_dir, dirs_exist_ok=True)
    else:
        raise FileNotFoundError(
            f"Test dataset not found in Google Drive! Looked for:\n"
            f"  1. {drive_test_zip}\n"
            f"  2. {drive_test_folder}\n"
        )

    test_yaml = os.path.join(args.local_ssd_dir, "clean_test_colab.yaml")
    with open(test_yaml, "w", encoding="utf-8") as f:
        f.write(f"""path: {local_test_dir}
test: manifests/test.txt
nc: 1
names:
  0: person
""")

    best_weights = os.path.join(args.drive_dir, "experiments", "EXP-001-Clean-Baseline-GPU", "weights", "best.pt")
    if not os.path.exists(best_weights):
        best_weights = os.path.join(args.drive_dir, "weights", "EXP001_best.pt")
    if not os.path.exists(best_weights):
        raise FileNotFoundError(f"Model weights not found for test evaluation: {best_weights}")

    print(f"Evaluating model weights: {best_weights}")
    eval_model = YOLO(best_weights)
    eval_results = eval_model.val(data=test_yaml, split='test', device=args.device)

    print("\nIndependent Test Evaluation Results:")
    print(f"  mAP50:    {float(eval_results.box.map50):.4f}")
    print(f"  mAP50-95: {float(eval_results.box.map):.4f}")

    drive_reports_dir = os.path.join(args.drive_dir, "reports")
    os.makedirs(drive_reports_dir, exist_ok=True)
    out_metric_path = os.path.join(drive_reports_dir, "EXP001_Independent_Test_Metrics.json")
    with open(out_metric_path, "w", encoding="utf-8") as f:
        json.dump({
            "mAP50": float(eval_results.box.map50),
            "mAP50_95": float(eval_results.box.map),
            "precision": float(eval_results.box.p[0]) if len(eval_results.box.p) else 0.0,
            "recall": float(eval_results.box.r[0]) if len(eval_results.box.r) else 0.0,
            "weights_evaluated": best_weights,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
        }, f, indent=2)
    print(f"Test evaluation metrics saved to: {out_metric_path}")

def main():
    args = parse_args()
    verify_gpu()

    if args.eval_only:
        print("Mode: Standalone Independent Test Evaluation (--eval-only)")
        run_test_evaluation(args)
        return

    local_yaml = verify_and_stage_dataset(args)
    run_training(args, local_yaml)

    if args.eval_test:
        run_test_evaluation(args)

if __name__ == "__main__":
    main()
