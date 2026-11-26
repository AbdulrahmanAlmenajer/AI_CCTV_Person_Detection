"""
Google Colab / Linux Cloud GPU Training Runner for AI_CCTV_Person_Detection
EXP-001 Clean Baseline

This script provides the complete, self-contained workflow to run EXP-001 on a
cloud GPU (e.g. Google Colab free T4, Kaggle, or RunPod) in ~1.5 hours,
avoiding the ~14-day CPU bottleneck on local hardware.
"""

import os
import sys

COLAB_SETUP_INSTRUCTIONS = """
# ==============================================================================
# HOW TO RUN IN GOOGLE COLAB (Free T4 GPU):
# ==============================================================================
# 1. Open Google Colab (https://colab.research.google.com)
# 2. Runtime -> Change runtime type -> Select T4 GPU (Hardware accelerator)
# 3. Mount Google Drive or upload project folder:
#    from google.colab import drive
#    drive.mount('/content/drive')
#    %cd /content/drive/MyDrive/AI_CCTV_Person_Detection
#
# 4. Install Ultralytics and dependencies:
#    !pip install ultralytics
#
# 5. Extract images once from the untouched original zip:
#    !unzip -q "CCTV persons.v1i.yolov11.zip" -d datasets/extracted
#
# 6. Run EXP-001 on GPU (Device 0):
#    !yolo detect train \\
#        data=configs/clean_data_colab.yaml \\
#        model=yolo11n.pt \\
#        epochs=50 \\
#        batch=16 \\
#        imgsz=640 \\
#        device=0 \\
#        workers=4 \\
#        optimizer=AdamW \\
#        lr0=0.001 \\
#        lrf=0.01 \\
#        project=runs/experiments \\
#        name=EXP-001-Clean-Baseline-GPU
#
# 7. Evaluate on the clean zero-leakage test set:
#    !yolo detect val \\
#        data=configs/clean_data_colab.yaml \\
#        model=runs/experiments/EXP-001-Clean-Baseline-GPU/weights/best.pt \\
#        split=test \\
#        device=0
# ==============================================================================
"""

def generate_colab_yaml():
    colab_yaml_content = """# Clean Zero-Leakage Dataset Configuration for Google Colab / Linux GPU
# Compatible with extracted CCTV archive structure
path: /content/AI_CCTV_Person_Detection/datasets/extracted
train: ../clean_splits/manifests/train.txt
val: ../clean_splits/manifests/val.txt
test: ../clean_splits/manifests/test.txt

nc: 1
names:
  0: person

# Metadata
metadata:
  leakage_rate: 0.00%
  provenance: "CCTV persons.v1i.yolov11.zip"
  target_hardware: "NVIDIA T4 / V100 / A10G / RTX 3060+"
  estimated_training_time: "1.5 - 2.0 hours for 50 epochs"
"""
    os.makedirs('configs', exist_ok=True)
    with open('configs/clean_data_colab.yaml', 'w', encoding='utf-8') as f:
        f.write(colab_yaml_content)
    print("Created configs/clean_data_colab.yaml for Google Colab & Linux GPU environments.")

if __name__ == '__main__':
    generate_colab_yaml()
    print(COLAB_SETUP_INSTRUCTIONS)
