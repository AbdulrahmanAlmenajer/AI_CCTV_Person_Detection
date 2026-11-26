import os
import sys

# Prevent scripts/inspect.py from shadowing standard library 'inspect'
current_script_dir = os.path.dirname(os.path.abspath(__file__))
if sys.path and os.path.abspath(sys.path[0]) == current_script_dir:
    sys.path.pop(0)

import zipfile
import shutil
import hashlib
import json
import time
import pandas as pd

def compute_sha256(file_path):
    """Compute SHA256 hash of a file efficiently in chunks."""
    h = hashlib.sha256()
    with open(file_path, 'rb') as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

def main():
    print("=" * 70)
    print("PREPARING LOCAL GOOGLE DRIVE DATASET STAGING PACKAGES")
    print("=" * 70)

    zip_path = 'CCTV persons.v1i.yolov11.zip'
    if not os.path.exists(zip_path):
        print(f"ERROR: {zip_path} not found.")
        return

    staging_dir = os.path.abspath('datasets/drive_staging')
    train_val_dir = os.path.join(staging_dir, 'EXP001_Clean_Train_Val')
    test_dir = os.path.join(staging_dir, 'EXP001_Clean_Test')

    # Create directory structures
    for d in [
        os.path.join(train_val_dir, 'images', 'train'),
        os.path.join(train_val_dir, 'images', 'val'),
        os.path.join(train_val_dir, 'labels', 'train'),
        os.path.join(train_val_dir, 'labels', 'val'),
        os.path.join(train_val_dir, 'manifests'),
        os.path.join(train_val_dir, 'configs'),
        os.path.join(test_dir, 'images', 'test'),
        os.path.join(test_dir, 'labels', 'test'),
        os.path.join(test_dir, 'manifests'),
        os.path.join(test_dir, 'configs')
    ]:
        os.makedirs(d, exist_ok=True)

    print("Loading clean manifests...")
    train_manifest = 'datasets/clean_splits/manifests/train_manifest.csv'
    val_manifest = 'datasets/clean_splits/manifests/val_manifest.csv'
    test_manifest = 'datasets/clean_splits/manifests/test_manifest.csv'

    df_train = pd.read_csv(train_manifest)
    df_val = pd.read_csv(val_manifest)
    df_test = pd.read_csv(test_manifest)

    print(f"Manifest counts: Train={len(df_train)}, Val={len(df_val)}, Test={len(df_test)}")

    # Copy manifests into packages
    shutil.copy2(train_manifest, os.path.join(train_val_dir, 'manifests', 'train_manifest.csv'))
    shutil.copy2(val_manifest, os.path.join(train_val_dir, 'manifests', 'val_manifest.csv'))
    shutil.copy2(test_manifest, os.path.join(test_dir, 'manifests', 'test_manifest.csv'))

    # Generate text path lists (.txt)
    with open(os.path.join(train_val_dir, 'manifests', 'train.txt'), 'w', encoding='utf-8') as f:
        for p in df_train['image_path']:
            fn = os.path.basename(p)
            f.write(f"images/train/{fn}\n")

    with open(os.path.join(train_val_dir, 'manifests', 'val.txt'), 'w', encoding='utf-8') as f:
        for p in df_val['image_path']:
            fn = os.path.basename(p)
            f.write(f"images/val/{fn}\n")

    with open(os.path.join(test_dir, 'manifests', 'test.txt'), 'w', encoding='utf-8') as f:
        for p in df_test['image_path']:
            fn = os.path.basename(p)
            f.write(f"images/test/{fn}\n")

    # Generate data.yaml for Train_Val package
    train_val_yaml = os.path.join(train_val_dir, 'configs', 'data.yaml')
    with open(train_val_yaml, 'w', encoding='utf-8') as f:
        f.write("""# Clean Zero-Leakage Dataset Configuration for EXP-001 Training
path: .
train: manifests/train.txt
val: manifests/val.txt

nc: 1
names:
  0: person

metadata:
  package: EXP001_Clean_Train_Val
  train_images: 18288
  val_images: 3841
  leakage_rate: 0.00%
  provenance: "Roboflow car-vision/cctv-persons"
  license: "CC BY 4.0"
""")

    # Generate data.yaml for Test package
    test_yaml = os.path.join(test_dir, 'configs', 'data.yaml')
    with open(test_yaml, 'w', encoding='utf-8') as f:
        f.write("""# Clean Zero-Leakage Dataset Configuration for Independent Test Evaluation
path: .
test: manifests/test.txt

nc: 1
names:
  0: person

metadata:
  package: EXP001_Clean_Test
  test_images: 3942
  independent_benchmark: true
  provenance: "Roboflow car-vision/cctv-persons"
  license: "CC BY 4.0"
""")

    # Extract files from original zip into target directories
    print("\nExtracting images and labels from zip into staging folders...")
    start_time = time.time()
    
    with zipfile.ZipFile(zip_path, 'r') as z:
        # 1. Train Extraction
        print("Extracting Train images and labels (18,288 items)...")
        for idx, row in df_train.iterrows():
            img_p = row['image_path']
            fn = os.path.basename(img_p)
            out_img = os.path.join(train_val_dir, 'images', 'train', fn)
            with open(out_img, 'wb') as f:
                f.write(z.read(img_p))

            lbl_p = img_p.replace('/images/', '/labels/')
            lbl_p = os.path.splitext(lbl_p)[0] + '.txt'
            lbl_fn = os.path.basename(lbl_p)
            out_lbl = os.path.join(train_val_dir, 'labels', 'train', lbl_fn)
            try:
                with open(out_lbl, 'wb') as f:
                    f.write(z.read(lbl_p))
            except KeyError:
                open(out_lbl, 'w').close()

        # 2. Val Extraction
        print("Extracting Val images and labels (3,841 items)...")
        for idx, row in df_val.iterrows():
            img_p = row['image_path']
            fn = os.path.basename(img_p)
            out_img = os.path.join(train_val_dir, 'images', 'val', fn)
            with open(out_img, 'wb') as f:
                f.write(z.read(img_p))

            lbl_p = img_p.replace('/images/', '/labels/')
            lbl_p = os.path.splitext(lbl_p)[0] + '.txt'
            lbl_fn = os.path.basename(lbl_p)
            out_lbl = os.path.join(train_val_dir, 'labels', 'val', lbl_fn)
            try:
                with open(out_lbl, 'wb') as f:
                    f.write(z.read(lbl_p))
            except KeyError:
                open(out_lbl, 'w').close()

        # 3. Test Extraction
        print("Extracting Test images and labels (3,942 items)...")
        for idx, row in df_test.iterrows():
            img_p = row['image_path']
            fn = os.path.basename(img_p)
            out_img = os.path.join(test_dir, 'images', 'test', fn)
            with open(out_img, 'wb') as f:
                f.write(z.read(img_p))

            lbl_p = img_p.replace('/images/', '/labels/')
            lbl_p = os.path.splitext(lbl_p)[0] + '.txt'
            lbl_fn = os.path.basename(lbl_p)
            out_lbl = os.path.join(test_dir, 'labels', 'test', lbl_fn)
            try:
                with open(out_lbl, 'wb') as f:
                    f.write(z.read(lbl_p))
            except KeyError:
                open(out_lbl, 'w').close()

    elapsed = time.time() - start_time
    print(f"Extraction completed in {elapsed:.1f} seconds.")

    # Generate metadata.json and SHA256SUMS.txt for Train_Val package
    print("\nGenerating metadata and SHA256 checksums for Train_Val package...")
    train_val_meta = {
        "package_name": "EXP001_Clean_Train_Val",
        "description": "Clean, zero-leakage training and validation set for AI_CCTV_Person_Detection",
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "splits": {
            "train": {
                "images": len(df_train),
                "labels": len(df_train),
                "unique_scenes": len(set(df_train['base_scene_id'])),
                "total_persons": int(df_train['num_persons'].sum())
            },
            "val": {
                "images": len(df_val),
                "labels": len(df_val),
                "unique_scenes": len(set(df_val['base_scene_id'])),
                "total_persons": int(df_val['num_persons'].sum())
            }
        },
        "leakage_rate": 0.0,
        "class_mapping": {"0": "person"},
        "image_size": [640, 640],
        "format": "YOLOv11"
    }

    with open(os.path.join(train_val_dir, 'metadata.json'), 'w', encoding='utf-8') as f:
        json.dump(train_val_meta, f, indent=2)

    # Compute key SHA256 checksums for Train_Val
    tv_checksums = [
        f"{compute_sha256(os.path.join(train_val_dir, 'manifests', 'train_manifest.csv'))}  manifests/train_manifest.csv",
        f"{compute_sha256(os.path.join(train_val_dir, 'manifests', 'val_manifest.csv'))}  manifests/val_manifest.csv",
        f"{compute_sha256(os.path.join(train_val_dir, 'manifests', 'train.txt'))}  manifests/train.txt",
        f"{compute_sha256(os.path.join(train_val_dir, 'manifests', 'val.txt'))}  manifests/val.txt",
        f"{compute_sha256(os.path.join(train_val_dir, 'configs', 'data.yaml'))}  configs/data.yaml",
        f"{compute_sha256(os.path.join(train_val_dir, 'metadata.json'))}  metadata.json"
    ]
    with open(os.path.join(train_val_dir, 'SHA256SUMS.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(tv_checksums) + '\n')

    # Generate metadata.json and SHA256SUMS.txt for Test package
    print("Generating metadata and SHA256 checksums for Test package...")
    test_meta = {
        "package_name": "EXP001_Clean_Test",
        "description": "Completely separate, zero-leakage test benchmark for independent evaluation",
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "splits": {
            "test": {
                "images": len(df_test),
                "labels": len(df_test),
                "unique_scenes": len(set(df_test['base_scene_id'])),
                "total_persons": int(df_test['num_persons'].sum())
            }
        },
        "leakage_rate": 0.0,
        "class_mapping": {"0": "person"},
        "image_size": [640, 640],
        "format": "YOLOv11"
    }

    with open(os.path.join(test_dir, 'metadata.json'), 'w', encoding='utf-8') as f:
        json.dump(test_meta, f, indent=2)

    t_checksums = [
        f"{compute_sha256(os.path.join(test_dir, 'manifests', 'test_manifest.csv'))}  manifests/test_manifest.csv",
        f"{compute_sha256(os.path.join(test_dir, 'manifests', 'test.txt'))}  manifests/test.txt",
        f"{compute_sha256(os.path.join(test_dir, 'configs', 'data.yaml'))}  configs/data.yaml",
        f"{compute_sha256(os.path.join(test_dir, 'metadata.json'))}  metadata.json"
    ]
    with open(os.path.join(test_dir, 'SHA256SUMS.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(t_checksums) + '\n')

    # Create solid .zip archives for fast cloud upload & fast Colab loading
    print("\nCreating solid archive packages for fast Google Drive transfer...")
    zip_tv_path = os.path.join(staging_dir, 'EXP001_Clean_Train_Val.zip')
    zip_t_path = os.path.join(staging_dir, 'EXP001_Clean_Test.zip')

    print(f"Creating {os.path.basename(zip_tv_path)}...")
    shutil.make_archive(zip_tv_path.replace('.zip', ''), 'zip', train_val_dir)

    print(f"Creating {os.path.basename(zip_t_path)}...")
    shutil.make_archive(zip_t_path.replace('.zip', ''), 'zip', test_dir)

    # Compute checksum of the solid archives
    tv_zip_hash = compute_sha256(zip_tv_path)
    t_zip_hash = compute_sha256(zip_t_path)

    tv_size_mb = os.path.getsize(zip_tv_path) / (1024**2)
    t_size_mb = os.path.getsize(zip_t_path) / (1024**2)

    print("\n" + "=" * 70)
    print("STAGING SUMMARY & VERIFICATION")
    print("=" * 70)
    print(f"Train_Val Directory: {train_val_dir}")
    print(f"  Train: {len(os.listdir(os.path.join(train_val_dir, 'images', 'train')))} images, {len(os.listdir(os.path.join(train_val_dir, 'labels', 'train')))} labels")
    print(f"  Val:   {len(os.listdir(os.path.join(train_val_dir, 'images', 'val')))} images, {len(os.listdir(os.path.join(train_val_dir, 'labels', 'val')))} labels")
    print(f"  Archive: {zip_tv_path} ({tv_size_mb:.1f} MB, SHA256: {tv_zip_hash})")

    print(f"\nTest Directory: {test_dir}")
    print(f"  Test:  {len(os.listdir(os.path.join(test_dir, 'images', 'test')))} images, {len(os.listdir(os.path.join(test_dir, 'labels', 'test')))} labels")
    print(f"  Archive: {zip_t_path} ({t_size_mb:.1f} MB, SHA256: {t_zip_hash})")

    # Record manifest in staging
    archive_manifest = {
        "train_val_archive": {
            "filename": "EXP001_Clean_Train_Val.zip",
            "size_mb": tv_size_mb,
            "sha256": tv_zip_hash,
            "images_count": len(df_train) + len(df_val)
        },
        "test_archive": {
            "filename": "EXP001_Clean_Test.zip",
            "size_mb": t_size_mb,
            "sha256": t_zip_hash,
            "images_count": len(df_test)
        }
    }
    with open(os.path.join(staging_dir, 'STAGING_MANIFEST.json'), 'w', encoding='utf-8') as f:
        json.dump(archive_manifest, f, indent=2)

    print("\n>> LOCAL DATASET PREPARATION COMPLETED SUCCESSFULLY!")

if __name__ == '__main__':
    main()
