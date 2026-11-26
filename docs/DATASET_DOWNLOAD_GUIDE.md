# COCO 2017 acquisition and preparation

Acquisition is manual. Use only the official COCO archives and follow their license and access terms. This project does not download data. Expected archives:

- Official `train2017.zip`
- Official `val2017.zip`
- Official `annotations_trainval2017.zip`

The importer selects a bounded sample (defaults: 1,000 train images and 300 validation images) using seed 42. It reads the matching `instances_train2017.json` and `instances_val2017.json` from the annotation archive, then extracts only the selected JPEGs and those two annotation JSON files. The importer never mixes source image splits and refuses existing import destinations.

## Review before import

Run the ZIP dry-run first. It checks CRC, safe paths, archive limits, image-to-annotation names, required annotation files, and available space. It prints every selected archive member and estimated required bytes.

```powershell
python scripts/import_coco_zip.py --train-images C:\data\train2017.zip --val-images C:\data\val2017.zip --annotations C:\data\annotations_trainval2017.zip --train-limit 1000 --val-limit 300 --seed 42 --dry-run
```

If the estimated usage fits, import that limited sample:

```powershell
python scripts/import_coco_zip.py --train-images C:\data\train2017.zip --val-images C:\data\val2017.zip --annotations C:\data\annotations_trainval2017.zip --train-limit 1000 --val-limit 300 --seed 42
```

Input layout becomes `datasets/raw/coco2017/images/{train2017,val2017}` and `datasets/raw/coco2017/annotations/annotations/instances_{train2017,val2017}.json`.

## Review before dataset conversion

The converter writes source train images only to `datasets/processed/images/train` and source validation images only to `images/val`, with matching YOLO labels in `labels/{train,val}`. It keeps person annotations, clips valid boxes to image bounds, logs malformed or zero-area boxes, and includes negative images. It prints output paths, required/available disk space and statistics in dry-run mode.

```powershell
python scripts/prepare_coco.py --train-limit 1000 --val-limit 300 --seed 42 --dry-run
```

After checking the planned output and disk figures, prepare the dataset:

```powershell
python scripts/prepare_coco.py --train-limit 1000 --val-limit 300 --seed 42
```

Reports and up to 24 annotated previews are written under `reports/dataset_statistics/`. Review `dataset_report.md`, `summary.json`, `summary.csv`, and `preview/` before any model training. No `test` split is created from these two source splits. Low-resolution or CCTV variants should be generated only after reviewing the split and only under training.

If official publisher-verified SHA-256 values are available, pass them through `--sha256-train-images`, `--sha256-val-images`, and `--sha256-annotations`. Locally calculated hashes identify the archives but do not authenticate their source. Never use unofficial mirrors or disable TLS verification.
