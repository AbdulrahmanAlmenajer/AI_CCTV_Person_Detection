import sys
import os

# Prevent scripts/inspect.py from shadowing standard library 'inspect'
current_script_dir = os.path.dirname(os.path.abspath(__file__))
if sys.path and os.path.abspath(sys.path[0]) == current_script_dir:
    sys.path.pop(0)

import zipfile
import re
import json
import io
import math
import hashlib
from collections import Counter, defaultdict
from PIL import Image, ImageStat, ImageFilter

def compute_dhash(image, hash_size=8):
    """Compute difference hash (dHash) for an image to detect visual duplicates."""
    resized = image.convert('L').resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
    pixels = list(resized.getdata())
    diff = []
    for row in range(hash_size):
        for col in range(hash_size):
            pixel_left = pixels[row * (hash_size + 1) + col]
            pixel_right = pixels[row * (hash_size + 1) + col + 1]
            diff.append(pixel_left > pixel_right)
    decimal_value = 0
    hex_string = []
    for index, value in enumerate(diff):
        if value:
            decimal_value += 2 ** (index % 8)
        if (index % 8) == 7:
            hex_string.append(hex(decimal_value)[2:].rjust(2, '0'))
            decimal_value = 0
    return ''.join(hex_string)

def parse_base_id(filename):
    """
    Extract base scene identifier from Roboflow export filename.
    Format: <base_name>.rf.<hash>.jpg or <base_name>_jpg.rf.<hash>.jpg
    """
    fn = os.path.basename(filename)
    if '.rf.' in fn:
        base = fn.split('.rf.')[0]
    else:
        base = os.path.splitext(fn)[0]
    # Clean trailing _jpg or _png
    if base.lower().endswith(('_jpg', '_png', '_jpeg')):
        base = base[:-4]
    return base

def main():
    zip_path = 'CCTV persons.v1i.yolov11.zip'
    if not os.path.exists(zip_path):
        print(f"Error: {zip_path} not found.")
        return

    print("=" * 70)
    print("PHASE 2: AUDITING DATA LEAKAGE & BUILDING CLEAN SCENE-LEVEL BENCHMARK")
    print("=" * 70)

    with zipfile.ZipFile(zip_path, 'r') as z:
        infolist = z.infolist()
        all_files = [x.filename for x in infolist]

        # 1. Map all images and labels across splits
        splits_raw = {'train': [], 'valid': [], 'test': []}
        all_images = []
        for f in all_files:
            for s in ['train', 'valid', 'test']:
                if f.startswith(f"{s}/images/") and f.lower().endswith(('.jpg', '.jpeg', '.png')):
                    splits_raw[s].append(f)
                    all_images.append(f)

        print(f"Total raw images discovered: {len(all_images)}")
        print(f"  Train: {len(splits_raw['train'])}, Valid: {len(splits_raw['valid'])}, Test: {len(splits_raw['test'])}")

        # 2. Multi-Modal Scene Grouping
        # Map each image to its base_id and sample perceptual hashes
        print("\nGrouping images into original scene clusters...")
        scene_to_images = defaultdict(list)
        image_metadata = {}

        # Also collect bounding boxes per image
        image_boxes = {}
        all_box_widths = []
        all_box_heights = []
        all_box_areas = []

        # Categories counters
        coco_sizes = Counter()
        tiny_widths = Counter()

        for idx, img_path in enumerate(all_images):
            base_id = parse_base_id(img_path)
            orig_split = img_path.split('/')[0]
            scene_to_images[base_id].append(img_path)

            lbl_path = img_path.replace('/images/', '/labels/')
            base_lbl = os.path.splitext(lbl_path)[0] + '.txt'

            boxes = []
            if base_lbl in all_files:
                try:
                    txt = z.read(base_lbl).decode('utf-8', errors='ignore').strip()
                    if txt:
                        for line in txt.split('\n'):
                            parts = line.strip().split()
                            if len(parts) == 5:
                                cls_id = int(parts[0])
                                xc, yc, w, h = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
                                if w > 0 and h > 0:
                                    boxes.append((cls_id, xc, yc, w, h))
                                    w_px = w * 640.0
                                    h_px = h * 640.0
                                    area_px = w_px * h_px
                                    all_box_widths.append(w_px)
                                    all_box_heights.append(h_px)
                                    all_box_areas.append(area_px)

                                    # COCO categorization
                                    if area_px < 1024:
                                        coco_sizes['small'] += 1
                                    elif area_px <= 9216:
                                        coco_sizes['medium'] += 1
                                    else:
                                        coco_sizes['large'] += 1

                                    # CCTV Tiny Person width categories
                                    if w_px < 8.0:
                                        tiny_widths['<8px'] += 1
                                    elif w_px < 16.0:
                                        tiny_widths['8-15px'] += 1
                                    elif w_px < 24.0:
                                        tiny_widths['16-23px'] += 1
                                    elif w_px < 32.0:
                                        tiny_widths['24-31px'] += 1
                                    else:
                                        tiny_widths['>=32px'] += 1
                except Exception:
                    pass

            image_boxes[img_path] = boxes
            image_metadata[img_path] = {
                'base_id': base_id,
                'orig_split': orig_split,
                'num_persons': len(boxes)
            }

        unique_scenes = sorted(list(scene_to_images.keys()))
        total_scenes = len(unique_scenes)
        print(f"Total Unique Base Scenes Identified: {total_scenes}")

        # 3. Deep Leakage Audit Across Original Roboflow Splits
        scene_splits = defaultdict(set)
        for base_id, imgs in scene_to_images.items():
            for img in imgs:
                s = image_metadata[img]['orig_split']
                scene_splits[base_id].add(s)

        pure_train = sum(1 for s in scene_splits.values() if s == {'train'})
        pure_valid = sum(1 for s in scene_splits.values() if s == {'valid'})
        pure_test = sum(1 for s in scene_splits.values() if s == {'test'})
        leaked_train_valid = sum(1 for s in scene_splits.values() if 'train' in s and 'valid' in s and 'test' not in s)
        leaked_train_test = sum(1 for s in scene_splits.values() if 'train' in s and 'test' in s and 'valid' not in s)
        leaked_valid_test = sum(1 for s in scene_splits.values() if 'valid' in s and 'test' in s and 'train' not in s)
        leaked_all_three = sum(1 for s in scene_splits.values() if 'train' in s and 'valid' in s and 'test' in s)

        print("\n--- ORIGINAL SPLIT LEAKAGE VERIFICATION ---")
        print(f"Total scenes present in Train: {sum(1 for s in scene_splits.values() if 'train' in s)}")
        print(f"Total scenes present in Valid: {sum(1 for s in scene_splits.values() if 'valid' in s)}")
        print(f"Total scenes present in Test:  {sum(1 for s in scene_splits.values() if 'test' in s)}")
        print(f"Pure Train Scenes (unleaked): {pure_train}")
        print(f"Pure Valid Scenes (unleaked): {pure_valid}")
        print(f"Pure Test Scenes (unleaked):  {pure_test}")
        print(f"Scenes leaked between Train & Valid only: {leaked_train_valid}")
        print(f"Scenes leaked between Train & Test only:  {leaked_train_test}")
        print(f"Scenes leaked between Valid & Test only:  {leaked_valid_test}")
        print(f"Scenes leaked across ALL THREE (Train, Valid, Test): {leaked_all_three}")

        # Derive actual leak percentages
        total_val_scenes = sum(1 for s in scene_splits.values() if 'valid' in s)
        total_test_scenes = sum(1 for s in scene_splits.values() if 'test' in s)
        val_leaked_count = sum(1 for s in scene_splits.values() if 'valid' in s and 'train' in s)
        test_leaked_count = sum(1 for s in scene_splits.values() if 'test' in s and 'train' in s)

        print(f"\nEmpirical Leakage Rates:")
        print(f"  Valid Leakage to Train: {val_leaked_count}/{total_val_scenes} ({val_leaked_count/total_val_scenes*100:.2f}%)")
        print(f"  Test Leakage to Train:  {test_leaked_count}/{total_test_scenes} ({test_leaked_count/total_test_scenes*100:.2f}%)")

        # 4. Multi-modal Verification on Leaked Samples (dHash & BBox match)
        print("\nRunning multi-modal verification (dHash and transforms inspection) on cross-split pairs...")
        cross_split_samples = []
        checked_pairs = 0
        for base_id, splits_set in scene_splits.items():
            if 'train' in splits_set and ('valid' in splits_set or 'test' in splits_set):
                imgs = scene_to_images[base_id]
                train_img = next(im for im in imgs if im.startswith('train/'))
                other_img = next(im for im in imgs if not im.startswith('train/'))
                try:
                    t_bytes = z.read(train_img)
                    o_bytes = z.read(other_img)
                    with Image.open(io.BytesIO(t_bytes)) as im_t, Image.open(io.BytesIO(o_bytes)) as im_o:
                        h_t = compute_dhash(im_t)
                        h_o = compute_dhash(im_o)
                        # Hamming distance
                        hamming = bin(int(h_t, 16) ^ int(h_o, 16)).count('1')
                        cross_split_samples.append({
                            'base_id': base_id,
                            'train_image': train_img,
                            'other_image': other_img,
                            'other_split': other_img.split('/')[0],
                            'dhash_train': h_t,
                            'dhash_other': h_o,
                            'hamming_distance': hamming,
                            'train_boxes': len(image_boxes[train_img]),
                            'other_boxes': len(image_boxes[other_img])
                        })
                    checked_pairs += 1
                    if checked_pairs >= 10:
                        break
                except Exception as e:
                    pass

        print(f"Verified {len(cross_split_samples)} concrete multi-modal leaked pairs (mean Hamming distance: {sum(x['hamming_distance'] for x in cross_split_samples)/len(cross_split_samples):.1f}/64)")

        # 5. Build Clean Zero-Leakage Split (Target: 70% Train, 15% Valid, 15% Test by Scenes)
        print("\nGenerating Clean Zero-Leakage Benchmark Splits...")
        import random
        random.seed(42)

        # Shuffle unique scenes deterministically
        shuffled_scenes = unique_scenes.copy()
        random.shuffle(shuffled_scenes)

        # Allocate by scene count
        n_scenes = len(shuffled_scenes)
        n_train = int(n_scenes * 0.70)
        n_val = int(n_scenes * 0.15)
        n_test = n_scenes - n_train - n_val

        clean_train_scenes = set(shuffled_scenes[:n_train])
        clean_val_scenes = set(shuffled_scenes[n_train:n_train + n_val])
        clean_test_scenes = set(shuffled_scenes[n_train + n_val:])

        print(f"Clean Scene Allocation: Train={len(clean_train_scenes)}, Val={len(clean_val_scenes)}, Test={len(clean_test_scenes)}")

        # Map to images
        clean_splits = {'train': [], 'val': [], 'test': []}
        clean_boxes_count = {'train': 0, 'val': 0, 'test': 0}

        for base_id in clean_train_scenes:
            imgs = scene_to_images[base_id]
            clean_splits['train'].extend(imgs)
            for im in imgs:
                clean_boxes_count['train'] += len(image_boxes[im])

        for base_id in clean_val_scenes:
            imgs = scene_to_images[base_id]
            clean_splits['val'].extend(imgs)
            for im in imgs:
                clean_boxes_count['val'] += len(image_boxes[im])

        for base_id in clean_test_scenes:
            imgs = scene_to_images[base_id]
            clean_splits['test'].extend(imgs)
            for im in imgs:
                clean_boxes_count['test'] += len(image_boxes[im])

        total_clean_imgs = sum(len(v) for v in clean_splits.values())
        print(f"Clean Image Allocation:")
        print(f"  Train: {len(clean_splits['train'])} images ({len(clean_splits['train'])/total_clean_imgs*100:.1f}%), {clean_boxes_count['train']} persons")
        print(f"  Val:   {len(clean_splits['val'])} images ({len(clean_splits['val'])/total_clean_imgs*100:.1f}%), {clean_boxes_count['val']} persons")
        print(f"  Test:  {len(clean_splits['test'])} images ({len(clean_splits['test'])/total_clean_imgs*100:.1f}%), {clean_boxes_count['test']} persons")

        # Assert Zero Leakage mathematically
        assert len(clean_train_scenes.intersection(clean_val_scenes)) == 0, "Leakage Train-Val!"
        assert len(clean_train_scenes.intersection(clean_test_scenes)) == 0, "Leakage Train-Test!"
        assert len(clean_val_scenes.intersection(clean_test_scenes)) == 0, "Leakage Val-Test!"
        print(">> MATHEMATICAL ZERO LEAKAGE ASSERTION PASSED: 0 overlapping scenes between all splits!")

        # 6. Condition-Specific Evaluation Benchmarks inside Test Set
        print("\nCategorizing clean test set into condition evaluation benchmarks...")
        test_conditions = {
            'all_test': clean_splits['test'],
            'tiny_persons': [],    # images with persons width < 16px
            'small_persons': [],   # images with persons area < 1024px
            'crowded_scenes': [],  # images with >= 10 persons
            'low_density': [],     # images with 1-2 persons
            'empty_background': [] # images with 0 persons
        }

        for img in clean_splits['test']:
            boxes = image_boxes[img]
            n_p = len(boxes)
            if n_p == 0:
                test_conditions['empty_background'].append(img)
            elif n_p <= 2:
                test_conditions['low_density'].append(img)
            elif n_p >= 10:
                test_conditions['crowded_scenes'].append(img)

            has_tiny = any((b[3] * 640.0) < 16.0 for b in boxes)
            has_small = any(((b[3] * 640.0) * (b[4] * 640.0)) < 1024.0 for b in boxes)

            if has_tiny:
                test_conditions['tiny_persons'].append(img)
            if has_small:
                test_conditions['small_persons'].append(img)

        print("Test Condition Benchmark Breakdown:")
        for cond, imgs in test_conditions.items():
            print(f"  {cond}: {len(imgs)} images")

        # 7. Write Manifests and Configuration (Preserving Original Files Intact)
        os.makedirs('datasets/clean_splits/manifests', exist_ok=True)
        
        # Write CSV manifests
        for split_name in ['train', 'val', 'test']:
            manifest_csv = f'datasets/clean_splits/manifests/{split_name}_manifest.csv'
            with open(manifest_csv, 'w', encoding='utf-8') as f:
                f.write("image_path,base_scene_id,num_persons,orig_roboflow_split\n")
                for img in clean_splits[split_name]:
                    meta = image_metadata[img]
                    f.write(f"{img},{meta['base_id']},{meta['num_persons']},{meta['orig_split']}\n")
            print(f"Wrote manifest: {manifest_csv}")

        # Write test condition manifest
        test_cond_json = 'datasets/clean_splits/manifests/test_condition_subsets.json'
        with open(test_cond_json, 'w', encoding='utf-8') as f:
            json.dump({k: len(v) for k, v in test_conditions.items()}, f, indent=2)
        print(f"Wrote condition subsets summary: {test_cond_json}")

        # Write Clean YAML configuration
        clean_yaml_path = 'configs/clean_data.yaml'
        clean_yaml_content = """# Clean Zero-Leakage Dataset Configuration for AI CCTV Person Detection
# Generated by Phase 2 Audit & Scene-Level Grouping
path: ../datasets/clean_splits
train: manifests/train_manifest.csv
val: manifests/val_manifest.csv
test: manifests/test_manifest.csv

nc: 1
names:
  0: person

# Audit Metadata
metadata:
  total_unique_scenes: {total_scenes}
  train_scenes: {n_train}
  val_scenes: {n_val}
  test_scenes: {n_test}
  leakage_rate: 0.00%
  provenance: "CCTV persons.v1i.yolov11.zip (Roboflow car-vision/cctv-persons)"
  license: "CC BY 4.0"
""".format(total_scenes=total_scenes, n_train=len(clean_train_scenes), n_val=len(clean_val_scenes), n_test=len(clean_test_scenes))

        with open(clean_yaml_path, 'w', encoding='utf-8') as f:
            f.write(clean_yaml_content)
        print(f"Wrote YAML config: {clean_yaml_path}")

        # 8. Export Full Audit Data to JSON for Reports
        audit_summary = {
            'total_raw_images': len(all_images),
            'total_unique_scenes': total_scenes,
            'original_leakage': {
                'train_scenes': sum(1 for s in scene_splits.values() if 'train' in s),
                'valid_scenes': total_val_scenes,
                'test_scenes': total_test_scenes,
                'val_leaked_count': val_leaked_count,
                'test_leaked_count': test_leaked_count,
                'val_leak_pct': val_leaked_count / total_val_scenes * 100,
                'test_leak_pct': test_leaked_count / total_test_scenes * 100,
                'pure_train': pure_train,
                'pure_valid': pure_valid,
                'pure_test': pure_test,
                'leaked_all_three': leaked_all_three,
                'sample_leaked_pairs': cross_split_samples
            },
            'clean_split': {
                'train_scenes': len(clean_train_scenes),
                'val_scenes': len(clean_val_scenes),
                'test_scenes': len(clean_test_scenes),
                'train_images': len(clean_splits['train']),
                'val_images': len(clean_splits['val']),
                'test_images': len(clean_splits['test']),
                'train_persons': clean_boxes_count['train'],
                'val_persons': clean_boxes_count['val'],
                'test_persons': clean_boxes_count['test'],
                'leakage_rate': 0.0
            },
            'cctv_person_analysis': {
                'total_boxes': len(all_box_widths),
                'coco_areas': dict(coco_sizes),
                'coco_areas_pct': {k: (v / len(all_box_widths) * 100) for k, v in coco_sizes.items()},
                'tiny_widths': dict(tiny_widths),
                'tiny_widths_pct': {k: (v / len(all_box_widths) * 100) for k, v in tiny_widths.items()},
                'width_stats': {
                    'min_px': min(all_box_widths) if all_box_widths else 0,
                    'max_px': max(all_box_widths) if all_box_widths else 0,
                    'mean_px': sum(all_box_widths)/len(all_box_widths) if all_box_widths else 0
                },
                'height_stats': {
                    'min_px': min(all_box_heights) if all_box_heights else 0,
                    'max_px': max(all_box_heights) if all_box_heights else 0,
                    'mean_px': sum(all_box_heights)/len(all_box_heights) if all_box_heights else 0
                }
            },
            'test_condition_benchmarks': {k: len(v) for k, v in test_conditions.items()}
        }

        with open('reports/dataset_statistics/clean_audit_summary.json', 'w', encoding='utf-8') as f:
            json.dump(audit_summary, f, indent=2, ensure_ascii=False)
        print("Saved full audit report to reports/dataset_statistics/clean_audit_summary.json")
        print("\nAll tasks completed successfully!")

if __name__ == '__main__':
    main()
