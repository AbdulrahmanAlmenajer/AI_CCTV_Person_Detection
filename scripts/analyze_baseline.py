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
from collections import Counter, defaultdict
from PIL import Image

def main():
    zip_path = 'CCTV persons.v1i.yolov11.zip'
    if not os.path.exists(zip_path):
        print(f"Error: {zip_path} not found.")
        return

    print("Analyzing CCTV persons dataset...")
    with zipfile.ZipFile(zip_path, 'r') as z:
        infolist = z.infolist()
        total_uncompressed = sum(x.file_size for x in infolist)
        total_compressed = sum(x.compress_size for x in infolist)
        
        print(f"Total files in archive: {len(infolist)}")
        print(f"Compressed size: {total_compressed / (1024**3):.3f} GB ({total_compressed / (1024**2):.2f} MB)")
        print(f"Uncompressed size: {total_uncompressed / (1024**3):.3f} GB ({total_uncompressed / (1024**2):.2f} MB)")

        splits = {
            'train': {'imgs': [], 'lbls': []},
            'valid': {'imgs': [], 'lbls': []},
            'test': {'imgs': [], 'lbls': []}
        }
        
        for info in infolist:
            name = info.filename
            for s in ['train', 'valid', 'test']:
                if name.startswith(f"{s}/images/") and (name.lower().endswith(('.jpg', '.jpeg', '.png'))):
                    splits[s]['imgs'].append(name)
                elif name.startswith(f"{s}/labels/") and name.endswith('.txt'):
                    splits[s]['lbls'].append(name)

        print("\n--- Split File Counts ---")
        for s in ['train', 'valid', 'test']:
            print(f"Split {s}: {len(splits[s]['imgs'])} images, {len(splits[s]['lbls'])} labels")

        # 1. Base image leakage analysis
        base_names = {'train': defaultdict(list), 'valid': defaultdict(list), 'test': defaultdict(list)}
        for s in ['train', 'valid', 'test']:
            for img in splits[s]['imgs']:
                fn = os.path.basename(img)
                base = fn.split('.rf.')[0] if '.rf.' in fn else fn
                base_names[s][base].append(fn)

        train_bases = set(base_names['train'].keys())
        val_bases = set(base_names['valid'].keys())
        test_bases = set(base_names['test'].keys())

        print(f"\n--- Source Base Images (before Roboflow 3x augmentation) ---")
        print(f"Train base images: {len(train_bases)} (Expanded to {len(splits['train']['imgs'])} augmented images, avg {len(splits['train']['imgs'])/len(train_bases):.2f}x)")
        print(f"Valid base images: {len(val_bases)} (Expanded to {len(splits['valid']['imgs'])} images, avg {len(splits['valid']['imgs'])/len(val_bases):.2f}x)")
        print(f"Test base images: {len(test_bases)} (Expanded to {len(splits['test']['imgs'])} images, avg {len(splits['test']['imgs'])/len(test_bases):.2f}x)")

        leak_train_val = train_bases.intersection(val_bases)
        leak_train_test = train_bases.intersection(test_bases)
        leak_val_test = val_bases.intersection(test_bases)

        print(f"\n--- Data Leakage Check ---")
        print(f"Train & Valid overlap: {len(leak_train_val)} base images")
        print(f"Train & Test overlap: {len(leak_train_test)} base images")
        print(f"Valid & Test overlap: {len(leak_val_test)} base images")

        # 2. Detailed Label & BBox Analysis
        stats = {}
        for s in ['train', 'valid', 'test']:
            print(f"\nProcessing labels for {s}...")
            lbl_set = set(splits[s]['lbls'])
            img_set = set(splits[s]['imgs'])
            
            box_counts = []
            classes_seen = Counter()
            small_boxes = 0   # area < 32^2 (area_norm < 0.0025 on 640x640)
            med_boxes = 0     # 32^2 <= area <= 96^2 (0.0025 <= area_norm <= 0.0225)
            large_boxes = 0   # area > 96^2 (area_norm > 0.0225)
            invalid_boxes = 0
            out_of_bounds = 0
            duplicate_boxes = 0
            empty_images = 0
            total_boxes = 0
            aspect_ratios = []
            box_areas_norm = []

            for img_path in splits[s]['imgs']:
                # construct expected label path
                lbl_path = img_path.replace('/images/', '/labels/')
                base_no_ext = os.path.splitext(lbl_path)[0]
                lbl_path_txt = base_no_ext + '.txt'
                
                if lbl_path_txt not in lbl_set:
                    empty_images += 1
                    box_counts.append(0)
                    continue

                raw_data = z.read(lbl_path_txt).decode('utf-8', errors='ignore').strip()
                if not raw_data:
                    empty_images += 1
                    box_counts.append(0)
                    continue

                lines = raw_data.split('\n')
                img_boxes = []
                img_box_count = 0

                for line in lines:
                    line = line.strip()
                    if not line:
                        continue
                    parts = line.split()
                    if len(parts) != 5:
                        invalid_boxes += 1
                        continue
                    try:
                        cls_id = int(parts[0])
                        xc = float(parts[1])
                        yc = float(parts[2])
                        w = float(parts[3])
                        h = float(parts[4])
                    except ValueError:
                        invalid_boxes += 1
                        continue

                    classes_seen[cls_id] += 1
                    total_boxes += 1
                    img_box_count += 1

                    # Check validity
                    if w <= 0 or h <= 0 or xc < 0 or xc > 1 or yc < 0 or yc > 1:
                        invalid_boxes += 1

                    x1 = xc - w / 2
                    y1 = yc - h / 2
                    x2 = xc + w / 2
                    y2 = yc + h / 2
                    if x1 < -0.01 or y1 < -0.01 or x2 > 1.01 or y2 > 1.01:
                        out_of_bounds += 1

                    # Check duplicates
                    box_tuple = (cls_id, round(xc, 4), round(yc, 4), round(w, 4), round(h, 4))
                    if box_tuple in img_boxes:
                        duplicate_boxes += 1
                    img_boxes.append(box_tuple)

                    # Size categorization (assuming 640x640 standard canvas)
                    area_norm = w * h
                    box_areas_norm.append(area_norm)
                    # COCO definitions:
                    # small: area < 32^2 = 1024 px. In 640x640 (409,600 px), 1024 / 409600 = 0.0025
                    # medium: 1024 to 9216 px. In 640x640, 9216 / 409600 = 0.0225
                    # large: area > 9216 px (0.0225)
                    if area_norm < 0.0025:
                        small_boxes += 1
                    elif area_norm <= 0.0225:
                        med_boxes += 1
                    else:
                        large_boxes += 1

                    if h > 0:
                        aspect_ratios.append(w / h)

                box_counts.append(img_box_count)

            stats[s] = {
                'total_images': len(splits[s]['imgs']),
                'empty_images': empty_images,
                'images_with_persons': len(splits[s]['imgs']) - empty_images,
                'total_boxes': total_boxes,
                'avg_boxes_per_image': total_boxes / len(splits[s]['imgs']) if splits[s]['imgs'] else 0,
                'max_boxes_in_single_image': max(box_counts) if box_counts else 0,
                'classes_seen': dict(classes_seen),
                'small_boxes': small_boxes,
                'medium_boxes': med_boxes,
                'large_boxes': large_boxes,
                'small_pct': (small_boxes / total_boxes * 100) if total_boxes else 0,
                'medium_pct': (med_boxes / total_boxes * 100) if total_boxes else 0,
                'large_pct': (large_boxes / total_boxes * 100) if total_boxes else 0,
                'invalid_boxes': invalid_boxes,
                'out_of_bounds': out_of_bounds,
                'duplicate_boxes': duplicate_boxes
            }

        # 3. Sample image dimensions & quality
        print("\nVerifying image dimensions and visual characteristics on sample...")
        sample_sizes = Counter()
        brightness_scores = []
        edge_variances = []
        from PIL import ImageStat, ImageFilter

        sample_imgs = splits['train']['imgs'][:200] + splits['valid']['imgs'][:100] + splits['test']['imgs'][:100]
        for img_name in sample_imgs:
            try:
                img_bytes = z.read(img_name)
                with Image.open(io.BytesIO(img_bytes)) as im:
                    sample_sizes[im.size] += 1
                    gray = im.convert('L')
                    stat = ImageStat.Stat(gray)
                    mean_val = float(stat.mean[0])
                    brightness_scores.append(mean_val)
                    # edge energy as blur proxy
                    edges = gray.filter(ImageFilter.FIND_EDGES)
                    edges_stat = ImageStat.Stat(edges)
                    edge_variances.append(edges_stat.var[0])
            except Exception as e:
                pass

        print(f"Sample image resolutions: {dict(sample_sizes)}")
        if brightness_scores:
            dark_imgs = sum(1 for b in brightness_scores if b < 55)
            bright_imgs = sum(1 for b in brightness_scores if b > 175)
            normal_imgs = len(brightness_scores) - dark_imgs - bright_imgs
            print(f"Sample brightness analysis ({len(brightness_scores)} images):")
            print(f"  Dark / Low Light (mean < 55): {dark_imgs} ({dark_imgs/len(brightness_scores)*100:.1f}%)")
            print(f"  Normal lighting (55-175): {normal_imgs} ({normal_imgs/len(brightness_scores)*100:.1f}%)")
            print(f"  High brightness (mean > 175): {bright_imgs} ({bright_imgs/len(brightness_scores)*100:.1f}%)")

        if edge_variances:
            low_edge = sum(1 for ev in edge_variances if ev < 150)
            med_edge = sum(1 for ev in edge_variances if 150 <= ev <= 600)
            sharp_edge = sum(1 for ev in edge_variances if ev > 600)
            print(f"Sample sharpness / blur analysis ({len(edge_variances)} images):")
            print(f"  Blurry / Smooth (low high-frequency variance < 150): {low_edge} ({low_edge/len(edge_variances)*100:.1f}%)")
            print(f"  Medium sharpness (150-600): {med_edge} ({med_edge/len(edge_variances)*100:.1f}%)")
            print(f"  Sharp edges (> 600): {sharp_edge} ({sharp_edge/len(edge_variances)*100:.1f}%)")

        print("\n=== FINAL DATASET STATISTICS SUMMARY ===")
        print(json.dumps(stats, indent=2))

        # Save summary to json
        out_summary = {
            'archive': zip_path,
            'compressed_size_gb': total_compressed / (1024**3),
            'uncompressed_size_gb': total_uncompressed / (1024**3),
            'stats': stats,
            'image_resolutions': {f"{k[0]}x{k[1]}": v for k, v in sample_sizes.items()},
            'sample_quality': {
                'sampled_count': len(brightness_scores),
                'dark_pct': (dark_imgs/len(brightness_scores)*100) if brightness_scores else 0,
                'blurry_pct': (low_edge/len(edge_variances)*100) if edge_variances else 0
            },
            'leakage': {
                'train_val_overlap': len(leak_train_val),
                'train_test_overlap': len(leak_train_test),
                'val_test_overlap': len(leak_val_test),
                'train_bases': len(train_bases),
                'val_bases': len(val_bases),
                'test_bases': len(test_bases)
            }
        }
        with open('reports/dataset_statistics/cctv_persons_analysis.json', 'w', encoding='utf-8') as f:
            json.dump(out_summary, f, indent=2, ensure_ascii=False)
        print("\nSaved analysis to reports/dataset_statistics/cctv_persons_analysis.json")

if __name__ == '__main__':
    main()
