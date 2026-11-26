import os
import sys

# Prevent scripts/inspect.py from shadowing standard library 'inspect'
current_script_dir = os.path.dirname(os.path.abspath(__file__))
if sys.path and os.path.abspath(sys.path[0]) == current_script_dir:
    sys.path.pop(0)

import time
import zipfile
import shutil
import json
import psutil
import pandas as pd
from ultralytics import YOLO

def main():
    print("=" * 70)
    print("STEP 4: CONTROLLED CPU TRAINING BENCHMARK (NOT A REAL EXPERIMENT)")
    print("=" * 70)

    # 1. Prepare temporary benchmark subset on disk
    bench_dir = os.path.abspath('datasets/benchmark_tmp')
    if os.path.exists(bench_dir):
        shutil.rmtree(bench_dir)
    os.makedirs(os.path.join(bench_dir, 'images', 'train'), exist_ok=True)
    os.makedirs(os.path.join(bench_dir, 'images', 'val'), exist_ok=True)
    os.makedirs(os.path.join(bench_dir, 'labels', 'train'), exist_ok=True)
    os.makedirs(os.path.join(bench_dir, 'labels', 'val'), exist_ok=True)

    zip_path = 'CCTV persons.v1i.yolov11.zip'
    train_manifest = 'datasets/clean_splits/manifests/train_manifest.csv'
    val_manifest = 'datasets/clean_splits/manifests/val_manifest.csv'

    df_train = pd.read_csv(train_manifest)
    df_val = pd.read_csv(val_manifest)

    # Select 20 train images (10 batches of size 2) and 6 val images
    sample_train = df_train.head(20)['image_path'].tolist()
    sample_val = df_val.head(6)['image_path'].tolist()

    print(f"Extracting sample subset for benchmark: {len(sample_train)} train, {len(sample_val)} val...")
    with zipfile.ZipFile(zip_path, 'r') as z:
        for p in sample_train:
            fn = os.path.basename(p)
            # image
            img_data = z.read(p)
            with open(os.path.join(bench_dir, 'images', 'train', fn), 'wb') as f:
                f.write(img_data)
            # label
            lbl_p = p.replace('/images/', '/labels/')
            lbl_p = os.path.splitext(lbl_p)[0] + '.txt'
            lbl_fn = os.path.basename(lbl_p)
            try:
                lbl_data = z.read(lbl_p)
                with open(os.path.join(bench_dir, 'labels', 'train', lbl_fn), 'wb') as f:
                    f.write(lbl_data)
            except KeyError:
                open(os.path.join(bench_dir, 'labels', 'train', lbl_fn), 'w').close()

        for p in sample_val:
            fn = os.path.basename(p)
            img_data = z.read(p)
            with open(os.path.join(bench_dir, 'images', 'val', fn), 'wb') as f:
                f.write(img_data)
            lbl_p = p.replace('/images/', '/labels/')
            lbl_p = os.path.splitext(lbl_p)[0] + '.txt'
            lbl_fn = os.path.basename(lbl_p)
            try:
                lbl_data = z.read(lbl_p)
                with open(os.path.join(bench_dir, 'labels', 'val', lbl_fn), 'wb') as f:
                    f.write(lbl_data)
            except KeyError:
                open(os.path.join(bench_dir, 'labels', 'val', lbl_fn), 'w').close()

    # 2. Write temporary benchmark data.yaml
    bench_yaml = os.path.join(bench_dir, 'data_benchmark.yaml')
    with open(bench_yaml, 'w', encoding='utf-8') as f:
        f.write(f"""path: {bench_dir.replace('\\\\', '/')}
train: images/train
val: images/val
test: images/val
nc: 1
names:
  0: person
""")

    print(f"Created temporary benchmark YAML at: {bench_yaml}")

    # 3. Hardware baseline before benchmark
    proc = psutil.Process()
    mem_before = psutil.virtual_memory()
    proc_mem_before = proc.memory_info().rss / (1024**2)

    # Check temperature if supported
    temp_info = "Not exposed by OS WMI"
    try:
        temps = psutil.sensors_temperatures()
        if temps:
            temp_info = str(temps)
    except Exception:
        pass

    print(f"Initial Memory: System Used = {mem_before.used / (1024**3):.2f} GB ({mem_before.percent}%), Process RSS = {proc_mem_before:.1f} MB")
    print(f"Hardware Sensors / Temp: {temp_info}")

    # 4. Load YOLO11n Model
    print("\nLoading official YOLO11n weights for benchmark...")
    model = YOLO('yolo11n.pt')

    # 5. Execute 1 Benchmark Epoch (NOT A REAL EXPERIMENT)
    print("\nExecuting controlled training benchmark: batch=2, imgsz=640, device=cpu, workers=0...")
    start_time = time.time()
    psutil.cpu_percent(interval=None) # reset cpu utilization tracker

    try:
        results = model.train(
            data=bench_yaml,
            epochs=1,
            batch=2,
            imgsz=640,
            device='cpu',
            workers=0,
            project='runs/benchmarks',
            name='NOT_A_REAL_EXPERIMENT_cpu_benchmark',
            exist_ok=True,
            verbose=False,
            plots=False,
            val=False, # benchmark training loop throughput
            save=False
        )
    except Exception as e:
        print(f"Benchmark error during execution: {e}")
        return

    elapsed_time = time.time() - start_time
    cpu_util = psutil.cpu_percent(interval=None)
    mem_after = psutil.virtual_memory()
    proc_mem_after = proc.memory_info().rss / (1024**2)

    num_samples = len(sample_train) # 20 images
    num_batches = num_samples / 2 # 10 batches
    time_per_batch = elapsed_time / num_batches
    img_per_sec = num_samples / elapsed_time

    # 6. Extrapolate for Full Clean Dataset (18,288 images)
    full_train_images = 18288
    full_train_batches = full_train_images / 2 # 9,144 batches
    est_sec_per_epoch = full_train_batches * time_per_batch
    est_hours_per_epoch = est_sec_per_epoch / 3600.0
    est_hours_10_epochs = est_hours_per_epoch * 10
    est_hours_50_epochs = est_hours_per_epoch * 50

    print("\n" + "=" * 70)
    print("BENCHMARK MEASUREMENT RESULTS (NOT A REAL EXPERIMENT)")
    print("=" * 70)
    print(f"Benchmark samples processed: {num_samples} images ({num_batches:.0f} batches)")
    print(f"Total benchmark elapsed time: {elapsed_time:.2f} seconds")
    print(f"Measured time per batch (batch=2, 640x640): {time_per_batch:.3f} seconds/batch")
    print(f"Measured throughput: {img_per_sec:.2f} images/second")
    print(f"CPU Utilization: {cpu_util:.1f}%")
    print(f"Process RAM RSS: {proc_mem_after:.1f} MB (Delta: +{proc_mem_after - proc_mem_before:.1f} MB)")
    print(f"System RAM: {mem_after.used / (1024**3):.2f} GB used ({mem_after.percent}%)")

    print("\n" + "=" * 70)
    print("ESTIMATED TRAINING DURATION FOR EXP-001 ON CPU (18,288 IMAGES)")
    print("=" * 70)
    print(f"Single Epoch (1 epoch):   {est_hours_per_epoch:.2f} hours ({est_sec_per_epoch/60:.1f} minutes)")
    print(f"10 Epochs:                {est_hours_10_epochs:.2f} hours ({est_hours_10_epochs/24:.2f} days)")
    print(f"Full Baseline (50 epochs): {est_hours_50_epochs:.2f} hours ({est_hours_50_epochs/24:.2f} days)")

    # 7. Save Benchmark Results
    bench_summary = {
        'hardware': {
            'cpu': 'Intel(R) Core(TM) i5-6200U CPU @ 2.30GHz',
            'cores': 2,
            'threads': 4,
            'ram_gb': 15.87,
            'available_ram_gb': mem_after.available / (1024**3)
        },
        'benchmark_settings': {
            'model': 'YOLO11n (yolo11n.pt)',
            'imgsz': 640,
            'batch_size': 2,
            'device': 'cpu',
            'workers': 0,
            'benchmark_samples': num_samples
        },
        'measurements': {
            'time_per_batch_sec': time_per_batch,
            'images_per_sec': img_per_sec,
            'cpu_utilization_pct': cpu_util,
            'process_ram_mb': proc_mem_after,
            'system_ram_gb': mem_after.used / (1024**3),
            'temperature_sensor': temp_info
        },
        'duration_projections': {
            'epoch_1_hours': est_hours_per_epoch,
            'epochs_10_hours': est_hours_10_epochs,
            'epochs_50_hours': est_hours_50_epochs,
            'epochs_50_days': est_hours_50_epochs / 24.0
        }
    }

    os.makedirs('reports/dataset_statistics', exist_ok=True)
    with open('reports/dataset_statistics/cpu_benchmark_results.json', 'w', encoding='utf-8') as f:
        json.dump(bench_summary, f, indent=2, ensure_ascii=False)

    print("\nSaved benchmark results to reports/dataset_statistics/cpu_benchmark_results.json")

    # Clean up benchmark images to save disk space
    if os.path.exists(bench_dir):
        shutil.rmtree(bench_dir)
        print("Cleaned up temporary benchmark images.")

if __name__ == '__main__':
    main()
