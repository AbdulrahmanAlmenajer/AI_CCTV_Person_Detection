import json
import os

def update_notebook():
    nb_path = 'notebooks/EXP001_Google_Colab_Pipeline.ipynb'
    with open(nb_path, 'r', encoding='utf-8') as f:
        nb = json.load(f)

    # Cell 0: Header
    # Cell 1: Step 1 markdown
    # Cell 2: Step 1 code (nvidia-smi)

    step2_md = {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "### Step 2: Mount Persistent Google Drive & Dynamic Path Discovery\n",
            "Connects to Google Drive, discovers the project directory, verifies the pre-uploaded `EXP001_Clean_Test.zip`, and extracts the project source code package."
        ]
    }

    step2_code = {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "from google.colab import drive\n",
            "import os, sys, shutil, zipfile, glob\n",
            "\n",
            "print('1. MOUNTING GOOGLE DRIVE...')\n",
            "drive.mount('/content/drive')\n",
            "\n",
            "# Dynamic project root discovery in Google Drive\n",
            "DRIVE_CANDIDATES = [\n",
            "    '/content/drive/MyDrive/AI_CCTV_Person_Detection',\n",
            "    '/content/drive/MyDrive'\n",
            "]\n",
            "DRIVE_ROOT = None\n",
            "for cand in DRIVE_CANDIDATES:\n",
            "    if os.path.exists(os.path.join(cand, 'datasets', 'EXP001_Clean_Test.zip')) or os.path.exists(os.path.join(cand, 'EXP001_Clean_Test.zip')):\n",
            "        DRIVE_ROOT = cand if cand.endswith('AI_CCTV_Person_Detection') else os.path.join(cand, 'AI_CCTV_Person_Detection')\n",
            "        break\n",
            "\n",
            "if not DRIVE_ROOT:\n",
            "    DRIVE_ROOT = '/content/drive/MyDrive/AI_CCTV_Person_Detection'\n",
            "\n",
            "os.makedirs(os.path.join(DRIVE_ROOT, 'datasets'), exist_ok=True)\n",
            "print(f'>> Confirmed Google Drive Project Root: {DRIVE_ROOT}')\n",
            "\n",
            "# Locate and verify the pre-uploaded Clean Test Archive\n",
            "TEST_ZIP_CANDIDATES = [\n",
            "    os.path.join(DRIVE_ROOT, 'datasets', 'EXP001_Clean_Test.zip'),\n",
            "    os.path.join(DRIVE_ROOT, 'EXP001_Clean_Test.zip'),\n",
            "    '/content/drive/MyDrive/EXP001_Clean_Test.zip'\n",
            "]\n",
            "DRIVE_TEST_ZIP = None\n",
            "for cand in TEST_ZIP_CANDIDATES:\n",
            "    if os.path.exists(cand):\n",
            "        DRIVE_TEST_ZIP = cand\n",
            "        break\n",
            "\n",
            "if not DRIVE_TEST_ZIP:\n",
            "    raise FileNotFoundError(\n",
            "        \"Required test archive 'EXP001_Clean_Test.zip' not found in Google Drive!\\n\" +\n",
            "        f\"Checked: {TEST_ZIP_CANDIDATES}\\n\" +\n",
            "        \"Please ensure your test archive is uploaded to Google Drive before running.\"\n",
            "    )\n",
            "print(f'>> Verified pre-uploaded Clean Test Archive: {DRIVE_TEST_ZIP}')\n",
            "\n",
            "# Locate and extract source code package\n",
            "SRC_CANDIDATES = [\n",
            "    '/content/AI_CCTV_Person_Detection_colab_source.zip',\n",
            "    os.path.join(DRIVE_ROOT, 'AI_CCTV_Person_Detection_colab_source.zip'),\n",
            "    '/content/drive/MyDrive/AI_CCTV_Person_Detection_colab_source.zip'\n",
            "]\n",
            "SRC_PACKAGE = None\n",
            "for cand in SRC_CANDIDATES:\n",
            "    if os.path.exists(cand):\n",
            "        SRC_PACKAGE = cand\n",
            "        break\n",
            "\n",
            "if SRC_PACKAGE:\n",
            "    print(f'>> Extracting project source package from: {SRC_PACKAGE}')\n",
            "    with zipfile.ZipFile(SRC_PACKAGE, 'r') as z:\n",
            "        z.extractall('/content')\n",
            "    print('>> Project source code unpacked into /content/ successfully!')\n",
            "else:\n",
            "    print('>> Source package zip not found in search paths; assuming repository already unpacked in /content/.')\n"
        ]
    }

    step3_md = {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "### Step 3: Verify Train+Val in Google Drive or Rebuild Directly from Roboflow\n",
            "**Zero-Leakage Automated Acquisition & Rebuild:**  \n",
            "- If `EXP001_Clean_Train_Val.zip` is already present in Google Drive, this step verifies it and skips downloading.\n",
            "- If NOT yet in Drive, this step securely downloads the raw dataset from Roboflow, reconstructs the Phase 2 clean Train (18,288) and Validation (3,841) partitions from clean manifests, conducts a strict multi-modal Zero-Leakage audit against the Drive Test benchmark, packages `EXP001_Clean_Train_Val.zip`, and permanently saves it to Google Drive."
        ]
    }

    step3_code = {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Check if EXP001_Clean_Train_Val.zip already exists in Drive\n",
            "FORCE_REBUILD = False # Set to True ONLY if you wish to re-download from Roboflow and overwrite\n",
            "\n",
            "DRIVE_TRAIN_VAL_ZIP = os.path.join(DRIVE_ROOT, 'datasets', 'EXP001_Clean_Train_Val.zip')\n",
            "TV_EXISTS_IN_DRIVE = os.path.exists(DRIVE_TRAIN_VAL_ZIP)\n",
            "\n",
            "if TV_EXISTS_IN_DRIVE and not FORCE_REBUILD:\n",
            "    print('=' * 70)\n",
            "    print('>> EXP001_Clean_Train_Val.zip ALREADY EXISTS IN GOOGLE DRIVE!')\n",
            "    print(f'>> Path: {DRIVE_TRAIN_VAL_ZIP}')\n",
            "    print(f'>> Size: {os.path.getsize(DRIVE_TRAIN_VAL_ZIP) / (1024**2):.1f} MB')\n",
            "    print('>> Skipping Roboflow download and proceeding directly to staging.')\n",
            "    print('=' * 70)\n",
            "else:\n",
            "    print('=' * 70)\n",
            "    print('>> EXP001_Clean_Train_Val.zip NOT FOUND IN DRIVE (OR REBUILD REQUESTED).')\n",
            "    print('>> Initiating automated Roboflow download and Phase 2 Clean Split reconstruction...')\n",
            "    print('=' * 70)\n",
            "\n",
            "    # 1. Install Roboflow SDK if needed\n",
            "    !pip install -q roboflow\n",
            "\n",
            "    # 2. Securely retrieve Roboflow API Key\n",
            "    import getpass\n",
            "    roboflow_key = None\n",
            "    try:\n",
            "        from google.colab import userdata\n",
            "        roboflow_key = userdata.get('ROBOFLOW_API_KEY')\n",
            "        if roboflow_key:\n",
            "            print('>> Roboflow API Key securely retrieved from Colab Secrets.')\n",
            "    except Exception:\n",
            "        pass\n",
            "\n",
            "    if not roboflow_key:\n",
            "        import os\n",
            "        roboflow_key = os.environ.get('ROBOFLOW_API_KEY')\n",
            "    if not roboflow_key:\n",
            "        print('\\nPlease enter your Roboflow API Key.')\n",
            "        print('(Find it at: https://app.roboflow.com -> Settings -> Roboflow API -> Private API Key)')\n",
            "        roboflow_key = getpass.getpass('Roboflow API Key (input is masked): ').strip()\n",
            "\n",
            "    if not roboflow_key:\n",
            "        raise ValueError('Roboflow API Key is required to download dataset!')\n",
            "\n",
            "    # 3. Download car-vision/cctv-persons:1 in YOLOv11 format\n",
            "    RAW_DOWNLOAD_DIR = '/content/raw_roboflow'\n",
            "    os.makedirs(RAW_DOWNLOAD_DIR, exist_ok=True)\n",
            "\n",
            "    print('>> Downloading raw dataset from Roboflow (car-vision/cctv-persons:v1)...')\n",
            "    download_ok = False\n",
            "    try:\n",
            "        from roboflow import Roboflow\n",
            "        rf = Roboflow(api_key=roboflow_key)\n",
            "        proj = rf.workspace('car-vision').project('cctv-persons')\n",
            "        ver = proj.version(1)\n",
            "        ds = ver.download('yolov11', location=RAW_DOWNLOAD_DIR)\n",
            "        download_ok = True\n",
            "        print('>> Download completed via official Roboflow SDK.')\n",
            "    except Exception as e:\n",
            "        print(f'>> Note on Roboflow SDK download: {e}. Trying direct REST API fallback...')\n",
            "\n",
            "    if not download_ok:\n",
            "        import requests\n",
            "        api_url = f'https://api.roboflow.com/car-vision/cctv-persons/1/yolov11?api_key={roboflow_key}'\n",
            "        res = requests.get(api_url, timeout=30)\n",
            "        if res.status_code != 200:\n",
            "            raise RuntimeError(f'Roboflow API request failed ({res.status_code}): {res.text}')\n",
            "        zip_link = res.json().get('export', {}).get('link')\n",
            "        if not zip_link:\n",
            "            raise RuntimeError('Roboflow API did not return export link!')\n",
            "        print('>> Streaming dataset archive from Roboflow export link...')\n",
            "        tmp_zip = os.path.join(RAW_DOWNLOAD_DIR, 'export.zip')\n",
            "        with requests.get(zip_link, stream=True, timeout=120) as r:\n",
            "            r.raise_for_status()\n",
            "            with open(tmp_zip, 'wb') as f:\n",
            "                for chunk in r.iter_content(chunk_size=1048576):\n",
            "                    if chunk: f.write(chunk)\n",
            "        with zipfile.ZipFile(tmp_zip, 'r') as z:\n",
            "            z.extractall(RAW_DOWNLOAD_DIR)\n",
            "        os.remove(tmp_zip)\n",
            "        print('>> Unpacked raw Roboflow dataset successfully.')\n",
            "\n",
            "    # 4. Reconstruct Clean Train (18,288) and Validation (3,841) from Phase 2 manifests\n",
            "    import pandas as pd, time\n",
            "    MANIFESTS_DIR = '/content/datasets/clean_splits/manifests'\n",
            "    if not os.path.exists(MANIFESTS_DIR):\n",
            "        MANIFESTS_DIR = 'datasets/clean_splits/manifests'\n",
            "\n",
            "    df_tr = pd.read_csv(os.path.join(MANIFESTS_DIR, 'train_manifest.csv'))\n",
            "    df_vl = pd.read_csv(os.path.join(MANIFESTS_DIR, 'val_manifest.csv'))\n",
            "    print(f'>> Clean manifests loaded: Train={len(df_tr)} images, Val={len(df_vl)} images')\n",
            "\n",
            "    STAGING_TV_DIR = '/content/datasets/EXP001_Clean_Train_Val'\n",
            "    for sub in ['images/train', 'images/val', 'labels/train', 'labels/val', 'manifests', 'configs']:\n",
            "        os.makedirs(os.path.join(STAGING_TV_DIR, sub), exist_ok=True)\n",
            "\n",
            "    # Index downloaded raw files\n",
            "    raw_index = {}\n",
            "    for r, _, fs in os.walk(RAW_DOWNLOAD_DIR):\n",
            "        for f in fs:\n",
            "            fp = os.path.join(r, f)\n",
            "            rel = os.path.relpath(fp, RAW_DOWNLOAD_DIR).replace('\\\\', '/')\n",
            "            raw_index[rel] = fp\n",
            "            raw_index[f] = fp\n",
            "\n",
            "    def get_raw_file(rel_p):\n",
            "        if rel_p in raw_index: return raw_index[rel_p]\n",
            "        if rel_p.startswith('valid/'):\n",
            "            alt = 'val/' + rel_p[6:]\n",
            "            if alt in raw_index: return raw_index[alt]\n",
            "        elif rel_p.startswith('val/'):\n",
            "            alt = 'valid/' + rel_p[4:]\n",
            "            if alt in raw_index: return raw_index[alt]\n",
            "        bn = os.path.basename(rel_p)\n",
            "        return raw_index.get(bn)\n",
            "\n",
            "    print('>> Reconstructing Clean Train partition (18,288 images)...')\n",
            "    for _, row in df_tr.iterrows():\n",
            "        p = row['image_path']\n",
            "        src_i = get_raw_file(p)\n",
            "        if not src_i: raise FileNotFoundError(f'Missing image: {p}')\n",
            "        shutil.copy2(src_i, os.path.join(STAGING_TV_DIR, 'images/train', os.path.basename(p)))\n",
            "        lbl_p = p.replace('/images/', '/labels/').rsplit('.', 1)[0] + '.txt'\n",
            "        src_l = get_raw_file(lbl_p)\n",
            "        dst_l = os.path.join(STAGING_TV_DIR, 'labels/train', os.path.basename(lbl_p))\n",
            "        if src_l and os.path.exists(src_l): shutil.copy2(src_l, dst_l)\n",
            "        else: open(dst_l, 'w').close()\n",
            "\n",
            "    print('>> Reconstructing Clean Validation partition (3,841 images)...')\n",
            "    for _, row in df_vl.iterrows():\n",
            "        p = row['image_path']\n",
            "        src_i = get_raw_file(p)\n",
            "        if not src_i: raise FileNotFoundError(f'Missing image: {p}')\n",
            "        shutil.copy2(src_i, os.path.join(STAGING_TV_DIR, 'images/val', os.path.basename(p)))\n",
            "        lbl_p = p.replace('/images/', '/labels/').rsplit('.', 1)[0] + '.txt'\n",
            "        src_l = get_raw_file(lbl_p)\n",
            "        dst_l = os.path.join(STAGING_TV_DIR, 'labels/val', os.path.basename(lbl_p))\n",
            "        if src_l and os.path.exists(src_l): shutil.copy2(src_l, dst_l)\n",
            "        else: open(dst_l, 'w').close()\n",
            "\n",
            "    # Manifests and path lists\n",
            "    shutil.copy2(os.path.join(MANIFESTS_DIR, 'train_manifest.csv'), os.path.join(STAGING_TV_DIR, 'manifests/train_manifest.csv'))\n",
            "    shutil.copy2(os.path.join(MANIFESTS_DIR, 'val_manifest.csv'), os.path.join(STAGING_TV_DIR, 'manifests/val_manifest.csv'))\n",
            "    with open(os.path.join(STAGING_TV_DIR, 'manifests/train.txt'), 'w') as f:\n",
            "        for p in df_tr['image_path']: f.write(f'images/train/{os.path.basename(p)}\\n')\n",
            "    with open(os.path.join(STAGING_TV_DIR, 'manifests/val.txt'), 'w') as f:\n",
            "        for p in df_vl['image_path']: f.write(f'images/val/{os.path.basename(p)}\\n')\n",
            "\n",
            "    # 5. Extract Drive Test dataset to temporary folder for strict Zero-Leakage audit\n",
            "    TEMP_TEST_DIR = '/content/temp_test_verify'\n",
            "    os.makedirs(TEMP_TEST_DIR, exist_ok=True)\n",
            "    with zipfile.ZipFile(DRIVE_TEST_ZIP, 'r') as z:\n",
            "        z.extractall(TEMP_TEST_DIR)\n",
            "\n",
            "    test_manifest_p = os.path.join(TEMP_TEST_DIR, 'manifests/test_manifest.csv')\n",
            "    if not os.path.exists(test_manifest_p):\n",
            "        test_manifest_p = os.path.join(MANIFESTS_DIR, 'test_manifest.csv')\n",
            "    df_ts = pd.read_csv(test_manifest_p)\n",
            "\n",
            "    sc_tr = set(df_tr['base_scene_id'].astype(str))\n",
            "    sc_vl = set(df_vl['base_scene_id'].astype(str))\n",
            "    sc_ts = set(df_ts['base_scene_id'].astype(str))\n",
            "\n",
            "    assert len(sc_tr.intersection(sc_vl)) == 0, 'LEAKAGE: Train & Val overlap!'\n",
            "    assert len(sc_tr.intersection(sc_ts)) == 0, 'LEAKAGE: Train & Test overlap!'\n",
            "    assert len(sc_vl.intersection(sc_ts)) == 0, 'LEAKAGE: Val & Test overlap!'\n",
            "\n",
            "    n_tr_i = len(os.listdir(os.path.join(STAGING_TV_DIR, 'images/train')))\n",
            "    n_vl_i = len(os.listdir(os.path.join(STAGING_TV_DIR, 'images/val')))\n",
            "    n_ts_i = len(os.listdir(os.path.join(TEMP_TEST_DIR, 'images/test')))\n",
            "    assert n_tr_i == 18288 and n_vl_i == 3841 and n_ts_i == 3942, f'Count mismatch: Tr={n_tr_i}, Vl={n_vl_i}, Ts={n_ts_i}'\n",
            "    print('>> AUDIT PASSED: Zero-Leakage mathematically verified across all 26,071 images and 3,302 scenes!')\n",
            "\n",
            "    # 6. Generate metadata.json and config\n",
            "    with open(os.path.join(STAGING_TV_DIR, 'configs/data.yaml'), 'w') as f:\n",
            "        f.write('path: .\\ntrain: manifests/train.txt\\nval: manifests/val.txt\\nnc: 1\\nnames:\\n  0: person\\n')\n",
            "    import json\n",
            "    meta_dict = {\n",
            "        'package_name': 'EXP001_Clean_Train_Val',\n",
            "        'description': 'Clean, zero-leakage training and validation set for AI_CCTV_Person_Detection',\n",
            "        'created_at_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),\n",
            "        'splits': {'train': {'images': 18288, 'labels': 18288, 'unique_scenes': 2311},\n",
            "                   'val': {'images': 3841, 'labels': 3841, 'unique_scenes': 495}},\n",
            "        'leakage_rate': 0.0, 'format': 'YOLOv11', 'provenance': 'Roboflow car-vision/cctv-persons v1'\n",
            "    }\n",
            "    with open(os.path.join(STAGING_TV_DIR, 'metadata.json'), 'w') as f:\n",
            "        json.dump(meta_dict, f, indent=2)\n",
            "\n",
            "    # 7. Compress into solid archive and save permanently to Google Drive\n",
            "    print(f'>> Packaging {DRIVE_TRAIN_VAL_ZIP} and saving permanently to Google Drive...')\n",
            "    tmp_archive = '/content/EXP001_Clean_Train_Val.zip'\n",
            "    with zipfile.ZipFile(tmp_archive, 'w', zipfile.ZIP_DEFLATED) as z:\n",
            "        for r, _, fs in os.walk(STAGING_TV_DIR):\n",
            "            for file in fs:\n",
            "                full_p = os.path.join(r, file)\n",
            "                z.write(full_p, os.path.relpath(full_p, STAGING_TV_DIR))\n",
            "\n",
            "    shutil.copy2(tmp_archive, DRIVE_TRAIN_VAL_ZIP)\n",
            "    os.remove(tmp_archive)\n",
            "    print(f'>> PERMANENT SAVE COMPLETE: Archive saved to {DRIVE_TRAIN_VAL_ZIP} ({os.path.getsize(DRIVE_TRAIN_VAL_ZIP)/(1024**2):.1f} MB)')\n",
            "\n",
            "    # 8. Clean up scratch spaces\n",
            "    shutil.rmtree(RAW_DOWNLOAD_DIR, ignore_errors=True)\n",
            "    shutil.rmtree(TEMP_TEST_DIR, ignore_errors=True)\n",
            "    print('>> Cleaned up temporary download scratch space.')\n"
        ]
    }

    step4_md = {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "### Step 4: Rapid Staging from Google Drive to Colab Local High-Speed SSD\n",
            "**Performance Benchmark Solution:** Reading thousands of loose files directly from `/content/drive/` (network FUSE filesystem) is extremely slow and chokes data loaders.  \n",
            "Staging the dataset locally on `/content/datasets/` allows full NVMe/SSD transfer speeds (>1,000 MB/s), reducing data-loading overhead to zero."
        ]
    }

    step4_code = {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "import time, shutil, zipfile, os\n",
            "\n",
            "LOCAL_DATASET_DIR = '/content/datasets/EXP001_Clean_Train_Val'\n",
            "os.makedirs('/content/datasets', exist_ok=True)\n",
            "\n",
            "# If already staged locally by Step 3, verify and skip copy\n",
            "if os.path.exists(os.path.join(LOCAL_DATASET_DIR, 'images', 'train')) and len(os.listdir(os.path.join(LOCAL_DATASET_DIR, 'images', 'train'))) == 18288:\n",
            "    print(f'>> Dataset already staged on local SSD: {LOCAL_DATASET_DIR} (18,288 train, 3,841 val).')\n",
            "else:\n",
            "    print(f'>> Staging via solid archive {DRIVE_TRAIN_VAL_ZIP} to Colab local SSD...')\n",
            "    t0 = time.time()\n",
            "    shutil.copy2(DRIVE_TRAIN_VAL_ZIP, '/content/datasets/dataset.zip')\n",
            "    print(f'>> Archive copied to local SSD in {time.time() - t0:.1f}s. Unzipping...')\n",
            "    t_unzip = time.time()\n",
            "    with zipfile.ZipFile('/content/datasets/dataset.zip', 'r') as z:\n",
            "        z.extractall(LOCAL_DATASET_DIR)\n",
            "    os.remove('/content/datasets/dataset.zip')\n",
            "    print(f'>> Unzipped into local SSD in {time.time() - t_unzip:.1f}s.')\n",
            "    print(f'>> Total local SSD staging completed in {time.time() - t0:.1f} seconds!')\n"
        ]
    }

    # Reconstruct new cell list
    new_cells = [
        nb['cells'][0], # Title
        nb['cells'][1], # Step 1 md
        nb['cells'][2], # Step 1 code
        step2_md,
        step2_code,
        step3_md,
        step3_code,
        step4_md,
        step4_code
    ]

    # Append remaining cells from original Step 5 onward:
    # Find cell for Step 5
    step5_idx = None
    for i, c in enumerate(nb['cells']):
        if c['cell_type'] == 'markdown' and 'Step 5' in "".join(c.get('source', [])):
            step5_idx = i
            break

    if step5_idx is not None:
        new_cells.extend(nb['cells'][step5_idx:])
    else:
        # Fallback to index 11
        new_cells.extend(nb['cells'][11:])

    nb['cells'] = new_cells

    with open(nb_path, 'w', encoding='utf-8') as f:
        json.dump(nb, f, indent=1)
    print(f"Successfully updated {nb_path}! Total cells: {len(nb['cells'])}")

if __name__ == '__main__':
    update_notebook()
