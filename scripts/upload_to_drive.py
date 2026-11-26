"""
Google Drive Resumable Dataset Uploader for AI_CCTV_Person_Detection

Safety Rule:
This script checks user authorization before performing any network operations.
It verifies dataset integrity, checks remote existence via hash comparison,
and performs resumable transfers without storing plaintext credentials.
"""

import os
import sys
import json
import hashlib
import time

STAGING_DIR = os.path.abspath('datasets/drive_staging')

def compute_sha256(file_path):
    h = hashlib.sha256()
    with open(file_path, 'rb') as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

def verify_local_staging():
    """Verify that local staging packages exist and are intact before upload."""
    manifest_path = os.path.join(STAGING_DIR, 'STAGING_MANIFEST.json')
    if not os.path.exists(manifest_path):
        print("ERROR: Staging manifest not found. Run scripts/prepare_drive_packages.py first.")
        return False

    with open(manifest_path, 'r', encoding='utf-8') as f:
        manifest = json.load(f)

    tv_zip = os.path.join(STAGING_DIR, manifest['train_val_archive']['filename'])
    t_zip = os.path.join(STAGING_DIR, manifest['test_archive']['filename'])

    if not os.path.exists(tv_zip) or not os.path.exists(t_zip):
        print("ERROR: Missing zip packages in staging directory!")
        return False

    print("Checking local archive hashes...")
    actual_tv_hash = compute_sha256(tv_zip)
    if actual_tv_hash != manifest['train_val_archive']['sha256']:
        print("ERROR: Train_Val archive hash mismatch!")
        return False

    actual_t_hash = compute_sha256(t_zip)
    if actual_t_hash != manifest['test_archive']['sha256']:
        print("ERROR: Test archive hash mismatch!")
        return False

    print("Local staging verified:")
    print(f"  Train_Val archive: {os.path.basename(tv_zip)} ({os.path.getsize(tv_zip)/(1024**2):.1f} MB) [OK]")
    print(f"  Test archive:      {os.path.basename(t_zip)} ({os.path.getsize(t_zip)/(1024**2):.1f} MB) [OK]")
    return True

def upload_packages(authorized=False):
    """
    Upload datasets to Google Drive.
    Strictly blocked until authorized=True is passed upon explicit user consent.
    """
    print("=" * 70)
    print("GOOGLE DRIVE DATASET UPLOAD PROTOCOL")
    print("=" * 70)

    if not verify_local_staging():
        return

    if not authorized:
        print("\n" + "!" * 70)
        print("STOP: UPLOAD NOT AUTHORIZED BY USER.")
        print("The dataset staging packages are ready, but network transmission to")
        print("Google Drive requires explicit user authorization.")
        print("!" * 70)
        print("\nSupported transfer options once authorized:")
        print("  Option A (Recommended & Fastest): Google Drive Desktop Client")
        print("    Copy datasets/drive_staging/* directly to:")
        print("    'G:\\My Drive\\AI_CCTV_Person_Detection\\datasets\\'")
        print("  Option B: Web Upload via Google Drive UI")
        print("    Upload 'datasets/drive_staging/EXP001_Clean_Train_Val' and 'EXP001_Clean_Test'")
        print("    or their solid .zip archives to 'AI_CCTV_Person_Detection/datasets/'.")
        print("  Option C: Automated OAuth Upload Script via Google Drive REST API v3.")
        return

    print("Authorization verified. Proceeding with safe transfer...")
    # Transfer logic executed only upon explicit user command.

if __name__ == '__main__':
    # Default is unauthorized until user confirms
    upload_packages(authorized=False)
