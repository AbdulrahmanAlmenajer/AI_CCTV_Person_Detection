import os
import sys
import unittest
import zipfile
import pandas as pd
from PIL import Image

# Prevent scripts/inspect.py from shadowing standard library 'inspect'
current_script_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_script_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from scripts.rebuild_roboflow_dataset import (
    parse_base_id, compute_dhash, compute_sha256
)

class TestRebuildPipeline(unittest.TestCase):
    def test_parse_base_id(self):
        """Verify that Roboflow filename transforms are stripped correctly."""
        self.assertEqual(parse_base_id("img9703249975_jpg.rf.22985bc8d49e13e0f80b25767b95bb5f.jpg"), "img9703249975")
        self.assertEqual(parse_base_id("00359_jpg.rf.0ce82040dc956ee7059368d427f65394.jpg"), "00359")
        self.assertEqual(parse_base_id("sample_scene.rf.abcdef12345.png"), "sample_scene")
        self.assertEqual(parse_base_id("normal_image.jpg"), "normal_image")

    def test_manifests_scene_independence(self):
        """Assert mathematically zero scene overlap between Train, Val, and Test manifests."""
        df_tr = pd.read_csv("datasets/clean_splits/manifests/train_manifest.csv")
        df_vl = pd.read_csv("datasets/clean_splits/manifests/val_manifest.csv")
        df_ts = pd.read_csv("datasets/clean_splits/manifests/test_manifest.csv")

        sc_tr = set(df_tr['base_scene_id'].astype(str))
        sc_vl = set(df_vl['base_scene_id'].astype(str))
        sc_ts = set(df_ts['base_scene_id'].astype(str))

        self.assertEqual(len(sc_tr), 2311, "Expected 2311 train scenes")
        self.assertEqual(len(sc_vl), 495, "Expected 495 val scenes")
        self.assertEqual(len(sc_ts), 496, "Expected 496 test scenes")

        self.assertEqual(len(sc_tr.intersection(sc_vl)), 0, "Leakage Train-Val!")
        self.assertEqual(len(sc_tr.intersection(sc_ts)), 0, "Leakage Train-Test!")
        self.assertEqual(len(sc_vl.intersection(sc_ts)), 0, "Leakage Val-Test!")

    def test_drive_test_zip_matches_manifest(self):
        """Verify that EXP001_Clean_Test.zip matches test_manifest.csv and has 0 leakage with Train/Val."""
        test_zip_path = "datasets/drive_staging/EXP001_Clean_Test.zip"
        if not os.path.exists(test_zip_path):
            self.skipTest(f"{test_zip_path} not found.")

        with zipfile.ZipFile(test_zip_path, 'r') as z:
            namelist = z.namelist()
            test_images = [f for f in namelist if f.startswith('images/test/') and f.endswith(('.jpg', '.png'))]
            self.assertEqual(len(test_images), 3942, "Expected 3942 test images in test archive")

            # Check scene IDs extracted from test filenames
            test_scenes_from_files = set(parse_base_id(f) for f in test_images)
            self.assertEqual(len(test_scenes_from_files), 496, "Expected 496 unique scenes in test archive")

            df_tr = pd.read_csv("datasets/clean_splits/manifests/train_manifest.csv")
            df_vl = pd.read_csv("datasets/clean_splits/manifests/val_manifest.csv")
            sc_tr = set(df_tr['base_scene_id'].astype(str))
            sc_vl = set(df_vl['base_scene_id'].astype(str))

            self.assertEqual(len(sc_tr.intersection(test_scenes_from_files)), 0, "Leakage between Train and Test archive!")
            self.assertEqual(len(sc_vl.intersection(test_scenes_from_files)), 0, "Leakage between Val and Test archive!")

    def test_dhash_computation(self):
        """Verify dHash computation produces a 16-character hex string."""
        im = Image.new("RGB", (640, 640), color="blue")
        h = compute_dhash(im)
        self.assertEqual(len(h), 16)
        self.assertTrue(all(c in "0123456789abcdef" for c in h))

if __name__ == '__main__':
    unittest.main()
