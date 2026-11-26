import os
import unittest
import pandas as pd
import yaml

class TestDataLeakage(unittest.TestCase):
    def setUp(self):
        self.project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.clean_dir = os.path.join(self.project_root, 'datasets', 'clean_splits', 'manifests')
        self.train_csv = os.path.join(self.clean_dir, 'train_manifest.csv')
        self.val_csv = os.path.join(self.clean_dir, 'val_manifest.csv')
        self.test_csv = os.path.join(self.clean_dir, 'test_manifest.csv')
        self.clean_yaml = os.path.join(self.project_root, 'configs', 'clean_data.yaml')

    def test_manifest_files_exist(self):
        """Check that all clean split manifests and configs exist."""
        self.assertTrue(os.path.exists(self.train_csv), "train_manifest.csv does not exist")
        self.assertTrue(os.path.exists(self.val_csv), "val_manifest.csv does not exist")
        self.assertTrue(os.path.exists(self.test_csv), "test_manifest.csv does not exist")
        self.assertTrue(os.path.exists(self.clean_yaml), "clean_data.yaml does not exist")

    def test_clean_data_yaml_structure(self):
        """Verify YAML syntax and mandatory fields."""
        with open(self.clean_yaml, 'r', encoding='utf-8') as f:
            cfg = yaml.safe_load(f)
        self.assertEqual(cfg['nc'], 1)
        self.assertIn(0, cfg['names'])
        self.assertEqual(cfg['names'][0], 'person')
        self.assertEqual(cfg['metadata']['leakage_rate'], '0.00%')

    def test_zero_data_leakage(self):
        """Mathematically assert zero scene overlap between train, val, and test."""
        df_train = pd.read_csv(self.train_csv)
        df_val = pd.read_csv(self.val_csv)
        df_test = pd.read_csv(self.test_csv)

        train_scenes = set(df_train['base_scene_id'].astype(str))
        val_scenes = set(df_val['base_scene_id'].astype(str))
        test_scenes = set(df_test['base_scene_id'].astype(str))

        # Check intersections
        overlap_train_val = train_scenes.intersection(val_scenes)
        overlap_train_test = train_scenes.intersection(test_scenes)
        overlap_val_test = val_scenes.intersection(test_scenes)

        self.assertEqual(len(overlap_train_val), 0, f"Leakage detected between Train and Val: {len(overlap_train_val)} scenes")
        self.assertEqual(len(overlap_train_test), 0, f"Leakage detected between Train and Test: {len(overlap_train_test)} scenes")
        self.assertEqual(len(overlap_val_test), 0, f"Leakage detected between Val and Test: {len(overlap_val_test)} scenes")

    def test_partition_completeness(self):
        """Verify that all 26,071 images and 3,302 scenes are strictly partitioned."""
        df_train = pd.read_csv(self.train_csv)
        df_val = pd.read_csv(self.val_csv)
        df_test = pd.read_csv(self.test_csv)

        total_images = len(df_train) + len(df_val) + len(df_test)
        self.assertEqual(total_images, 26071, f"Expected 26,071 images, got {total_images}")

        all_scenes = set(df_train['base_scene_id'].astype(str)) | \
                     set(df_val['base_scene_id'].astype(str)) | \
                     set(df_test['base_scene_id'].astype(str))
        self.assertEqual(len(all_scenes), 3302, f"Expected 3,302 unique base scenes, got {len(all_scenes)}")

if __name__ == '__main__':
    unittest.main()
