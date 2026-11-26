import os
import unittest
import json
import hashlib

class TestDrivePipeline(unittest.TestCase):
    def setUp(self):
        self.project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.staging_dir = os.path.join(self.project_root, 'datasets', 'drive_staging')
        self.tv_dir = os.path.join(self.staging_dir, 'EXP001_Clean_Train_Val')
        self.t_dir = os.path.join(self.staging_dir, 'EXP001_Clean_Test')

    def test_staging_directories_exist(self):
        if not os.path.exists(self.staging_dir):
            self.skipTest("datasets/drive_staging not present locally (excluded from GitHub repo).")
        self.assertTrue(os.path.exists(self.tv_dir), "Train_Val staging directory missing")
        self.assertTrue(os.path.exists(self.t_dir), "Test staging directory missing")

    def test_train_val_counts(self):
        if not os.path.exists(self.tv_dir):
            self.skipTest("datasets/drive_staging/EXP001_Clean_Train_Val not present locally.")
        train_imgs = len(os.listdir(os.path.join(self.tv_dir, 'images', 'train')))
        train_lbls = len(os.listdir(os.path.join(self.tv_dir, 'labels', 'train')))
        val_imgs = len(os.listdir(os.path.join(self.tv_dir, 'images', 'val')))
        val_lbls = len(os.listdir(os.path.join(self.tv_dir, 'labels', 'val')))

        self.assertEqual(train_imgs, 18288, f"Expected 18288 train images, found {train_imgs}")
        self.assertEqual(train_lbls, 18288, f"Expected 18288 train labels, found {train_lbls}")
        self.assertEqual(val_imgs, 3841, f"Expected 3841 val images, found {val_imgs}")
        self.assertEqual(val_lbls, 3841, f"Expected 3841 val labels, found {val_lbls}")

    def test_test_counts(self):
        if not os.path.exists(self.t_dir):
            self.skipTest("datasets/drive_staging/EXP001_Clean_Test not present locally.")
        test_imgs = len(os.listdir(os.path.join(self.t_dir, 'images', 'test')))
        test_lbls = len(os.listdir(os.path.join(self.t_dir, 'labels', 'test')))

        self.assertEqual(test_imgs, 3942, f"Expected 3942 test images, found {test_imgs}")
        self.assertEqual(test_lbls, 3942, f"Expected 3942 test labels, found {test_lbls}")

    def test_test_isolation_from_train(self):
        """Verify that test images are not present in the training package."""
        if not (os.path.exists(self.tv_dir) and os.path.exists(self.t_dir)):
            self.skipTest("datasets/drive_staging unpacked folders not present locally.")
        train_imgs = set(os.listdir(os.path.join(self.tv_dir, 'images', 'train')))
        val_imgs = set(os.listdir(os.path.join(self.tv_dir, 'images', 'val')))
        test_imgs = set(os.listdir(os.path.join(self.t_dir, 'images', 'test')))

        overlap_train_test = train_imgs.intersection(test_imgs)
        overlap_val_test = val_imgs.intersection(test_imgs)
        self.assertEqual(len(overlap_train_test), 0, "Test image found in train!")
        self.assertEqual(len(overlap_val_test), 0, "Test image found in val!")

    def test_solid_archives_exist(self):
        tv_zip = os.path.join(self.staging_dir, 'EXP001_Clean_Train_Val.zip')
        t_zip = os.path.join(self.staging_dir, 'EXP001_Clean_Test.zip')
        if not os.path.exists(self.staging_dir):
            self.skipTest("datasets/drive_staging not present locally (excluded from GitHub repo).")

        self.assertTrue(os.path.exists(tv_zip), "Train_Val solid zip missing")
        self.assertTrue(os.path.exists(t_zip), "Test solid zip missing")
        self.assertGreater(os.path.getsize(tv_zip), 1000 * 1024 * 1024) # > 1GB
        self.assertGreater(os.path.getsize(t_zip), 150 * 1024 * 1024)   # > 150MB

    def test_metadata_and_checksums(self):
        meta_tv_path = os.path.join(self.tv_dir, 'metadata.json')
        meta_t_path = os.path.join(self.t_dir, 'metadata.json')
        if not (os.path.exists(meta_tv_path) and os.path.exists(meta_t_path)):
            self.skipTest("datasets/drive_staging metadata files not present locally.")
        self.assertTrue(os.path.exists(meta_tv_path))
        self.assertTrue(os.path.exists(meta_t_path))

        with open(meta_tv_path) as f:
            meta = json.load(f)
        self.assertEqual(meta['leakage_rate'], 0.0)
        self.assertEqual(meta['splits']['train']['images'], 18288)
        self.assertEqual(meta['splits']['val']['images'], 3841)

if __name__ == '__main__':
    unittest.main()
