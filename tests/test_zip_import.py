import tempfile
import unittest
import zipfile
import json
from unittest.mock import patch
import sys
from pathlib import Path

from scripts.import_coco_zip import safe_extract, sample_plan, validate_zip


class ZipImportTests(unittest.TestCase):
    def test_validates_expected_member_and_crc(self):
        with tempfile.TemporaryDirectory() as temp:
            archive = Path(temp) / "images.zip"
            with zipfile.ZipFile(archive, "w") as z:
                z.writestr("val2017/sample.jpg", b"not-an-image-but-valid-zip-member")
            sha, size = validate_zip(archive, "val2017", None)
            self.assertEqual(len(sha), 64)
            self.assertGreater(size, 0)

    def test_rejects_path_traversal(self):
        with tempfile.TemporaryDirectory() as temp:
            archive = Path(temp) / "bad.zip"
            with zipfile.ZipFile(archive, "w") as z:
                z.writestr("../escape.txt", "bad")
                z.writestr("val2017/sample.jpg", "payload")
            with self.assertRaises(ValueError):
                validate_zip(archive, "val2017", None)

    def test_refuses_overwrite_during_extract(self):
        with tempfile.TemporaryDirectory() as temp:
            archive, target = Path(temp) / "x.zip", Path(temp) / "out"
            target.mkdir()
            (target / "kept.txt").write_text("original")
            with zipfile.ZipFile(archive, "w") as z:
                z.writestr("kept.txt", "replacement")
            with self.assertRaises(FileExistsError):
                safe_extract(archive, target)
            self.assertEqual((target / "kept.txt").read_text(), "original")

    def test_rejects_excessive_expansion(self):
        from scripts import import_coco_zip as importer
        old = importer.MAX_TOTAL_SIZE
        try:
            importer.MAX_TOTAL_SIZE = 4
            with tempfile.TemporaryDirectory() as temp:
                archive = Path(temp) / "large.zip"
                with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_STORED) as z:
                    z.writestr("val2017/a.jpg", b"12345")
                with self.assertRaises(ValueError):
                    validate_zip(archive, "val2017")
        finally:
            importer.MAX_TOTAL_SIZE = old

    def test_sample_plan_keeps_train_and_val_archives_separate(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            train_zip, val_zip, ann_zip = root / "train.zip", root / "val.zip", root / "annotations.zip"
            train_doc = {"images": [{"id": 1, "file_name": "t1.jpg"}, {"id": 2, "file_name": "t2.jpg"}], "annotations": [], "categories": []}
            val_doc = {"images": [{"id": 3, "file_name": "v1.jpg"}], "annotations": [], "categories": []}
            with zipfile.ZipFile(train_zip, "w") as z:
                z.writestr("train2017/t1.jpg", b"t1")
                z.writestr("train2017/t2.jpg", b"t2")
            with zipfile.ZipFile(val_zip, "w") as z:
                z.writestr("val2017/v1.jpg", b"v1")
            with zipfile.ZipFile(ann_zip, "w") as z:
                z.writestr("annotations/instances_train2017.json", json.dumps(train_doc))
                z.writestr("annotations/instances_val2017.json", json.dumps(val_doc))
            _, _, train_members = sample_plan(train_zip, ann_zip, "train2017", 1, 4)
            _, _, val_members = sample_plan(val_zip, ann_zip, "val2017", 1, 4)
            self.assertEqual(len(train_members), 1)
            self.assertEqual([m.filename for m in val_members], ["val2017/v1.jpg"])
            self.assertTrue(all(m.filename.startswith("train2017/") for m in train_members))

    def test_import_dry_run_reports_selected_space_without_writing(self):
        from scripts import import_coco_zip as importer
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            train_zip, val_zip, ann_zip = root / "train.zip", root / "val.zip", root / "annotations.zip"
            docs = {
                "train2017": {"images": [{"id": 1, "file_name": "t.jpg"}], "annotations": [], "categories": []},
                "val2017": {"images": [{"id": 2, "file_name": "v.jpg"}], "annotations": [], "categories": []},
            }
            for path, member, payload in ((train_zip, "train2017/t.jpg", b"train"), (val_zip, "val2017/v.jpg", b"val!")):
                with zipfile.ZipFile(path, "w") as z:
                    z.writestr(member, payload)
            with zipfile.ZipFile(ann_zip, "w") as z:
                for split, doc in docs.items():
                    z.writestr(f"annotations/instances_{split}.json", json.dumps(doc))
            output = root / "coco"
            argv = ["import_coco_zip.py", "--train-images", str(train_zip), "--val-images", str(val_zip), "--annotations", str(ann_zip), "--dry-run"]
            with patch.object(importer, "RAW", output), patch.object(sys, "argv", argv):
                importer.main()
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
