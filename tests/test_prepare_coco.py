import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from scripts.prepare_coco import prepare, yolo_box


class CocoPreparationTests(unittest.TestCase):
    def test_bbox_conversion_clips_edges_and_normalizes(self):
        self.assertEqual(yolo_box([0, 10, 20, 30], 100, 100), (.1, .25, .2, .3))
        self.assertEqual(yolo_box([-10, 0, 30, 20], 100, 100), (.1, .1, .2, .2))

    def test_rejects_invalid_and_zero_area_boxes(self):
        for box in ([0, 0, 0, 1], [0, 0, 1, 0], [120, 0, 1, 1], [float("nan"), 0, 1, 1]):
            self.assertIsNone(yolo_box(box, 100, 100))

    def test_train_val_are_source_segregated_and_labels_align(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            train_images, val_images, out = root / "train2017", root / "val2017", root / "processed"
            train_images.mkdir(); val_images.mkdir()
            docs = {}
            for split, folder, prefix in (("train2017", train_images, "tr"), ("val2017", val_images, "va")):
                for i in range(2):
                    Image.new("RGB", (100, 80), (255 - (i * 40), 100 if split == "train2017" else 200, 255)).save(folder / f"{prefix}{i}.jpg")
                docs[split] = {
                "categories": [{"id": 1, "name": "person"}, {"id": 2, "name": "car"}],
                "images": [{"id": i+1, "file_name": f"{prefix}{i}.jpg"} for i in range(2)],
                "annotations": [
                    {"id": 1, "image_id": 1, "category_id": 1, "bbox": [10, 10, 20, 20]},
                    {"id": 2, "image_id": 1, "category_id": 2, "bbox": [1, 1, 30, 30]},
                    {"id": 3, "image_id": 2, "category_id": 1, "bbox": [0, 0, 0, 0]},
                ],
                }
            train_ann, val_ann = root / "instances_train2017.json", root / "instances_val2017.json"
            train_ann.write_text(json.dumps(docs["train2017"]), encoding="utf-8")
            val_ann.write_text(json.dumps(docs["val2017"]), encoding="utf-8")
            preview = prepare(train_ann, train_images, val_ann, val_images, out=out, train_limit=2, val_limit=2, dry_run=True)
            self.assertEqual(len(preview["plan"]), 4)
            self.assertFalse(out.exists())
            result = prepare(train_ann, train_images, val_ann, val_images, out=out, train_limit=2, val_limit=2, seed=1, report_dir=root / "reports")
            self.assertEqual(result["images"], 4)
            self.assertEqual(result["boxes"], 2)
            self.assertEqual(result["negative_images"], 2)
            for split, expected_prefix in (("train", "coco_train_"), ("val", "coco_val_")):
                for image in (out / "images" / split).glob("*.jpg"):
                    self.assertTrue(image.name.startswith(expected_prefix))
                    label = out / "labels" / split / image.with_suffix(".txt").name
                    self.assertTrue(label.is_file())
                    for line in label.read_text().splitlines():
                        self.assertEqual(line.split()[0], "0")
            self.assertFalse(list((out / "images" / "train").glob("coco_val_*.jpg")))
            self.assertFalse(list((out / "images" / "val").glob("coco_train_*.jpg")))
            manifest = (out / "manifests" / "dataset_manifest.csv").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(manifest), 5)
            self.assertTrue(any(",COCO 2017 train2017," in row for row in manifest[1:]))
            self.assertTrue(any(",COCO 2017 val2017," in row for row in manifest[1:]))


if __name__ == "__main__":
    unittest.main()
