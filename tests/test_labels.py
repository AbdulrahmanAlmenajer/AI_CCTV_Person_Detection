import unittest

from scripts.inspect import valid_box


class LabelTests(unittest.TestCase):
    def test_accepts_normalized_box(self):
        self.assertTrue(valid_box([0.5, 0.5, 0.2, 0.4]))

    def test_rejects_box_outside_image(self):
        self.assertFalse(valid_box([0.1, 0.5, 0.4, 0.2]))

    def test_rejects_invalid_numbers(self):
        self.assertFalse(valid_box([0.5, 0.5, 0, 0.2]))
        self.assertFalse(valid_box([float("nan"), 0.5, 0.2, 0.2]))


if __name__ == "__main__":
    unittest.main()
