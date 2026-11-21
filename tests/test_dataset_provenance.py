import shutil
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from utils.dataset_provenance import dataset_identity, require_compatible
from utils.train_utils import DATA_DIR


class DatasetProvenanceTest(unittest.TestCase):
    def test_contents_are_stable_across_copies_but_changes_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "original"
            for split, value in (("train", 10), ("val", 20), ("test", 30)):
                folder = root / split / "class_a"
                folder.mkdir(parents=True)
                Image.new("RGB", (2, 2), color=(value, 0, 0)).save(folder / "image.png")
            original = dataset_identity(root)
            copy = Path(directory) / "copy"
            shutil.copytree(root, copy)
            copied = dataset_identity(copy)
            self.assertEqual(original["sha256"], copied["sha256"])
            require_compatible(original, copied, "checkpoint")
            Image.new("RGB", (2, 2), color=(99, 0, 0)).save(copy / "test" / "class_a" / "image.png")
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                require_compatible(original, dataset_identity(copy), "checkpoint")
            with self.assertRaisesRegex(ValueError, "no dataset provenance"):
                require_compatible(None, copied, "legacy checkpoint")

    def test_legacy_is_restricted_to_default_location(self):
        require_compatible(None, {"path": str(DATA_DIR)}, "legacy")
        with self.assertRaises(ValueError):
            require_compatible(None, {"path": str(DATA_DIR.parent / "another-split")}, "legacy")


if __name__ == "__main__":
    unittest.main()
