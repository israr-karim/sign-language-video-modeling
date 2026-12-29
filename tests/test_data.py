import gzip
import pickle
import tempfile
import unittest
from pathlib import Path

from repaired_baseline.data import load


def make(root, rows, contents=None):
    """rows: {split: [(name, gloss)]}. Writes fake files in the Kaggle copy's layout."""
    for split, items in rows.items():
        folder = root / "videos_phoenix" / "videos" / split
        folder.mkdir(parents=True)
        for name, _ in items:
            (folder / f"{name}.mp4").write_bytes(
                (contents or {}).get(name, name.encode())
            )
        notes = [
            {"name": f"{split}/{n}", "signer": "Signer01", "gloss": g, "text": "x"}
            for n, g in items
        ]
        with gzip.open(
            root / f"phoenix14t.pami0.{split}.annotations_only.gzip", "wb"
        ) as f:
            pickle.dump(notes, f)


GOOD = {
    "train": [("a", "RAIN NORTH"), ("b", "SUN")],
    "dev": [("c", "SUN")],
    "test": [("d", "FOG SUN")],
}


class Splits(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)

    def test_reads_each_split_from_its_own_file(self):
        make(self.root, GOOD)
        splits, report = load(self.root, sizes=None)
        self.assertEqual([c.name for c in splits["test"]], ["d"])
        self.assertIn("test", splits["test"][0].path.parts)
        self.assertEqual(report["test"]["glosses_never_in_training"], 1)

    def test_shared_clip_is_refused(self):
        make(self.root, {**GOOD, "test": [("a", "RAIN NORTH")]})
        with self.assertRaisesRegex(ValueError, "is in train and test"):
            load(self.root, sizes=None)

    def test_identical_video_under_another_name_is_refused(self):
        make(self.root, GOOD, {"a": b"same", "d": b"same"})
        with self.assertRaisesRegex(ValueError, "identical video"):
            load(self.root, sizes=None)

    def test_wrong_split_size_is_refused(self):
        make(self.root, GOOD)
        with self.assertRaisesRegex(ValueError, "expected 7096"):
            load(self.root)

    def test_missing_video_is_refused(self):
        make(self.root, GOOD)
        next(self.root.rglob("d.mp4")).unlink()
        with self.assertRaises(FileNotFoundError):
            load(self.root, sizes=None)

    def test_annotation_file_cannot_run_code(self):
        make(self.root, GOOD)
        with gzip.open(
            self.root / "phoenix14t.pami0.dev.annotations_only.gzip", "wb"
        ) as f:
            pickle.dump([Path("x")], f)
        with self.assertRaises(pickle.UnpicklingError):
            load(self.root, sizes=None)


if __name__ == "__main__":
    unittest.main()
