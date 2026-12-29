"""The whole run on tiny fake videos, with a small untrained video model."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from repaired_baseline import extract, train
from tests.test_data import make

COLOURS = {"RED": (220, 30, 30), "GREEN": (30, 200, 30), "BLUE": (30, 30, 230)}


def write_video(path, glosses):
    import av

    with av.open(str(path), "w") as out:
        stream = out.add_stream("mpeg4", rate=25)
        stream.width, stream.height, stream.pix_fmt = 64, 80, "yuv420p"
        for g in glosses:
            picture = np.full((80, 64, 3), COLOURS[g], np.uint8)
            for _ in range(16):
                for packet in stream.encode(
                    av.VideoFrame.from_ndarray(picture, "rgb24")
                ):
                    out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)


class FullRun(unittest.TestCase):
    def test_plan_uses_three_seeds(self):
        self.assertEqual((train.SEEDS, train.EPOCHS), ((0, 1, 2), 40))

    def test_learns_colours_and_reports_everything(self):
        from transformers import VivitConfig, VivitModel

        torch.manual_seed(0)
        model = VivitModel(
            VivitConfig(
                hidden_size=24,
                num_hidden_layers=1,
                num_attention_heads=2,
                intermediate_size=32,
            ),
            add_pooling_layer=False,
        ).eval()
        rng = np.random.default_rng(1)
        sizes, rows, n = {"train": 24, "dev": 5, "test": 8}, {}, 0
        for split, count in sizes.items():
            rows[split] = []
            for _ in range(count):
                words = [
                    str(w) for w in rng.permutation(list(COLOURS))[: rng.integers(2, 4)]
                ]
                rows[split].append((f"clip{n}", " ".join(words)))
                n += 1
        quiet = contextlib.redirect_stdout(io.StringIO())
        few = mock.patch.object(extract, "CHECK", 2)
        two = mock.patch.object(train, "SEEDS", (0, 1))
        with tempfile.TemporaryDirectory() as tmp, quiet as said, few, two:
            root = Path(tmp)
            make(root, rows)
            for split, items in rows.items():
                for name, gloss in items:
                    path = root / "videos_phoenix" / "videos" / split / f"{name}.mp4"
                    write_video(path, gloss.split())
                    # Repeated sentences would otherwise give identical files in two splits.
                    path.write_bytes(path.read_bytes() + name.encode())
            common = ["--data", str(root)]
            extract.main(
                [*common, "--out", str(root / "f"), "--time-check"], model, sizes
            )
            for part in ("0", "1"):
                extract.main(
                    [*common, "--out", str(root / "f"), "--part", part, "--parts", "2"],
                    model,
                    sizes,
                )
            train.main(
                [*common, "--features", str(root / "f"), "--out", str(root / "r")],
                sizes,
                epochs=130,
            )
            r = json.loads((root / "r" / "summary.json").read_text())
            saved = (root / "r" / "repaired-0.json").read_text()
            train.main(
                [*common, "--features", str(root / "f"), "--out", str(root / "r")],
                sizes,
                epochs=130,
            )
            self.assertEqual(
                json.loads((root / "r" / "summary.json").read_text())["versions"],
                r["versions"],
            )
        self.assertEqual(r["baselines"]["nothing"]["wer"], 1.0)
        self.assertEqual(set(r["versions"]), set(train.VERSIONS))
        self.assertTrue(all(len(v["runs"]) == 2 for v in r["versions"].values()))
        self.assertLess(r["versions"]["repaired"]["test_wer"], 0.3)
        self.assertLess(
            r["versions"]["repaired"]["test_wer"], r["versions"]["original"]["test_wer"]
        )
        self.assertLess(r["repaired_minus_original"]["interval"][1], 0)
        self.assertNotIn("RED", saved)  # result files carry no annotation text
        self.assertIn("s per clip", said.getvalue())


if __name__ == "__main__":
    unittest.main()
