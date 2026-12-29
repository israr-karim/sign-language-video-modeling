import unittest
from types import SimpleNamespace

import numpy as np
import torch

from repaired_baseline.features import (
    SIDE,
    STEPS,
    clip_features,
    fixed_tokens,
    join,
    original_tokens,
)


def labelled_tokens():
    """Each patch token holds (time step, row, column). The class token holds -1."""
    t, r, c = torch.meshgrid(
        torch.arange(STEPS), torch.arange(SIDE), torch.arange(SIDE), indexing="ij"
    )
    patches = torch.stack([t, r, c], -1).reshape(-1, 3).float()
    return torch.cat([torch.full((1, 3), -1.0), patches])[None]


class Tokens(unittest.TestCase):
    def test_each_step_holds_one_time(self):
        out = fixed_tokens(labelled_tokens())[0]
        self.assertEqual(out.shape, (16, 4, 3))
        for step in range(STEPS):
            self.assertTrue((out[step, :, 0] == step).all())

    def test_grid_cells_are_the_four_corners(self):
        cells = fixed_tokens(labelled_tokens())[0, 0, :, 1:].tolist()
        self.assertEqual(cells, [[3.0, 3.0], [3.0, 10.0], [10.0, 3.0], [10.0, 10.0]])

    def test_original_reading_mixed_in_the_class_token(self):
        out = original_tokens(labelled_tokens())[0]
        self.assertEqual(out.shape, (32, 3))
        self.assertLess(
            out[0, 0], 0
        )  # the class token pulls the first group below time 0
        self.assertNotEqual(out[2, 0], 1)  # later groups mix two time steps

    def test_wrong_token_count_is_refused(self):
        with self.assertRaises(ValueError):
            fixed_tokens(torch.zeros(1, 3136, 3))


class Joining(unittest.TestCase):
    def test_overlap_is_averaged_in_place(self):
        parts = torch.tensor([[[0.0], [2.0]], [[4.0], [6.0]]])
        self.assertEqual(join(parts, [0, 1], 3).flatten().tolist(), [0.0, 3.0, 6.0])

    def test_gap_is_refused(self):
        with self.assertRaises(RuntimeError):
            join(torch.zeros(1, 2, 1), [0], 3)


class FakeModel:
    """Every patch returns the brightness of its own frame pair, so time can be checked."""

    def __call__(self, pixel_values):
        bright = (
            pixel_values.float()
            .mean(dim=(2, 3, 4))
            .reshape(len(pixel_values), STEPS, 2)
            .mean(2)
        )
        patches = bright.repeat_interleave(SIDE * SIDE, 1)[..., None]
        first = torch.zeros(len(pixel_values), 1, 1)
        return SimpleNamespace(last_hidden_state=torch.cat([first, patches], 1))


class Clip(unittest.TestCase):
    def test_time_order_survives_the_windows(self):
        for n in (5, 32, 75, 120):
            frames = np.stack(
                [np.full((224, 224, 3), 2 * i, np.uint8) for i in range(n)]
            )
            out = clip_features(FakeModel(), frames, "cpu", torch.float32)
            length = max(32, n + n % 2)
            self.assertEqual(out["fixed"].shape, (length // 2, 4, 1))
            self.assertEqual(out["original"].shape, (length, 1))
            self.assertEqual(out["original_last"].shape, (32, 1))
            real = out["fixed"][: n // 2, 0, 0]
            self.assertTrue((np.diff(real) > 0).all(), n)


if __name__ == "__main__":
    unittest.main()
