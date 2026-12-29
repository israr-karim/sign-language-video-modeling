import random
import unittest

import torch

from repaired_baseline.recogniser import greedy, too_short
from repaired_baseline.scoring import (
    best_constant,
    clip_errors,
    errors,
    interval,
    summary,
)


def distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        old, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            old, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, old + (x != y))
    return row[-1]


class Errors(unittest.TestCase):
    def test_parts(self):
        self.assertEqual(errors("a b c".split(), "a x c".split()), (1, 0, 0))
        self.assertEqual(errors("a b c".split(), "a c".split()), (0, 1, 0))
        self.assertEqual(errors("a b".split(), "a b c".split()), (0, 0, 1))

    def test_total_is_the_edit_distance(self):
        rng = random.Random(3)
        for _ in range(500):
            a = [rng.choice("abcd") for _ in range(rng.randint(1, 8))]
            b = [rng.choice("abcd") for _ in range(rng.randint(0, 8))]
            self.assertEqual(sum(errors(a, b)), distance(a, b))

    def test_empty_guess_scores_one(self):
        self.assertEqual(summary([["a", "b"], ["c"]], [[], []])["wer"], 1.0)

    def test_rate_is_over_all_words(self):
        self.assertAlmostEqual(
            summary([["a"] * 9, ["b"]], [["a"] * 9, ["x"]])["wer"], 0.1
        )


class Rest(unittest.TestCase):
    def test_interval(self):
        low, high = interval([1, 0, 1, 0] * 50, [2] * 200)
        self.assertLess(low, 0.25)
        self.assertGreater(high, 0.25)
        self.assertEqual(interval([1, 2], [3, 3], [1, 2]), [0.0, 0.0])

    def test_constant_sentence(self):
        train = [("rain", "north")] * 3 + [("sun",)] * 2
        self.assertEqual(best_constant(train, [("sun",), ("sun", "south")]), ("sun",))
        self.assertEqual(clip_errors([("sun",)], [("sun",)]).tolist(), [0.0])

    def test_greedy_drops_repeats_and_blanks(self):
        path = torch.tensor([[1, 1, 0, 1, 2, 2, 0, 3]])
        scores = torch.nn.functional.one_hot(path, 4).float()
        self.assertEqual(greedy(scores, torch.tensor([7])), [[1, 1, 2]])

    def test_too_short(self):
        self.assertFalse(too_short(3, [1, 1]))
        self.assertTrue(too_short(2, [1, 1]))


if __name__ == "__main__":
    unittest.main()
