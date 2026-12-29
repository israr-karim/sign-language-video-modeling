import unittest

from repaired_baseline.sampling import WINDOW, padded_length, window_starts


def original_indices(clip_len, frame_sample_rate, seg_len):
    """The sampler from the thesis notebooks, kept here to show the fault."""
    converted = int(clip_len * frame_sample_rate)
    if seg_len <= converted:
        low, high = 0, seg_len - 1
    else:
        low, high = max(0, seg_len - 1 - converted), seg_len - 1
    return [int(low + (high - low) * i / (clip_len - 1)) for i in range(clip_len)]


class Sampling(unittest.TestCase):
    def test_original_sampler_missed_most_of_the_clip(self):
        seen = original_indices(32, 1, 200)
        self.assertEqual((min(seen), max(seen)), (167, 199))

    def test_every_frame_is_covered(self):
        for frames in range(1, 480):
            seen = {s + i for s in window_starts(frames) for i in range(WINDOW)}
            self.assertEqual(seen, set(range(padded_length(frames))), frames)

    def test_windows_start_on_a_frame_pair(self):
        for frames in range(1, 480):
            self.assertTrue(all(s % 2 == 0 for s in window_starts(frames)), frames)

    def test_last_window_ends_on_the_last_frame(self):
        for frames in (1, 32, 33, 47, 48, 49, 200, 475):
            self.assertEqual(window_starts(frames)[-1] + WINDOW, padded_length(frames))

    def test_empty_clip_is_refused(self):
        with self.assertRaises(ValueError):
            window_starts(0)


if __name__ == "__main__":
    unittest.main()
