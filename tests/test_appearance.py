"""Temporal appearance storage is sparse in training and dense in the editor."""

import unittest

import numpy as np
import torch

from instantdrive.appearance import expand_rgb, intervals


class Appearance(unittest.TestCase):
    def test_temporal_layout(self):
        rng = np.random.default_rng(186)
        offsets = [0, 17, 33, 44, 71, 143]
        for frames in (1, 2, 13, 198, 199, 1100):
            valid = np.zeros((frames, len(offsets) - 1), bool)
            valid[0, 0] = True
            valid[-1, 1] = True
            valid[::3, 2] = True
            valid[frames // 2 : min(frames, frames // 2 + 9), 3] = True
            for k in (2, 7, 81, 104, 120, 128):
                layout, count = intervals(valid, offsets, k)
                self.assertLessEqual(count, offsets[-1] * k)
                if frames > 10 and k > 7:
                    self.assertLess(count, offsets[-1] * k * 0.7)
                buf = torch.from_numpy(rng.normal(size=(count, 3)).astype(np.float32))
                dense = expand_rgb(buf, layout, k, offsets)
                for j, (delta, first, width, end) in enumerate(layout.tolist()):
                    time = np.flatnonzero(valid[:, j]).astype(np.float32) * np.float32(
                        (k - 1) / max(1, frames - 1)
                    )
                    lo = np.minimum(time.astype(int), k - 2)
                    self.assertTrue(((lo >= first) & (lo + 1 < end)).all())
                    for q in np.unique(np.r_[lo, lo + 1]):
                        idx = offsets[j] + delta + (q - first) * width
                        self.assertTrue(
                            torch.equal(buf[idx : idx + width], dense[q, offsets[j] : offsets[j + 1]])
                        )
                    self.assertFalse(dense[:first, offsets[j] : offsets[j + 1]].any())
                    self.assertFalse(dense[end:, offsets[j] : offsets[j + 1]].any())

    def test_reject_invalid(self):
        with self.assertRaises(ValueError):
            intervals(np.ones((4, 2), bool), [0, 5, 5], 96)
        with self.assertRaises(ValueError):
            intervals(np.ones((4, 1), bool), [0, 2**31], 128)
        with self.assertRaises(ValueError):
            intervals(np.ones((4, 2), bool), [0, 2, 6], 1)
