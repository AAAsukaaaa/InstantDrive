"""Keep train-only frame indices consistent across preprocessing, pose and cart inputs."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from instantdrive.joint_gain import read_support
from instantdrive.preprocess import training_split


def clip(n):
    return SimpleNamespace(
        key="sample", frames=[SimpleNamespace(time=10**15 + i * 100000) for i in range(n)]
    )


class TrainingSplit(unittest.TestCase):
    def test_opt_in_and_original_indices(self):
        scene = clip(13)
        same, split = training_split(scene, 0, None)
        self.assertIs(same, scene)
        self.assertIsNone(split)
        view, split = training_split(scene, 5, None)
        self.assertEqual(split["test"], [2, 7])
        self.assertEqual(split["train"], [0, 1, 3, 4, 5, 6, 8, 9, 10, 11, 12])
        self.assertEqual(split["scene"], "sample")
        self.assertEqual(split["n"], 13)
        self.assertEqual(split["all_us"], [f.time for f in scene.frames])
        self.assertEqual(view.frames, [scene.frames[i] for i in split["train"]])
        self.assertEqual(len(scene.frames), 13)
        self.assertEqual(training_split(scene, 3, 0)[1]["test"], [3, 6, 9])

    def test_reject_invalid_splits(self):
        for every, offset in [(0, 1), (1, None), (-2, 1), (4, -1), (4, 4), (100, 42)]:
            with self.subTest(every=every, offset=offset), self.assertRaises(ValueError):
                training_split(clip(8), every, offset)
        scene = clip(6)
        scene.frames[3].time = scene.frames[2].time
        with self.assertRaisesRegex(ValueError, "increasing"):
            training_split(scene, 2, 0)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "humanpose").mkdir()
        self.measured = torch.tensor([[True, False], [False, True], [False, False]])
        self.timestamps = [10**15, 10**15 + 100000, 10**15 + 300000]
        obs = {
            "selected": True,
            "frame": 0,
            "track": 8,
            "box": [0, 0, 80, 120],
            "visible": 1,
            "fraction": 0.5,
            "pixels": 600,
        }
        self.rows = [
            obs,
            dict(obs, track=2, frame=1, visible=0.5),
            dict(obs, selected=False),
            dict(obs, track=6),
        ]

    def load(self, rows, timestamps):
        (self.root / "input_validation.json").write_text(json.dumps({"lidar_timestamps_us": timestamps}))
        (self.root / "humanpose/observations.json").write_text(json.dumps(rows))
        return read_support(self.root, [8, 2], self.measured)

    def test_gap_and_track_order(self):
        times, support = self.load(self.rows, self.timestamps)
        torch.testing.assert_close(times, torch.tensor([0.0, 0.1, 0.3]))
        torch.testing.assert_close(support, torch.tensor([[1.0, 0.0], [0.0, 0.5], [0.0, 0.0]]))

    def test_reject_stale_poses(self):
        with self.assertRaisesRegex(ValueError, "observations.json"):
            read_support(self.root, [8, 2], self.measured)
        for rows in (
            self.rows[1:],
            self.rows + self.rows[:1],
            [dict(self.rows[0], frame=3), *self.rows[1:]],
            [dict(self.rows[0], frame=2), *self.rows[1:]],
            [dict(self.rows[0], visible=-1), *self.rows[1:]],
        ):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                self.load(rows, self.timestamps)

    def test_reject_stale_timestamps(self):
        for times in ([1, 2], [1, 2, 3, 4], [1, 3, 2], [1, 1, 3], [0, 1.1, 2]):
            with self.subTest(times=times), self.assertRaises(ValueError):
                self.load(self.rows, times)
