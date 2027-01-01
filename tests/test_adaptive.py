import unittest

import numpy as np
import torch

from instantdrive.adaptive import expand, plan
from instantdrive.nuscenes import category
from instantdrive.waymo import accessory_support


class AdaptiveTests(unittest.TestCase):
    def test_nested_grids(self):
        rng = np.random.default_rng(17)
        for n, fps in [(2, 2), (3, 30), (11, 10), (33, 2), (159, 10), (400, 10)]:
            valid = rng.uniform(size=(n, 12)) < 0.68
            valid[-1, :] = True
            valid[:, 0] = True
            valid[:-2, -1] = False
            k, layout = plan(valid, fps, 32, 0.0015, 0.0005)
            self.assertTrue(2 <= k <= min(n, 32))
            if n == 33:
                self.assertEqual(k, 8)
            if n >= 33:
                self.assertGreater(layout[0, 0, 2], layout[-1, 0, 2])
            data = rng.normal(size=(k, valid.shape[1], 5, 4)).astype("float32")
            dense = expand(torch.tensor(data), torch.tensor(layout)).numpy()
            for j, ((first, stride, count, _), gains) in enumerate(layout):
                self.assertAlmostEqual(float(gains[0]), 0.0015 / stride**2)
                self.assertAlmostEqual(float(gains[1]), 0.0005 / stride**4)
                grid = first + stride * np.arange(int(count))
                for v in range(5):
                    for c in range(3):
                        u = np.linspace(0, k - 1, 2 * n - 1)
                        direct = np.interp(u, grid, data[: int(count), j, v, c])
                        exported = np.interp(u, np.arange(k), dense[:, j, v, c])
                        np.testing.assert_allclose(direct, exported, atol=3.0e-7)

    def test_parked_object_keeps_its_track(self):
        import json
        import tempfile
        from pathlib import Path

        from instantdrive.waymo import actors

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "instances").mkdir()
            ann = {
                "frame_idx": [0, 1],
                "obj_to_world": [np.eye(4).tolist()] * 2,
                "box_size": [[0.5, 0.6, 0.7]] * 2,
            }
            records = {
                str(i): {"class_name": kind, "frame_annotations": ann}
                for i, kind in enumerate(("Pedestrian", "Pushable", "Vehicle"))
            }
            (root / "instances/instances_info.json").write_text(json.dumps(records))
            self.assertEqual(len(actors(root, 2, np.eye(4), None)[0]), 0)
            obj, _ = actors(root, 2, np.eye(4), None, rigid_accessories=True)
            self.assertEqual(list(obj), [1])
            self.assertEqual(obj[1]["node"], "RigidNodes")

    def test_invalid(self):
        for v, a in [(-0.1, 0.01), (0, 0.1), (float("nan"), 0)]:
            with self.assertRaises(ValueError):
                plan(np.ones((10, 2)), 2.0, 8, v, a)
        with self.assertRaises(ValueError):
            plan(np.zeros((32, 2)), 2.0, 8, 0.0015, 0)

    def test_rigid_support_only_between_nearby_returns(self):
        pts = np.array([[0.0, 0.0, 0.0], [0.08, 0.0, 0.0], [0.7, 0.0, 0.0], [0.78, 0.0, 0.0]], np.float32)
        rgb = np.array([[1] * 3, [255] * 3, [0] * 3, [100] * 3], np.uint8)
        p, c = accessory_support(pts, rgb)
        np.testing.assert_allclose(p[4:, 0], [0.04, 0.74])
        np.testing.assert_equal(c[4:, 0], [128, 50])
        np.testing.assert_equal(p[:4], pts)
        self.assertEqual(category("human.pedestrian.stroller", True), "Pushable")
        self.assertEqual(category("human.pedestrian.adult", True), "Pedestrian")
        self.assertEqual(category("movable_object.pushable_pullable", True), "Pushable")
        self.assertIsNone(category("movable_object.pushable_pullable"))
