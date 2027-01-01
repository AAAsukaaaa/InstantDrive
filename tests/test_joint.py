import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from instantdrive.cart import contour_loss, project_alpha, structure
from instantdrive.cart_labels import load_traces, points, silhouette
from instantdrive.joint_gain import articulation, multiplier, trust


class JointTests(unittest.TestCase):
    def test_proxy(self):
        sample = {
            "visible": 1.0,
            "selected": True,
            "box": [0, 0, 80, 120],
            "fraction": 0.55,
            "pixels": 1234,
        }
        self.assertEqual(trust(sample), 1.0)
        self.assertEqual(trust(dict(sample, selected=False)), 0.0)
        self.assertLess(trust(dict(sample, pixels=22)), 1.0)

    def test_motion_confidence(self):
        c = torch.tensor([0.0, 1.0, 1.0])
        m = torch.tensor([1.0, 0.0, 1.0])
        g = multiplier(c, m, 10)
        self.assertTrue(g[0] > g[1] > g[2] > 0.0)
        self.assertGreater(multiplier(c, m, 2)[2], g[2])

    def test_local_motion(self):
        q = torch.eye(4)[:3].repeat(3, 1, 24, 1, 1)
        q[..., 0, 3] = torch.arange(3.0)[:, None, None]
        v = torch.ones(3, 1, dtype=torch.bool)
        t = torch.arange(3.0) / 10
        self.assertEqual(articulation(q, v, t).abs().max(), 0)
        q[-1, 0, 7, 1, 3] = 0.1
        self.assertGreater(articulation(q, v, t)[1, 0, 7], 0)
        v[-1] = False
        self.assertEqual(articulation(q, v, t).abs().max(), 0)

    def test_registration(self):
        train = [0, 1, 3, 4]
        pts = [[i * 8 + 10, i * 11 + 15] for i in range(13)]
        obs = [{"frame": t, "camera": t % 6, "points": pts} for t in [0, 2, 3]]
        data = {
            "format": "instantdrive-cart-1",
            "scene": "scene-0001",
            "track_id": 9,
            "train_indices": train,
            "observations": obs,
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "split.json").write_text(
                json.dumps({"scene": data["scene"], "train": train, "test": [2]})
            )
            labels = root / "cart_labels.json"

            def read(**edits):
                labels.write_text(json.dumps({**data, **edits}))
                return load_traces(labels, root, "scene-0001", 4)

            track, traces, used = read()
            self.assertEqual(track, 9)
            self.assertEqual([used[t] for t in traces], [0, 3, 4])
            for row in traces.values():
                self.assertGreater(silhouette(row).max(), 0)
                np.testing.assert_array_equal(points(row), pts)
            for edits in [
                {"train_indices": [0, 1, 2, 3]},
                {"scene": "wrong"},
                {"observations": obs + obs},
                {"observations": [obs[0]]},
                *(
                    {"observations": [obs[0], {**obs[1], **change}]}
                    for change in [
                        {"camera": 6},
                        {"frame": 4},
                        {"points": [[0, 200]] * 13},
                        {"points": pts[1:]},
                    ]
                ),
            ]:
                with self.subTest(fields=list(edits)), self.assertRaises(ValueError):
                    read(**edits)
        self.assertEqual(structure(np.zeros((13, 3)), [0.044, 0.025]).shape, (369, 3))

    def test_contour_gradient(self):
        cam = torch.tensor([[[30.0, 0, 50, 0], [0, 30, 50, 0], [0, 0, 1, 0]]])
        x = torch.tensor([[0.02, 0.03, 2.0]], requires_grad=True)
        a = project_alpha(x, torch.full_like(x, -2.5), torch.tensor([[1.0, 0, 0, 0]]), torch.ones(1), cam)
        self.assertTrue(0 <= a.min() < a.max() <= 1)
        goal = torch.roll(a.detach(), 2, -1)
        loss = contour_loss(a, goal)
        loss.backward()
        self.assertGreater(loss, 0)
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertLess(x.grad[0, 0], 0)
