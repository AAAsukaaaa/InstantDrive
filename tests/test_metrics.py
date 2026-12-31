"""Original-view metrics pool pixel errors rather than averaging frame dB."""

import unittest
from types import SimpleNamespace

import numpy as np

from instantdrive.metrics import metrics, statistics


class ReconstructionMetrics(unittest.TestCase):
    def test_regions_and_valid_windows(self):
        target = np.zeros((13, 16, 3), dtype=np.float32)
        dynamic = np.zeros(target.shape[:2], dtype=bool)
        dynamic[:, :4] = True
        human = dynamic.copy()
        human[2:] = False
        pred = np.full_like(target, 0.1)
        pred[dynamic] = 0.5
        pred[human] = 1.0
        report = metrics(statistics(target, pred, dynamic, human, detailed=True))
        self.assertEqual(report["pixels"], 208)
        self.assertEqual(report["dynamic_pixels"], 52)
        self.assertEqual(report["human_pixels"], 8)
        self.assertAlmostEqual(report["static_psnr"], 20.0, places=4)
        self.assertAlmostEqual(report["human_psnr"], 0.0, places=4)
        self.assertAlmostEqual(report["dynamic_psnr"], -10 * np.log10(19 / 52), places=4)
        self.assertLess(report["ssim_y"], 1.0)
        self.assertEqual(statistics(target, pred, dynamic, detailed=True)[-1], 18)
        ident = metrics(statistics(pred, pred, dynamic, detailed=True))
        self.assertAlmostEqual(ident["ssim_y"], 1, places=4)

    def test_unequal_image_sizes_and_absent_regions(self):
        scores = []
        for side, value in ((4, 1.0), (8, 0.5)):
            gt = np.zeros((side, side, 3), dtype=np.float32)
            mask = np.zeros(gt.shape[:2], dtype=bool)
            scores.append(statistics(gt, gt + value, mask, detailed=True))
        result = metrics(np.sum(scores, axis=0))
        self.assertAlmostEqual(result["psnr"], -10 * np.log10(32 / 80), places=4)
        self.assertEqual(result["static_psnr"], result["psnr"])
        for name in ("ssim_y", "dynamic_psnr", "human_psnr"):
            self.assertIsNone(result[name])
        basic = metrics(scores[0][:4])
        self.assertEqual(set(basic), {"psnr", "dynamic_psnr", "pixels", "dynamic_pixels"})

    def test_no_shifted_ground_truth(self):
        from instantdrive.render import render

        with self.assertRaisesRegex(ValueError, "shifted-view"):
            render(SimpleNamespace(evaluate="scene", detailed_metrics=True, offset=1.0))
        with self.assertRaisesRegex(ValueError, "requires --evaluate"):
            render(SimpleNamespace(evaluate=None, detailed_metrics=True))
