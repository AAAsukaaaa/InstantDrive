"""Small regression cases. No Waymo files, templates or GPU needed."""

import gzip
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from instantdrive.checkpoint import output_shapes
from instantdrive.profiles import COMMON, PROFILES, choose_profile, optimizer, scene_budget, use_packed_rgb
from instantdrive.waymo import (
    actors,
    allocate_vehicle_points,
    calibration,
    mask_folder,
    pack_rays,
    project_frame,
    resolve_scene,
)


def track(kind, distance, timesteps=(0, 1)):
    pose = np.tile(np.eye(4), (2, 1, 1))
    pose[1, 0, 3] = distance
    return {
        "class_name": kind,
        "frame_annotations": {
            "frame_idx": timesteps,
            "obj_to_world": pose.tolist(),
            "box_size": [[2.0, 1.0, 1.0]] * 2,
        },
    }


class Inputs(unittest.TestCase):
    def setUp(self):
        self.work = tempfile.TemporaryDirectory()
        self.addCleanup(self.work.cleanup)
        self.path = Path(self.work.name) / "066"
        for sub in (
            "images",
            "lidar",
            "sky_masks",
            "dynamic_masks/all",
            "intrinsics",
            "extrinsics",
            "ego_pose",
            "instances",
        ):
            (self.path / sub).mkdir(parents=True)
        self.write_tracks({})

    def write_tracks(self, data):
        (self.path / "instances" / "instances_info.json").write_text(json.dumps(data), encoding="utf-8")

    def test_cache_invalidation(self):
        from instantdrive.input_cache import signature

        args = SimpleNamespace(
            input=self.path,
            seed=0,
            width=960,
            decode="fast",
            vehicle_cap=2200,
            deform_cap=1024,
            adaptive_vehicles=True,
            matte_rays=12288,
            matte_weight=0.005,
        )
        start = signature(args)
        self.assertEqual(signature(args), start)
        args.seed = 7
        self.assertNotEqual(signature(args), start)
        args.seed = 0
        f = self.path / "images" / "000_1.jpg"
        f.write_bytes(b"changed")
        after = signature(args)
        self.assertNotEqual(after, start)
        np.save(self.path / "camera_poses.npy", np.eye(4))
        self.assertNotEqual(signature(args), after)
        after = signature(args)
        f.write_bytes(b"changed size")
        self.assertNotEqual(signature(args), after)

    def test_direct_scene_and_dataset_root(self):
        self.assertEqual(resolve_scene(self.path), self.path.resolve())
        self.assertEqual(resolve_scene(self.path.parent, "066"), self.path.resolve())
        self.assertEqual(resolve_scene(self.path, "66"), self.path.resolve())
        with self.assertRaises(ValueError):
            resolve_scene(self.path.parent, "../066")
        with self.assertRaises(FileNotFoundError):
            resolve_scene(self.path.parent, "000")

    def test_mask_priority(self):
        self.assertEqual(mask_folder(self.path).name, "dynamic_masks")
        (self.path / "fine_dynamic_masks" / "all").mkdir(parents=True)
        self.assertEqual(mask_folder(self.path).name, "fine_dynamic_masks")

    def test_shared_evaluation_grid(self):
        # Rounding 886 / 4 to 222 and scaling back to 640 would give 296.
        Image.new("RGB", (1920, 886)).save(self.path / "images" / "000_3.jpg")
        legacy = {"width": 480, "height": 222, "id": 3}
        camera = dict(legacy, source_wh=[1920, 886])
        self.assertEqual(output_shapes([camera]), [(480, 222)])
        self.assertEqual(output_shapes([camera], 640), [(640, 295)])
        self.assertEqual(output_shapes([legacy], 640, self.path), [(640, 295)])
        self.assertEqual(output_shapes([legacy], 640), [(640, 296)])
        with self.assertRaises(ValueError):
            output_shapes([camera], 641)
        with self.assertRaises(ValueError):
            output_shapes([dict(camera, source_wh=[0, 886])], 640)

    def test_actual_side_height_and_coordinates(self):
        Image.new("RGB", (1920, 886)).save(self.path / "images" / "000_3.jpg")
        np.savetxt(self.path / "extrinsics" / "3.txt", np.eye(4))
        np.savetxt(self.path / "intrinsics" / "3.txt", [1200, 1200, 960, 443, 0, 0, 0, 0, 0])
        wh, k, _, transform, wh0 = calibration(self.path, 3, 0.5)
        self.assertEqual(wh0, (1920, 886))
        self.assertEqual(wh, (960, 443))
        np.testing.assert_allclose(k[:2, 2], [480, 221.5])
        np.testing.assert_allclose(transform[:3, 2], [1, 0, 0])

    def test_track_gaps_and_nonrigid_fallback(self):
        self.write_tracks(
            {
                "3": track("Vehicle", 2, (0, 2)),
                "4": track("Vehicle", 1),
                "6": track("Pedestrian", 0.6),
                "8": track("Cyclist", 1),
            }
        )
        nodes, _ = actors(self.path, 3, np.eye(4), None)
        self.assertEqual(list(nodes), [3, 6, 8])
        self.assertEqual(nodes[3]["node"], "RigidNodes")
        self.assertEqual(nodes[6]["node"], "DeformableNodes")
        self.assertEqual(nodes[8]["node"], "DeformableNodes")
        np.testing.assert_array_equal(nodes[3]["valid"], [True, False, True])
        self.write_tracks({"1": track("Vehicle", 2, (0, 0))})
        with self.assertRaises(ValueError):
            actors(self.path, 3, np.eye(4), None)

    def test_compressed_lidar_and_nearest_surface(self):
        import torch

        pts = np.zeros((3, 14), np.float32)
        pts[:, 3:6] = [[0, 0, 4], [0, 0, 1], [1, 1, 1]]
        (self.path / "lidar" / "000.bin").write_bytes(pts.tobytes())
        (self.path / "lidar" / "001.bin.gz").write_bytes(gzip.compress(pts.tobytes()))
        c = SimpleNamespace(
            k=np.eye(3, dtype=np.float32),
            cam_to_worlds=torch.eye(4).repeat(2, 1, 1),
            WIDTH=2,
            HEIGHT=2,
            depth=np.empty((2, 2, 2), np.float32),
            rgb=np.ones((2, 2, 2, 3), np.uint8),
            mask_bits=np.zeros((2, 2, 2), np.uint8),
        )
        c.mask_bits[:, 1, 1] = 1
        for frame in (0, 1):
            result = project_frame(self.path, frame, np.eye(4, dtype=np.float32), [c], {}, 42)
            self.assertEqual(result[3], [3, 3, 2])
            np.testing.assert_array_equal(result[0], [[0, 0, 1]])
            self.assertEqual(c.depth[frame, 0, 0], 1.0)


class Resources(unittest.TestCase):
    def test_importing_schedule_does_not_load_cuda(self):
        import subprocess
        import sys

        subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys; from instantdrive.engine import options, schedule; "
                    "assert '_instantdrive' not in sys.modules"
                ),
            ],
            check=True,
        )

    def test_explicit_arch_does_not_probe_device(self):
        import os
        from unittest.mock import patch

        from instantdrive.__main__ import parser
        from instantdrive.build import _target_arch

        cli = parser().parse_args(["build", "--arch", "8.9"])
        toolkit = SimpleNamespace(version=SimpleNamespace(cuda="12.8"))
        with patch.dict(os.environ, TORCH_CUDA_ARCH_LIST="8.0"):
            self.assertEqual(_target_arch(toolkit, cli.arch), "8.9")
            self.assertEqual(os.environ["TORCH_CUDA_ARCH_LIST"], "8.9")
            for invalid in ("", "7.5", "8", "8.9;9.0", "8.9+PTX", "8,9"):
                with self.assertRaises(ValueError):
                    _target_arch(toolkit, invalid)
            toolkit.version.cuda = None
            with self.assertRaises(RuntimeError):
                _target_arch(toolkit, "8.9")

    def test_quality_full_resolution_switch(self):
        from unittest.mock import patch

        from instantdrive.__main__ import parser
        from instantdrive.profiles import configure

        modes = [
            (name, full)
            for name in ("quality", "quality8", "fast960", "turbo960")
            for full in (False, True)
        ]
        for name, full in modes:
            with (
                self.subTest(profile=name, full=full),
                patch("instantdrive.profiles.available_mib", return_value=(22500, 24576)),
            ):
                cmd = ["train", "--data", "example", "-o", "run", "--profile", name]
                args = parser().parse_args(cmd + (["--full-resolution"] if full else []))
                configure(args)
                self.assertEqual((args.width, args.steps), (960, 41400))
                if name in ("fast960", "turbo960"):
                    scene_budget(args, {"tracks": [{"points": 100}]})
                settings = optimizer(args)
                warmup = not full and name in ("quality", "quality8")
                self.assertEqual(settings.res_downscales, [2.0] if warmup else [])
                self.assertEqual(settings.res_downscale_until_iter, [650] if warmup else [])
                self.assertEqual(settings.iterations, 41401)

    def test_native_profiles(self):
        for name in ("quality8", "fast960", "turbo960"):
            self.assertEqual(PROFILES[name]["steps"], 41400)
            self.assertEqual(PROFILES[name]["width"], 960)
        self.assertEqual(PROFILES["quality8"]["cutover"], PROFILES["quality"]["cutover"])

    def test_vehicle_points(self):
        data = {7: 3200000, 2: 1, 10: 4600, 3: 0, 4: 9111, 5: 8051, 6: 38000}
        for cap in [1, 2000, 4000, 6600]:
            result = allocate_vehicle_points(data, cap)
            self.assertEqual(sum(result.values()), sum(min(n, cap) for n in data.values()))
            self.assertEqual(result[2], 1)
            self.assertEqual(result[3], 0)
            self.assertTrue(all(0 <= x <= min(6600, data[i]) for i, x in result.items()))
            self.assertGreaterEqual(result[7], result[10])
        self.assertEqual(allocate_vehicle_points({}, 2000), {})

    def test_packed_rays(self):
        depth = np.array([[0, 1, 2, -1], [np.inf, 3, 82, np.nan]], np.float32)
        labels = np.array([[1, 0, 2, 4], [0, 0, 3, 6]], np.uint8)
        rays, count, active = pack_rays(depth, labels, 20, 13)
        self.assertTrue(active)
        self.assertEqual(count, 3)
        self.assertEqual(set(rays[:count, 0]), {1, 2, 5})
        self.assertEqual(rays.dtype, np.int32)
        np.testing.assert_equal(rays[:count, 1].view(np.float32), depth.ravel()[rays[:count, 0]])
        np.testing.assert_equal(rays[count:, 1].view(np.float32), (labels.ravel()[rays[count:, 0]] & 2) > 0)
        self.assertEqual(len(rays), 11)
        subset, _, _ = pack_rays(depth, labels, 4, 13)
        self.assertEqual(len(set(subset[count:, 0])), 4)
        np.testing.assert_equal(subset, pack_rays(depth, labels, 4, 13)[0])
        empty, count, active = pack_rays(np.zeros_like(depth), np.zeros_like(labels), 8, 13)
        self.assertFalse(active)
        self.assertEqual(empty.shape, (0, 2))
        self.assertEqual(count, 0)

    def test_actor_scale_argument(self):
        import argparse

        from instantdrive.__main__ import _actor_scale, parser

        required = ["train", "--data", "root", "-o", "out"]
        self.assertIsNone(parser().parse_args(required).max_actor_scale)
        for x in ["0.001", "0.65", "1", "2.25", "1000"]:
            args = parser().parse_args([*required, "--max-actor-scale", x])
            self.assertEqual(args.max_actor_scale, float(x))
        for x in ["-0.35", "0", "1e-10", "nan", "inf", "1001"]:
            with self.assertRaises(argparse.ArgumentTypeError):
                _actor_scale(x)

    def test_lossless_target_memory_selection(self):
        meta = {"frames": 199, "cameras": [{"width": 960, "height": 640}] * 5}
        small = SimpleNamespace(profile="turbo960", total_mib=8188, free_mib=6400)
        large = SimpleNamespace(profile="turbo960", total_mib=24576, free_mib=20000)
        self.assertTrue(use_packed_rgb(small, meta))
        self.assertFalse(use_packed_rgb(large, meta))
        large.free_mib = 9000
        self.assertTrue(use_packed_rgb(large, meta))
        small.rgb_storage = "raw"
        self.assertFalse(use_packed_rgb(small, meta))
        large.rgb_storage = "packed"
        large.free_mib = 20000
        self.assertTrue(use_packed_rgb(large, meta))
        self.assertFalse(use_packed_rgb(SimpleNamespace(profile="quality"), meta))

    def test_scene_budget(self):
        for n, mode in [(1, "open"), (60, "busy")]:
            args = SimpleNamespace(**PROFILES["fast960"], free_mib=6000)
            meta = {"tracks": [{"points": 1500} for _ in range(n)]}
            scene_budget(args, meta)
            self.assertEqual(args.budget_mode, mode)
            self.assertEqual(args.steps, 41400)
            self.assertEqual(args.width, 960)
            self.assertEqual(args.warmup, 0)
            self.assertLessEqual(meta["seed_points"] + 1500 * n, args.capacity // 2)
            self.assertLessEqual(args.initial_capacity, args.capacity // 2)

    def test_turbo_budget_and_coverage(self):
        for n, size, free, mode in [
            (1, 1500, 6000, "open"),
            (60, 2300, 6200, "busy"),
            (1, 1500, 5350, "open"),
            (8, 3999, 5100, "open"),
            (8, 4000, 5499, "busy"),
            (101, 3000, 6700, "busy"),
        ]:
            args = SimpleNamespace(
                **dict(COMMON, **PROFILES["turbo960"]), profile="turbo960", free_mib=free
            )
            meta = {"tracks": [{"points": size} for _ in range(n)]}
            scene_budget(args, meta)
            opt = optimizer(args)
            self.assertEqual(args.budget_mode, mode)
            self.assertEqual((args.width, args.steps, args.warmup), (960, 41400, 0))
            self.assertEqual(args.static_bounds, int(mode == "open"))
            self.assertEqual(args.memory_limited, mode == "open" and free < 5500)
            if args.memory_limited:
                self.assertLessEqual(args.capacity, 2_880_000)
            self.assertGreaterEqual(args.tint_knots, 2)
            self.assertLessEqual(args.tint_knots * n * size, 18_000_000)
            self.assertLessEqual(args.initial_capacity, args.capacity // 2)
            self.assertLessEqual(meta["seed_points"] + n * size, args.capacity // 2)
            self.assertEqual(opt.iterations, 41401)
            self.assertEqual(opt.res_downscales, [])
            self.assertGreater(opt.dssim_every, 1)
            self.assertGreaterEqual(opt.direct_from, args.cutover)
            self.assertLess(opt.direct_from, 41400)
            self.assertGreater(opt.direct_gain, 0)
            self.assertEqual(len(opt.sh_degree_iterations), 3)
            if n == 1 and mode == "open":
                self.assertGreater(opt.direct_contrast, 0)
            if n == 60:
                self.assertGreaterEqual(opt.sh_degree_iterations[-1], 600)
                self.assertGreater(args.separate_until, 0)
                self.assertGreater(args.mix_every, 0)

    def test_cached_targets_match_camera_order_and_detect_bad_offsets(self):
        from instantdrive.targets import Targets

        meta = {"frames": 2, "cameras": [{"width": 8, "height": 7} for _ in range(5)]}
        index = np.array([[i, 0, i % 2] for i in range(10)], dtype=np.int32)
        rays = np.zeros((55, 2), dtype=np.int32)
        rays[:10, 0] = 10 + np.cumsum(index[:, 0]) - index[:, 0]
        data = Targets(np.zeros(3, np.float32), index, np.zeros(40, np.uint8), rays)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            data.store(folder)
            copy = Targets.read(folder, meta)
            for key, value in vars(data).items():
                self.assertTrue(np.array_equal(value, getattr(copy, key)))
            copy.rays[3, 0] = -1
            with self.assertRaisesRegex(ValueError, "offsets"):
                copy.validate(meta)
            data.bits = data.bits[:-1]
            with self.assertRaisesRegex(ValueError, "label table"):
                data.validate(meta)

    def test_seed_cache_scoped_to_draw_parameters(self):
        from unittest.mock import patch

        from instantdrive.seeds import prepared_seeds

        xyz = np.random.default_rng(4).random((1500, 3)).astype(np.float32)
        rgb = np.zeros(xyz.shape, np.uint8)

        def draw(meta, p, c):
            m = min(len(p), meta["seed_points"])
            meta.update(aabb=[[0.0] * 3, [1.0] * 3], seed_points=m)
            return meta, p[:m], c[:m]

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("instantdrive.seeds.draw", side_effect=draw) as sampler,
        ):
            entry = Path(tmp)
            args = {"seed": 0, "seed_points": 1400, "voxel_m": 0.04}

            def check(mode, **kwargs):
                result, status = prepared_seeds(dict(args, **kwargs), xyz, rgb, entry)
                self.assertEqual(status, mode)
                n = result[0]["seed_points"]
                np.testing.assert_array_equal(result[1], xyz[:n])
                np.testing.assert_array_equal(result[2], rgb[:n])

            check("created")
            check("hit")
            next(entry.glob("seeds-*.npz")).write_bytes(b"bad")
            check("created")
            check("created", voxel_m=0.042)
            check("created", seed_points=1300)
            check("created", seed=1)
            check("hit")
            self.assertEqual(sampler.call_count, 5)

    def test_speed_priority_keeps_full_views_and_tracks(self):
        for n, expected in [(1, "open"), (60, "busy")]:

            def settings(fast, count=n):
                args = SimpleNamespace(
                    **dict(COMMON, **PROFILES["turbo960"]),
                    profile="turbo960",
                    free_mib=6000,
                    speed_priority=fast,
                )
                meta = {"tracks": [{"points": 1500} for _ in range(count)]}
                scene_budget(args, meta)
                self.assertEqual(meta["seed_points"], args.points)
                return args

            normal, fast = settings(False), settings(True)
            for variant in (normal, fast):
                self.assertTrue(variant.pack_rgb)
                self.assertTrue(0.25 <= variant.fit_box < 1.0)
                self.assertTrue(0.1 <= variant.box_until <= 0.95)
            opt = optimizer(fast)
            self.assertEqual(fast.budget_mode, expected)
            self.assertEqual((fast.width, fast.steps, fast.warmup), (960, 41400, 0))
            self.assertEqual(fast.tint_knots, normal.tint_knots)
            self.assertEqual(opt.iterations, 41401)
            self.assertEqual(opt.res_downscales, [])
            self.assertEqual(len(opt.sh_degree_iterations), 3)
            self.assertGreaterEqual(opt.direct_from, fast.cutover)
            self.assertLessEqual(fast.initial_capacity, fast.capacity // 2)
            self.assertLess(fast.points, normal.points)
            self.assertLess(fast.capacity, normal.capacity)
            self.assertGreaterEqual(fast.sh_period, normal.sh_period)

    def test_memory_tiers(self):
        self.assertEqual(choose_profile(20000), "quality")
        self.assertEqual(choose_profile(6000), "laptop")
        self.assertEqual(choose_profile(3600), "compact")
        with self.assertRaises(RuntimeError):
            choose_profile(1000)
        for p in PROFILES.values():
            self.assertLess(p["points"], p["capacity"] // 2)
            self.assertLessEqual(p["initial_capacity"], p["capacity"] // 2)
            self.assertGreaterEqual(p["steps"], 1600)


if __name__ == "__main__":
    unittest.main()
