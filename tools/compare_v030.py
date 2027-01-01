"""Recompute matched v0.3.0 measurements from the released CSVs. Standard library only."""

from __future__ import annotations

import argparse
import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "docs/benchmarks/v0.3.0"
NEW = "v0.3.0"
OLD = "v0.2.0"
SERVER = "server-6cam"
NUSCENES = tuple(
    "scene-" + number
    for number in ["0061", "0103", "0553", "0655", "0757", "0796", "0916", "1077", "1094", "1100"]
)
METRICS = ("psnr", "dynamic_psnr", "static_psnr", "human_psnr", "ssim_y", "lpips_alex", "depth_mae_m")


def expected(device):
    """An omitted pair or a duplicated run must never improve the average."""
    for scene in ("000", "066"):
        if device == "4090":
            for mode in ("quality", "turbo", "speed"):
                for seed in range(3):
                    for version in (OLD, NEW):
                        yield "release", scene, mode, seed, version
            for mode in ("packed", "raw"):
                for seed in range(3):
                    yield "storage", scene, mode, seed, NEW
            for seed in range(3, 10):
                for version in (OLD, NEW):
                    yield "supplement", scene, "turbo", seed, version
            for mode in ("quality8", "fast960"):
                yield "options", scene, mode, 0, NEW
            for mode in ("turbo", "speed"):
                yield "common", scene, mode, 0, NEW
        else:
            for mode in ("turbo", "speed"):
                for version in (OLD, NEW):
                    yield "waymo", scene, mode, 0, version
            yield "cold", scene, "turbo", 0, NEW
            for seed in range(1, 10):
                for version in (OLD, NEW):
                    yield "supplement", scene, "turbo", seed, version
    for scene in NUSCENES:
        yield "surround", scene, "turbo", 0, NEW
        if device == "4090":
            yield "full", scene, "quality", 0, NEW
            for seed in range(3):
                for version in (SERVER, NEW):
                    yield "release", scene, "quality-warm", seed, version
    for scene in ("295", "731", "779"):
        if device == "4090":
            for mode in ("quality-warm", "laptop"):
                yield "bugs", scene, mode, 0, NEW
            yield "dense_turbo", scene, "turbo", 0, NEW
        else:
            for mode in ("turbo", "laptop"):
                yield "dense", scene, mode, 0, NEW


def validate_measurements(row):
    """Check cumulative timings, memory, exact image storage and projected depth coverage."""
    train, saved, process = (float(row[k]) for k in ("train_s", "save_s", "process_s"))
    original_server = row["version"] == SERVER
    layers = saved if original_server else float(row["layers_s"])
    if not (
        0 < train <= saved <= layers <= process < math.inf
        and math.isclose(float(row["us_per_step"]), train * 1e6 / int(row["steps"]), abs_tol=5e-5)
        and 0 < float(row["peak_allocated_mib"]) <= float(row["peak_reserved_mib"]) < math.inf
    ):
        raise ValueError("Inconsistent training time or memory measurements")
    if not original_server:
        packed = int(row["packed_frames"])
        warm = 1298 if row["profile"] in ("quality-warm", "laptop") else 0
        if not (
            0 <= packed == int(row["checked_rgb_frames"]) <= int(row["views"])
            and int(row["warmup_views"]) == warm
            and int(row["train_views"]) >= int(row["updates"])
        ):
            raise ValueError("Missing RGB verification or inconsistent training views")
    if row["gpu"] == "4060":
        if not (
            process <= float(row["through_verify_s"]) < math.inf
            and 0 < int(row["board_peak_mib"]) <= 8192
            and 0 <= int(row["board_free_low_mib"]) < 8192
        ):
            raise ValueError("Invalid laptop launch time or memory measurement")
    else:
        covered, total = int(row["covered"]), int(row["targets"])
        if not (
            0 < covered <= total
            and math.isclose(covered / total, float(row["coverage"]), abs_tol=1e-8)
            and 0 <= float(row["depth_mae_m"]) <= float(row["depth_rmse_m"]) < math.inf
        ):
            raise ValueError("Inconsistent projected depth measurements")


def read_rows(path, device):
    remaining = set(expected(device))
    result = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            suite, scene, mode = row["suite"], row["scene"], row["profile"]
            key = (suite, scene, mode, int(row["seed"]), row["version"])
            if key not in remaining or row["gpu"] != device:
                raise ValueError(f"Unexpected or duplicate record in {path}: {key}")
            remaining.remove(key)
            cameras = 6 if scene in NUSCENES else 5
            width, steps = (640, 16000) if mode == "laptop" else (960, 41400)
            views = cameras * int(row["frames"])
            if not (
                int(row["width_px"]) == width
                and int(row["steps"]) == int(row["updates"]) == steps
                and int(row["cameras"]) == cameras
                and int(row["views"]) == views > 0
                and int(row["verify_views"]) == 3 * cameras
                and int(row["finite_faults"]) == 0
                and 0 <= float(row["reload_mae"]) < 1e-4
                and (row["version"] == SERVER or int(row["exact_tensors"]) > 0)
            ):
                raise ValueError(f"Failed run checks: {key}")
            validate_measurements(row)
            required = ["psnr", "static_psnr", "dynamic_psnr", "ssim_y", "lpips_alex"]
            if device == "4090":
                required += ["depth_mae_m", "coverage"]
            if int(row["evaluated"]) != views or not all(row[k] for k in required):
                raise ValueError(f"Incomplete evaluation: {key}")
            if any(row[k] and not math.isfinite(float(row[k])) for k in METRICS):
                raise ValueError(f"Nonfinite metric: {key}")
            result[key] = row
    if remaining:
        raise ValueError(f"Missing {len(remaining)} runs including {min(remaining)}")
    return result


def check_cameras(path, records):
    """Check all five views against each matched full-sequence PSNR and image count."""
    cameras = {}
    masks = {}
    with path.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            key = row["scene"], int(row["seed"]), row["version"], int(row["camera"])
            if key in cameras:
                raise ValueError(f"Duplicate camera {key}")
            cameras[key] = row
    for (suite, scene, profile, seed, version), run in records.items():
        if suite not in ("waymo", "release", "supplement") or profile != "turbo":
            continue
        group = [cameras.pop((scene, seed, version, index)) for index in range(5)]
        for index, camera in enumerate(group):
            if not (
                int(camera["width"]) == 960
                and int(camera["height"]) == (640 if index < 3 else 443)
                and camera["frames"] == run["frames"]
                and 0 <= int(camera["dynamic_pixels"]) <= int(camera["pixels"])
                and 0 <= int(camera["human_pixels"]) <= int(camera["pixels"])
                and int(camera["pixels"]) == 960 * int(camera["height"]) * int(run["frames"])
            ):
                raise ValueError((scene, seed, index, "camera coverage"))
            coverage = camera["dynamic_pixels"], camera["human_pixels"]
            if masks.setdefault((scene, index), coverage) != coverage:
                raise ValueError((scene, seed, index, "inconsistent mask counts"))
        for key in ("psnr", "dynamic_psnr", "static_psnr", "human_psnr"):

            def pixels(c, key=key):
                total = int(c["pixels"])
                if key == "psnr":
                    return total
                if key == "static_psnr":
                    return total - int(c["dynamic_pixels"])
                return int(c[key.split("_")[0] + "_pixels"])

            if any(pixels(c) < 0 or bool(c[key]) != bool(pixels(c)) for c in group):
                raise ValueError((scene, seed, key, "mask mismatch"))
            count = sum(pixels(c) for c in group)
            if not count:
                if run[key]:
                    raise ValueError((scene, seed, key, "unexpected metric without mask"))
                continue
            mse = sum(pixels(c) * 10 ** (-float(c[key]) / 10) for c in group if pixels(c)) / count
            if not math.isclose(-10 * math.log10(mse), float(run[key]), abs_tol=2e-5):
                raise ValueError((scene, seed, key, "inconsistent pooled PSNR"))
        # SSIM pools valid 11x11 windows. Side cameras have fewer than the front cameras.
        windows = [(int(c["width"]) - 10) * (int(c["height"]) - 10) * int(c["frames"]) for c in group]
        pooled = sum(w * float(c["ssim_y"]) for c, w in zip(group, windows)) / sum(windows)
        lpips = statistics.mean(float(c["lpips_alex"]) for c in group)
        for metric, value in (("ssim_y", pooled), ("lpips_alex", lpips)):
            if not math.isclose(value, float(run[metric]), abs_tol=2e-6):
                raise ValueError((scene, seed, metric, "inconsistent pooled score"))
    if cameras:
        raise ValueError(f"Unmatched camera measurements in {path}")


def comparison(rows):
    for key, after in rows.items():
        suite, scene, mode, seed, version = key
        if version != NEW or suite not in ("release", "waymo", "supplement"):
            continue
        dataset = "nuScenes" if scene in NUSCENES else "Waymo"
        before = rows[suite, scene, mode, seed, SERVER if dataset == "nuScenes" else OLD]
        for column in (
            "card",
            "views",
            "steps",
            "width_px",
            "cameras",
            "evaluated",
            "actors",
            "initial_points",
            "dynamic_points",
            "train_views",
            "targets",
            "input_cache",
        ):
            # The earlier six-camera trainer predates the optional prepared-input cache.
            if column == "input_cache" and before["version"] == SERVER and not before[column]:
                if after[column] != "off":
                    raise ValueError(f"Unexpected cache on six-camera comparison: {key}")
                continue
            if before[column] != after[column]:
                raise ValueError(f"Mismatched {column}: {key}")
        yield (dataset, scene, mode, suite), (before, after)


def summarize(pairs, aggregate):
    old, new = zip(*pairs)
    t0, t1 = [aggregate(float(r["train_s"]) for r in sample) for sample in (old, new)]
    values = [str(len(pairs)), f"{t0:.3f}", f"{t1:.3f}", f"{(t1 / t0 - 1) * 100:+.2f}"]
    for k in METRICS:
        deltas = [float(b[k]) - float(a[k]) for a, b in pairs if a[k] and b[k]]
        values.append(f"{statistics.mean(deltas):+.6f}" if deltas else "-")
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--gpu", choices=("4090", "4060"), help="Read only one board")
    args = parser.parse_args()
    devices = [args.gpu] if args.gpu else ["4090", "4060"]
    for device in devices:
        if not (args.root / f"rtx{device}.csv").is_file():
            parser.error(f"Missing rtx{device}.csv. Use --gpu to verify a single device.")
    print("gpu dataset scene mode pairs old_s new_s change_pct", *("d_" + k for k in METRICS))
    for device in devices:
        rows = read_rows(args.root / f"rtx{device}.csv", device)
        check_cameras(args.root / f"rtx{device}-cameras.csv", rows)
        matched = defaultdict(list)
        totals = defaultdict(list)
        for (dataset, scene, mode, suite), pair in comparison(rows):
            if suite != "supplement":
                matched[dataset, scene, mode].append(pair)
                totals[dataset].append(pair)
            if mode == "turbo":
                seed = int(pair[0]["seed"])
                for n in (3, 10):
                    if seed < n:
                        label = f"turbo-all-{n}"
                        matched[dataset, scene, label].append(pair)
                        totals["Waymo-" + label].append(pair)
        for key, pairs in sorted(matched.items()):
            print(device, *key, *summarize(pairs, statistics.median))
        for dataset, pairs in sorted(totals.items()):
            print(device, dataset, "all mean", *summarize(pairs, statistics.mean))
        views = sum(int(r["evaluated"]) for r in rows.values())
        print(f"{device}: checked {len(rows)} runs and {views:,} views")


if __name__ == "__main__":
    main()
