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
                and 0 < float(row["train_s"]) <= float(row["process_s"])
                and (mode in ("quality-warm", "laptop") or int(row["warmup_views"]) == 0)
                and (row["version"] == SERVER or int(row["exact_tensors"]) > 0)
            ):
                raise ValueError(f"Failed run checks: {key}")
            if suite != "cold":
                required = ["psnr", "ssim_y", "lpips_alex"]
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


def comparison(rows):
    for key, after in rows.items():
        suite, scene, mode, seed, version = key
        if version != NEW or suite not in ("release", "waymo", "supplement"):
            continue
        dataset = "nuScenes" if scene in NUSCENES else "Waymo"
        before = rows[suite, scene, mode, seed, SERVER if dataset == "nuScenes" else OLD]
        for column in ("card", "views", "steps", "width_px", "cameras", "evaluated"):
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
    devices = (
        [args.gpu]
        if args.gpu
        else [gpu for gpu in ("4090", "4060") if (args.root / f"rtx{gpu}.csv").exists()]
    )
    if not devices:
        parser.error(f"No benchmark CSVs in {args.root}")
    print("gpu dataset scene mode pairs old_s new_s change_pct", *("d_" + k for k in METRICS))
    for device in devices:
        rows = read_rows(args.root / f"rtx{device}.csv", device)
        matched = defaultdict(list)
        totals = defaultdict(list)
        for (dataset, scene, mode, suite), pair in comparison(rows):
            if suite != "supplement":
                matched[dataset, scene, mode].append(pair)
                totals[dataset].append(pair)
            if device == "4090" and mode == "turbo":
                matched[dataset, scene, "turbo-all-10"].append(pair)
                totals["Waymo-turbo-all-10"].append(pair)
        for key, pairs in sorted(matched.items()):
            print(device, *key, *summarize(pairs, statistics.median))
        for dataset, pairs in sorted(totals.items()):
            print(device, dataset, "all mean", *summarize(pairs, statistics.mean))
        views = sum(int(r["evaluated"]) for r in rows.values())
        print(f"{device}: checked {len(rows)} runs and {views:,} views")


if __name__ == "__main__":
    main()
