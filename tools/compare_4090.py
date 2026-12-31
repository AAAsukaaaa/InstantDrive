"""Compare the strict 960-pixel trials from the report or a local rerun. Standard library only."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path

RECORDS = Path(__file__).resolve().parents[1] / "docs/benchmarks/rtx4090"
MODES = ("before", "quality", "turbo", "speed")
TIMES = ("training_sec", "wall_sec", "wall_with_layers_sec")
QUALITY = ("psnr", "static_psnr", "dynamic_psnr", "human_psnr", "ssim_y", "lpips_alex")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_run(path, scene, seed, mode):
    train = read(path / "train.json")
    config = read(path / "settings.json")
    verify = read(path / "verify.json")
    render = read(path / "metrics/render.json")
    frames = train["frames"]
    views = render["cameras"]
    expected_profile = "turbo960" if mode in ("turbo", "speed") else "quality"
    valid = (
        train["scene"] == render["scene"] == scene
        and train["training_width"] == config["joint"]["width"] == 960
        and train["updates_verified"] == train["steps"] == 41400
        and train["profile"] == expected_profile
        and bool(config["joint"].get("speed_priority")) == (mode == "speed")
        and config["joint"]["seed"] == seed
        and config["instantgs"]["res_downscales"] == []
        and config["instantgs"]["res_downscale_until_iter"] == []
        and train["finite_faults"] == 0
        and verify["passed"]
        and verify["views"] == 15
        and render["offset_m"] == 0
        and render["frames"] == list(range(frames))
        and train["distinct_views"] == train["all_views"] == frames * 5
        and set(views) == set("01234")
        and all(cam["width"] == 960 and cam["count"] == frames for cam in views.values())
    )
    if not valid:
        raise ValueError(f"{path} does not match the full-resolution protocol")
    values = {key: train.get(key) for key in TIMES}
    scores = render["original_view"]
    values.update({key: scores[key] for key in QUALITY[:-1]})
    values["lpips_alex"] = None
    for lp in (path / "perceptual/lpips.json", path / "metrics/lpips.json"):
        if lp.exists():
            data = read(lp)
            if data["count"] != 5 * frames or data["scene"] != scene:
                raise ValueError(f"Incomplete or mismatched perceptual scores in {lp}")
            values["lpips_alex"] = data["lpips_alex"]
            break
    return values


def records(root):
    table = RECORDS / ("order.csv" if root else "runs.csv")
    with table.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            scene, seed, mode = row["scene"], int(row["seed"]), row["mode"]
            if mode not in MODES:
                continue  # Separate controls use a 649-update warmup.
            if root:
                path = root / f"seed{seed}" / mode / scene
                if not path.exists():
                    continue
                values = read_run(path, scene, seed, mode)
            else:
                if (row["width"], row["updates"], row["warmup_steps"]) != ("960", "41400", "0"):
                    raise ValueError("Mixed schedules in the primary results")
                values = {k: float(row[k]) if row[k] else None for k in TIMES + QUALITY}
            yield scene, seed, mode, values


def pooled(runs, key):
    values = [row[key] for row in runs]
    if any(v is None for v in values):
        return ""
    if not all(math.isfinite(v) for v in values):
        raise ValueError(f"Non-finite {key}")
    fn = statistics.median if key in TIMES else statistics.fmean
    return fn(values)


def summarize(entries):
    groups = {}
    for scene, seed, mode, record in entries:
        runs = groups.setdefault((scene, mode), {})
        if seed in runs:
            raise ValueError(f"Duplicate run for {scene}, {mode}, seed {seed}")
        runs[seed] = record
    if not groups:
        raise ValueError("No strict runs found. Expected seed0/before/000/train.json or similar")
    for scene in sorted({s for s, _ in groups}):
        control = groups.get((scene, "before"), {})
        for mode in MODES:
            if (scene, mode) not in groups:
                continue
            runs = groups[scene, mode]
            if control.keys() != runs.keys():
                raise ValueError(f"{scene} {mode} requires the same seeds as the full-width control")
            times = [pooled(runs.values(), k) for k in TIMES]
            scores = [pooled(runs.values(), k) for k in QUALITY]
            change = 100 * (times[0] / pooled(control.values(), "training_sec") - 1)
            yield [scene, mode, len(runs), *times, change, *scores]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, help="Local experiment directory containing seed0, seed1, etc."
    )
    args = parser.parse_args()
    rows = list(summarize(records(args.root)))
    output = csv.writer(sys.stdout, lineterminator="\n")
    output.writerow(["scene", "mode", "seeds", *TIMES, "training_time_change_pct", *QUALITY])
    for row in rows:
        output.writerow([round(v, 7) if isinstance(v, float) else v for v in row])


if __name__ == "__main__":
    main()
