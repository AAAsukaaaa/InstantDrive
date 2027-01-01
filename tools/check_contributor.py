"""Check the dense-scene regression records shipped with v0.3.0. Standard library only."""

import argparse
import csv
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "docs/benchmarks/v0.3.0"
LIMIT = 131071
EXACT = {"forward_rgb", "exit_t_bits", "ordinal", "loss_gradient", "bg_gradient"}


def rows(root, name):
    with (root / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check_first(root):
    data = rows(root, "first_step_summary.csv")
    fields = {r["field"] for r in data}
    pairs = {"17_17": 8, "17_31": 16, "31_31": 8}
    required = {(k, p) for k in fields for p in pairs}
    if len(fields) != 26 or not EXACT <= fields or len(data) != len(required):
        raise ValueError("Expected 26 fields for all three comparisons")
    for r in data:
        k = r["field"]
        p = r["comparison"]
        required.remove((k, p))
        if int(r["pairs"]) != pairs[p] or not 0 <= int(r["changed"]) <= int(r["values"]):
            raise ValueError((k, p, "unexpected sample count"))
        for name in ("max_abs", "max_rel_l2", "max_rms"):
            value = float(r[name])
            if not math.isfinite(value) or value < 0 or (k in EXACT and value != 0):
                raise ValueError((k, p, name))
        if k in EXACT and int(r["changed"]):
            raise ValueError((k, p, "unexpected change"))
    print("First step: 26 fields, 32 comparisons, exact RGB, T bits, ordinal and two image gradients")


def check_trace(root):
    trials = rows(root, "full_summary.csv")
    todo = {(s, p) for s in ("295", "731", "779") for p in ("quality", "laptop")}
    todo.update({("066", "quality"), ("scene-0655", "quality")})
    keys = [
        "ordinal_mismatches",
        "outside_tile_range",
        "mismatched_ordinals",
        "mismatched_t_bits",
        "finite_faults",
    ]
    updates = pixels = high = 0
    for row in trials:
        scene = row["scene"]
        profile = row["profile"]
        todo.remove((scene, profile))
        wanted = 16000 if profile == "laptop" else 41400
        peak = int(row["peak_ordinal"])
        first = int(row["first_step_max"])
        count = int(row["steps_past_old_limit"])
        if not (
            int(row["updates"]) == wanted
            and 0 <= first <= peak <= int(row["peak_candidates"])
            and peak < 2147483647
            and int(row["all_pixels"]) >= int(row["high_pixels"]) >= count
            and 0 <= count <= wanted
            and (peak >= LIMIT) == (count > 0) == bool(row["new_first_crossing"])
            and 0 <= float(row["reload_mae"]) < 1e-4
            and not any(int(row[key]) for key in keys)
        ):
            raise ValueError((scene, profile, "failed trace checks"))
        if count and not (1 <= int(row["new_first_crossing"]) <= wanted):
            raise ValueError((scene, profile, "invalid first crossing"))
        if row["old_overflow"] == "True" and int(row["old_raw_at_cross"]) < LIMIT:
            raise ValueError((scene, "invalid legacy overflow"))
        updates += wanted
        pixels += int(row["all_pixels"])
        high += int(row["high_pixels"])
        print(scene, profile, "first", first, "peak", peak, "updates at or over old limit", count)
    if todo or not high:
        raise ValueError("Incomplete dense-scene coverage")
    print(f"Checked {updates:,} commits, {pixels:,} pixels, {high:,} at or beyond the old limit")


def check_reference(root):
    data = rows(root, "wide_reference.csv")
    runs = {("full0", "full1"), ("compact0", "compact1"), ("full0", "compact0"), ("full0", "compact1")}
    fields = {r["field"] for r in data}
    required = {(a, b, k) for a, b in runs for k in fields}
    if len(fields) != 26 or not EXACT <= fields or len(data) != len(required):
        raise ValueError("Incomplete full-width reference comparison")
    for r in data:
        k = r["field"]
        required.remove((r["a"], r["b"], k))
        if k in EXACT and (int(r["neq"]) or float(r["max_abs"])):
            raise ValueError((k, "reference mismatch"))
        for name in ("max_abs", "rel_l2", "rms"):
            if not math.isfinite(float(r[name])):
                raise ValueError((k, name))
    print("High ordinal: all four reference comparisons passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    root = parser.parse_args().root
    check_first(root)
    check_trace(root)
    check_reference(root)


if __name__ == "__main__":
    main()
