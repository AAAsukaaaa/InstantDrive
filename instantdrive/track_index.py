"""Track lookup for the layer folder and the interactive editor."""

import csv

import numpy as np


def candidate_views(state, poses, active, *, per_camera=1):
    """Rank projected centers. A point inside the frustum can still be occluded."""
    points = poses[:, :3, 3].numpy()
    timeline = active.numpy()
    result = []
    for c, camera in enumerate(state["cameras"]):
        if "K" not in camera:
            continue
        view = state["tensors"]["view"][c :: len(state["cameras"])].numpy()
        xyz = np.einsum("ni,nij->nj", points, view[:, :3, :3]) + view[:, 3, :3]
        k = np.asarray(camera["K"])
        uvz = xyz @ k.T
        z = uvz[:, 2]
        uv = uvz[:, :2] / np.maximum(z[:, None], 0.01) / [camera["width"], camera["height"]]
        margin = np.minimum(uv, 1.0 - uv).min(axis=1)
        inside = timeline & (z > 0.2) & (margin >= 0)
        if not inside.any():
            continue
        score = np.where(inside, k[0, 0] * (0.18 + np.clip(margin, 0, 0.2)) / np.maximum(z, 0.2), -1)
        # Prefer different moments when asking for more than one preview.
        span = max(1, int(np.count_nonzero(inside)) // (2 * per_camera))
        for _ in range(per_camera):
            frame = int(np.argmax(score))
            if score[frame] < 0:
                break
            result.append((float(score[frame]), frame, c))
            score[max(0, frame - span + 1) : frame + span] = -1
    return sorted(result, reverse=True)


def best_view(state, poses, active):
    candidates = candidate_views(state, poses, active)
    return candidates[0][1:] if candidates else None


def frame_ranges(active):
    """Human-readable inclusive ranges, preserving gaps and single-frame tracks."""
    edges = np.flatnonzero(np.diff(np.r_[False, np.asarray(active, dtype=bool), False]))
    return " ".join(f"{a}..{b - 1}" for a, b in edges.reshape(-1, 2))


def write_index(path, state, records, timeline):
    """This derived CSV is an index only. Import always uses the authoritative layer files."""
    fields = [
        "id",
        "kind",
        "node",
        "points",
        "enabled",
        "active_frames",
        "frame_ranges",
        "preview_frame",
        "preview_camera",
        "ply",
        "trajectory",
        "temporal_rgb",
        "deformation",
    ]
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for i, record in enumerate(records):
            valid = timeline[:, i]
            frame, cam = best_view(state, state["tensors"]["poses"][:, i], valid) or (None, None)
            writer.writerow(
                {
                    **record,
                    "active_frames": int(valid.sum()),
                    "frame_ranges": frame_ranges(valid),
                    "preview_frame": frame,
                    "preview_camera": cam,
                }
            )
