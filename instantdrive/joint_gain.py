"""Reliability and articulation gates for SMPL residual first and second differences."""

import json
import math
from pathlib import Path

import torch


def trust(obs):
    """A visibility proxy, not a calibrated HMR probability."""
    if not obs["selected"]:
        return 0.0
    height = obs["box"][3] - obs["box"][1]
    if not all(
        math.isfinite(v) and v >= 0 for v in (height, obs["visible"], obs["fraction"], obs["pixels"])
    ):
        raise ValueError("Invalid selected pose observation")
    return (
        min(1.0, max(0.0, obs["visible"]))
        * (min(1.0, obs["fraction"] / 0.34) * min(1.0, height / 116.0) * min(1.0, obs["pixels"] / 560.0))
        ** 0.5
    )


def multiplier(confidence, motion, fps):
    # Weaken penalties on well-supported articulated movement. Preserve
    # more temporal coupling for 2 Hz keyframes with sparse poses.
    floor = 0.18 if fps < 5 else 0.018
    return (floor + 1.15 * (1 - confidence).square() + 0.18 * (1 - motion)).clamp(floor, 1.45)


def articulation(bones, observed, timestamps):
    # Remove pelvis translation and orientation before differencing.
    rot = bones[:, :, 0, :, :3]
    x = (bones[..., 3] - bones[:, :, :1, :, 3]) @ rot
    r = rot.mT[:, :, None] @ bones[..., :3]
    out = torch.zeros_like(x[..., 0])
    # Use consecutive measured pairs. Missing poses copied during initialization
    # must not masquerade as a reliable velocity observation.
    dt = torch.diff(timestamps)[:, None, None].clamp_min(0.001)
    v = torch.linalg.vector_norm(x[1:] - x[:-1], dim=-1) / dt
    w = torch.linalg.vector_norm(r[1:] - r[:-1], dim=(-1, -2)) / (1.41421356 * dt)
    rate = (0.65 * v / 0.86 + 0.35 * w / 2.4).clamp(0, 1)
    rate *= (observed[1:] & observed[:-1]).unsqueeze(-1)
    out[1:] = rate
    out[:-1] = torch.maximum(out[:-1], rate)
    return out


def read_support(root, ids, measured):
    """Reject metadata from other clips or the pre-split frame order."""
    metadata = root / "input_validation.json"
    observations = root / "humanpose/observations.json"
    if not metadata.is_file() or not observations.is_file():
        raise ValueError("--joint-confidence needs timestamps and humanpose/observations.json from --hmr2")
    times = json.loads(metadata.read_text(encoding="utf8")).get("lidar_timestamps_us")
    if not times or len(times) != len(measured) or not all(type(t) is int for t in times):
        raise ValueError("Need one LiDAR timestamp in microseconds per training frame")
    ts = torch.tensor([(t - times[0]) * 1e-6 for t in times], dtype=torch.float32)
    if not torch.all(torch.diff(ts) > 0):
        raise ValueError("Need increasing training timestamps")
    index = {int(v): j for j, v in enumerate(ids)}
    obs = json.loads(observations.read_text(encoding="utf8"))
    confidence = torch.zeros(measured.shape)
    present = torch.zeros_like(confidence, dtype=torch.bool)
    for o in obs:
        if o["selected"] and o["track"] in index:
            t, j = o["frame"], index[o["track"]]
            if type(t) is not int or not 0 <= t < len(measured) or present[t, j]:
                raise ValueError("Invalid or duplicate selected training observation")
            confidence[t, j] = trust(o)
            present[t, j] = True
    if not torch.equal(present, measured.cpu().bool()):
        raise ValueError("Selected observations do not match the measured poses in this training split")
    return ts, confidence


@torch.no_grad()
def joint_gain(root, actors, layout, knots, fps):
    root = Path(root)
    body = actors.body
    device = actors.bones.device
    ids = body["ids"]
    valid = actors.valid[:, -len(ids) :]
    observed = body["measured"].to(device) & valid
    ts, trust_cpu = read_support(root, ids, body["measured"])
    ts = ts.to(device)
    conf = trust_cpu.to(device) * observed
    activity = articulation(actors.bones, observed, ts)
    n = len(valid)
    start, stride, count = layout[:, 0, :3].T
    t = torch.linspace(0, knots - 1, n, device=device)[:, None]
    pos = (t - start) / stride
    slot = torch.arange(knots, device=device)
    weights = (1 - (pos[..., None] - slot).abs()).clamp_min(0) * valid[..., None]
    weights = weights.permute(1, 2, 0).contiguous()
    z = weights.sum(2).clamp_min(1.0e-6)
    support = (weights @ conf.T.unsqueeze(-1)).squeeze(-1) / z
    speed = (weights @ activity.transpose(0, 1)) / z[..., None]
    active = slot[None, :] < count[:, None]
    gains = multiplier(support[..., None], speed, fps)
    skin = body["template"]["W"].to(device)
    vertex = torch.bmm(gains, skin.transpose(1, 2)).transpose(0, 1).contiguous()
    if not torch.isfinite(vertex).all() or vertex.min() <= 0 or vertex.max() > 1.451:
        raise ValueError("Non-finite or out-of-range joint weights")
    limbs = [4, 5, 7, 8, 10, 11, 18, 19, 20, 21, 22, 23]
    core = [0, 3, 6, 9, 12, 15]
    summary = {
        "observations": int(observed.sum()),
        "support": float(support[active].mean()),
        "movement": float(speed[active].mean()),
        "knots": int(active.sum()),
        "limb_gain": float(gains[active][:, limbs].mean()),
        "core_gain": float(gains[active][:, core].mean()),
        "minimum": float(vertex.min()),
        "maximum": float(vertex.max()),
        "bytes": vertex.nbytes,
    }
    return vertex, summary
