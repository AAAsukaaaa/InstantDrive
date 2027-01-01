"""Training-only per-body time grids nested in a standard residual checkpoint."""

import math

import numpy as np


def plan(valid, fps, cap, velocity, acceleration):
    """Use fewer coefficients on short or intermittent tracks. No held poses needed."""
    valid = np.asarray(valid, dtype=bool)
    n, h = valid.shape
    if not (n >= 2 and h and 2 <= cap <= 128 and math.isfinite(fps) and fps > 0):
        raise ValueError("Invalid residual grid dimensions or frame rate")
    if not (0 <= velocity <= 0.05 and 0 <= acceleration <= 0.02):
        raise ValueError("Invalid residual smoothing gains")
    size = min(n, cap, max(2, 1 + math.floor((n - 1) / (3 + math.sqrt(fps)))))
    result = np.zeros((h, 2, 4), dtype=np.float32)
    for j in range(h):
        times = np.flatnonzero(valid[:, j])
        if not len(times):
            raise ValueError("SMPL track without any training observations")
        lo = (int(times[0]) * (size - 1)) // (n - 1)
        hi = (int(times[-1]) * (size - 1) + n - 2) // (n - 1)
        stride = (
            2 if size > 2 and (4 * len(times) < n or 4 * len(times) < 3 * (times[-1] - times[0] + 1)) else 1
        )
        if math.ceil((hi - lo) / stride) * stride >= size:
            stride = 1
        width = max(1, math.ceil((hi - lo) / stride)) * stride
        first = min(lo, size - 1 - width)
        assert 0 <= first <= lo <= hi <= first + width < size
        result[j, 0] = first, stride, 1 + width // stride, 0
        result[j, 1] = velocity / stride**2, acceleration / stride**4, 0, 0
    return size, result


def expand(delta, layout):
    """Each local breakpoint lies on the export lattice. No fitting or resampling error."""
    import torch

    k, h = delta.shape[:2]
    index = torch.arange(k, device=delta.device)[:, None]
    body = torch.arange(h, device=delta.device)
    first, stride, count = layout[:, 0, :3].T
    t = torch.minimum(((index - first) / stride).clamp_min(0), count - 1)
    left = torch.minimum(t.floor(), count - 2).long()
    return torch.lerp(
        delta[left, body, :, :3], delta[left + 1, body, :, :3], (t - left)[..., None, None]
    ).contiguous()
