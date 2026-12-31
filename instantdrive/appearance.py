"""Only allocate appearance knots and FP32 Adam slots during each track's life."""

from itertools import pairwise

import numpy as np
import torch


def intervals(valid, offsets, knots):
    """(base - first point, first knot, width, end knot) per track.

    Use a conservative extra knot at both ends for float32 interpolation
    close to an integer boundary. Holes inside a track remain addressable.
    """
    frames, actors = valid.shape
    if not (2 <= knots <= 128 and frames and actors and len(offsets) == actors + 1 and offsets[0] == 0):
        raise ValueError("Invalid temporal layout")
    if knots * offsets[-1] >= 2**31:
        raise ValueError("Too many temporal appearances")
    layout = []
    size = 0
    for j, (left, right) in enumerate(pairwise(offsets)):
        active = np.flatnonzero(valid[:, j])
        if len(active):
            t = active[[0, -1]] * (knots - 1) // max(1, frames - 1)
            start = max(0, int(t[0]) - 1)
            stop = min(knots, int(t[-1]) + 3)
        else:
            start, stop = 0, 2
        if right <= left:
            raise ValueError("Empty actor range")
        layout.append((size - left, start, right - left, stop))
        size += (stop - start) * (right - left)
    return np.asarray(layout, np.int32), size


def expand_rgb(values, layout, knots, offsets):
    """Expand once on the CPU for the independent, editable checkpoint."""
    result = torch.zeros((knots, offsets[-1], 3), dtype=torch.float32)
    cursor = 0
    for row, left, right in zip(layout.tolist(), offsets, offsets[1:]):
        delta, start, width, stop = row
        count = (stop - start) * width
        if left + delta != cursor or right - left != width or not 0 <= start < stop <= knots:
            raise ValueError("Invalid appearance range")
        result[start:stop, left:right] = values[cursor : cursor + count].view(-1, width, 3)
        cursor += count
    if len(values) != cursor:
        raise ValueError("Wrong number of appearance coefficients")
    return result
