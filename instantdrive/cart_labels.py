"""Read user-supplied cart observations registered to the training frame sequence.

Each row gives two grips, two rim ends, two lower corners, two large wheels,
one small wheel and the four corners of the opaque load in a 200 px crop.
"""

import json

import cv2
import numpy as np


def load_traces(path, root, scene, frames):
    """Check the original indices and read observations in train-only frame order."""
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict) or data.get("format") != "instantdrive-cart-1":
        raise ValueError("Expected instantdrive-cart-1 registration")
    if data.get("scene") != scene:
        raise ValueError("Cart annotation scene mismatch")
    split_path = root / "split.json"
    train = list(range(frames))
    if split_path.is_file():
        split = json.loads(split_path.read_text(encoding="utf-8-sig"))
        train = split["train"]
        if split["scene"] != scene or set(train).intersection(split["test"]):
            raise ValueError("Invalid cart training split")
    if (
        data.get("train_indices") != train
        or len(train) != frames
        or not all(type(i) is int and i >= 0 for i in train)
        or train != sorted(set(train))
    ):
        raise ValueError("Cart labels must match the original indices of the training frames")
    track = data.get("track_id")
    if type(track) is not int or track < 0:
        raise ValueError("Invalid cart track ID")
    rows = data.get("observations")
    if not isinstance(rows, list) or len(rows) < 2:
        raise ValueError("Provide cart observations at two or more training times")
    traces = {}
    for obs in rows:
        if not isinstance(obs, dict):
            raise TypeError("Invalid cart observation")
        t, camera = obs.get("frame"), obs.get("camera")
        if type(t) is not int or not 0 <= t < frames or t in traces:
            raise ValueError("Expected a unique in-range training frame for each cart observation")
        if type(camera) is not int or not 0 <= camera < 6:
            raise ValueError("Cart camera index must be 0..5")
        pts = np.asarray(obs.get("points"))
        if (
            pts.shape != (13, 2)
            or pts.dtype.kind not in "fi"
            or not np.isfinite(pts).all()
            or np.any(pts < 0)
            or np.any(pts >= 200)
        ):
            raise ValueError("Expected 13 finite cart landmarks in the 200 by 200 crop")
        traces[t] = [camera, *pts.ravel().tolist()]
    return track, traces, train


def points(row):
    return np.array(row[1:], np.float32).reshape(13, 2)


def silhouette(row):
    q = points(row).astype(np.int32)
    h, w = 200, 200
    canvas = np.zeros((h, w), np.uint8)

    def line(a, b, width):
        cv2.line(canvas, tuple(a), tuple(b), 255, width, cv2.LINE_AA)

    for a, b in [(0, 6), (1, 7), (0, 1), (2, 3), (2, 4), (3, 5), (4, 5), (5, 8), (4, 6)]:
        line(q[a], q[b], 2 if a < 2 or a == 4 else 1)
    for t in (0.12, 0.25, 0.38):
        a, b = np.rint((1 - t) * q[2:4] + t * q[4:6]).astype(int)
        line(a, b, 1)
    cv2.fillConvexPoly(canvas, q[9:], 255, cv2.LINE_AA)
    for i in [6, 7, 8]:
        cv2.circle(canvas, tuple(q[i]), (7 if i != 8 else 4), 255, 2, cv2.LINE_AA)
    return canvas
