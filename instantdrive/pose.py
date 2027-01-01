"""Associate projected moving tracks with visible people and estimate SMPL on CUDA."""

import json
from collections import defaultdict, deque

import cv2
import joblib
import numpy as np
import torch

from .hmr2 import crops
from .preprocess import project_boxes


def read_rgb(path):
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if bgr is None:
        raise ValueError(f"Unreadable pose input {path}")
    return torch.from_numpy(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def pack(frames, predictions):
    """Only measured frames are valid. The trainer fills gaps in track coordinates."""
    results = {}
    for track, entries in predictions.items():
        valid = torch.zeros(frames, dtype=torch.bool)
        camera = torch.full((frames,), -1, dtype=torch.long)
        rotations = torch.eye(3).repeat(frames, 24, 1, 1)
        shapes = []
        for t, j, r, s in entries:
            valid[t], camera[t], rotations[t] = True, j, r
            shapes.append(s)
        # One robust shape for the whole track, independent of camera switches.
        shape = torch.stack(shapes).median(0).values.repeat(frames, 1)
        results[track] = {
            "valid_mask": valid,
            "selected_cam_idx": camera,
            "smpl": {
                "global_orient": rotations[:, :1].contiguous(),
                "body_pose": rotations[:, 1:].contiguous(),
                "betas": shape,
            },
        }
    return results


class PoseCollector:
    def __init__(self, root, frames, moving):
        self.root, self.frames = root, frames
        self.out = root / "humanpose"
        (self.out / "pedestrians").mkdir(parents=True)
        tracks = json.loads((root / "instances/instances_info.json").read_text())
        self.ids = {
            b["id"]: int(i)
            for i, b in tracks.items()
            if b["class_name"] == "Pedestrian" and b["id"] in moving
        }
        self.best = {}
        self.observations = []

    def observe(self, t, j, packed):
        """Select at most one raw camera per observed person and timestamp."""
        frame = self.frames[t]
        view = frame.views[j]
        boxes = [b for b in frame.boxes if b.token in self.ids]
        if not boxes:
            return
        w, h = view.size
        mh, mw = packed.shape
        xy, depth = project_boxes(view, boxes)
        mask = np.zeros_like(packed)
        for b, low, high, z in zip(boxes, xy.min(1), xy.max(1), depth.min(1)):
            if z <= 0.2:
                continue
            x, y = np.maximum(low, 0)
            u, v = np.minimum(high, [w, h])
            if u <= x or v <= y:
                continue
            l, top = np.floor([x * mw / w, y * mh / h]).astype(int)
            r, bottom = np.ceil([u * mw / w, v * mh / h]).astype(int)
            person = (packed[top:bottom, l:r] & 8) != 0
            count = int(person.sum())
            if not count:
                continue
            # Retain an evaluation mask before imposing any HMR2 visibility criteria.
            mask[top:bottom, l:r][person] = 255
            ident = self.ids[b.token]
            fraction = count / person.size
            visible = (u - x) * (v - y) / np.prod(high - low)
            obs = {
                "track": ident,
                "frame": t,
                "camera": j,
                "box": [x, y, u, v],
                "pixels": count,
                "fraction": fraction,
                "visible": visible,
                "selected": False,
            }
            self.observations.append(obs)
            if v - y < 40 or visible < 0.65 or fraction < 0.08:
                continue
            a, c = person.shape
            if not person[a // 5 : a - a // 5, c // 4 : c - c // 4].any():
                continue
            key = (t, ident)
            score = (v - y) * visible * min(fraction / 0.32, 1.0)
            if key not in self.best or score > self.best[key][0]:
                center = (low + high) / 2
                width, height = high - low
                self.best[key] = score, obs, [*center, 1.12 * max(width * 4 / 3, height)]
        if mask.any() and not cv2.imwrite(str(self.out / "pedestrians" / f"{t:03d}_{j}.png"), mask):
            raise OSError(f"Failed to save pedestrian mask {t}, {j}")

    def images(self, pool, workers):
        groups = defaultdict(list)
        for (t, i), (_, obs, square) in sorted(self.best.items()):
            obs["selected"] = True
            groups[t, obs["camera"]].append((i, square))
        source = iter(groups.items())
        pending = deque()
        while True:
            while len(pending) < min(workers, 16) and (job := next(source, None)) is not None:
                (t, j), people = job
                file = self.root / "images" / f"{t:03d}_{j}.jpg"
                pending.append((t, j, people, pool.submit(read_rgb, file)))
            if not pending:
                break
            t, j, people, future = pending.popleft()
            yield t, j, people, future.result()

    @torch.inference_mode()
    def estimate(self, net, batch, pool, workers):
        predictions = defaultdict(list)
        samples, indices = [], []

        def flush():
            rot, shape = (x.float().cpu() for x in net(torch.cat(samples)))
            eye = torch.eye(3)
            if not (
                torch.isfinite(shape).all()
                and torch.allclose(rot.mT @ rot, eye, atol=1e-4)
                and (torch.linalg.det(rot) > 0).all()
            ):
                raise ValueError("Invalid HMR2 prediction")
            for (t, j, i), r, s in zip(indices, rot, shape, strict=True):
                predictions[i].append((t, j, r, s))
            indices.clear()
            samples.clear()

        for t, j, people, image in self.images(pool, workers):
            rgb = image.to(net.device)
            while people:
                n = batch - len(indices)
                part, people = people[:n], people[n:]
                indices.extend((t, j, i) for i, _ in part)
                boxes = torch.tensor([box for _, box in part], device=net.device, dtype=torch.float32)
                samples.append(crops(rgb, boxes, net.grid))
                if len(indices) == batch:
                    flush()
        if indices:
            flush()
        records = pack(len(self.frames), predictions)
        joblib.dump(records, self.out / "smpl.pkl")
        (self.out / "observations.json").write_text(json.dumps(self.observations, allow_nan=False))
        return {
            "estimator": "4DHumans HMR2 ViT-H",
            "moving_pedestrians": len(self.ids),
            "measured_tracks": len(records),
            "measured_poses": len(self.best),
            "pose_batch": batch,
        }
