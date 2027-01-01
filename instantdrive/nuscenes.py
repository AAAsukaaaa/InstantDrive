"""nuScenes keyframes, with the original exposure pose of each sensor."""

import json
from collections import defaultdict

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from .preprocess import Box, Frame, Image

CAMERAS = ("CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_BACK_LEFT", "CAM_BACK_RIGHT", "CAM_BACK")


def pose(row):
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_quat(np.roll(row["rotation"], -1)).as_matrix()
    matrix[:3, 3] = row["translation"]
    return matrix


def category(name, include_pushables=False):
    if include_pushables and name in (
        "movable_object.pushable_pullable",
        "human.pedestrian.stroller",
        "movable_object.luggage",
        "movable_object.suitcase",
    ):
        return "Pushable"
    if name.startswith("human.pedestrian."):
        return "Pedestrian"
    if name in ("vehicle.bicycle", "vehicle.motorcycle"):
        return "Cyclist"
    if name.startswith("vehicle."):
        return "Vehicle"
    return None


def rows(path):
    # The trainval tables can be several GB. Keep only the requested records.
    decoder = json.JSONDecoder()
    with path.open(encoding="utf8") as fp:
        buf, pos, eof = "", 0, False

        def refill():
            nonlocal pos, buf, eof
            chunk = fp.read(1 << 20)
            eof = not chunk
            buf = buf[pos:] + chunk
            pos = 0

        def char():
            nonlocal pos
            while True:
                while pos < len(buf) and buf[pos].isspace():
                    pos += 1
                if pos < len(buf):
                    return buf[pos]
                if eof:
                    return ""
                refill()

        if char() != "[":
            raise ValueError(f"Expected a JSON array in {path}")
        pos += 1
        if char() != "]":
            while True:
                while True:
                    try:
                        row, pos = decoder.raw_decode(buf, pos)
                        break
                    except json.JSONDecodeError:
                        if eof or len(buf) - pos > (16 << 20):
                            raise
                        refill()
                yield row
                if char() != ",":
                    break
                pos += 1
                char()
        if char() != "]":
            raise ValueError(f"Unterminated array in {path}")
        pos += 1
        if char():
            raise ValueError(f"Unexpected data at end of {path}")


def scenes(root, version, selection, *, include_pushables=False):
    def table(name):
        return rows(root / version / (name + ".json"))

    items = {r["token"]: r for r in table("scene") if selection in ("all", r["name"])}
    if not items:
        raise ValueError(f"Unknown nuScenes scene {selection} for {version}")
    samples = {r["token"]: r for r in table("sample") if r["scene_token"] in items}
    sensors = {r["token"]: r["channel"] for r in table("sensor")}
    calibration = {r["token"]: r for r in table("calibrated_sensor")}
    channels = {k: sensors[v["sensor_token"]] for k, v in calibration.items()}
    data = defaultdict(dict)
    poses = set()
    for row in table("sample_data"):
        key = row["sample_token"]
        if not row["is_key_frame"] or key not in samples:
            continue
        channel = channels[row["calibrated_sensor_token"]]
        if channel in (*CAMERAS, "LIDAR_TOP"):
            if channel in data[key]:
                raise ValueError(f"Duplicate keyframe {key} {channel}")
            data[key][channel] = row
            poses.add(row["ego_pose_token"])
    ego = {r["token"]: pose(r) for r in table("ego_pose") if r["token"] in poses}
    kinds = {r["token"]: category(r["name"], include_pushables) for r in table("category")}
    instances = {r["token"]: kinds[r["category_token"]] for r in table("instance")}
    annotations = defaultdict(list)
    for r in table("sample_annotation"):
        if r["sample_token"] in samples:
            kind = instances[r["instance_token"]]
            if kind:
                width, length, height = r["size"]
                annotations[r["sample_token"]].append(
                    Box(
                        r["instance_token"],
                        kind,
                        pose(r),
                        [length, width, height],
                        False if kind == "Pushable" else None,
                    )
                )

    def sensor(key, channel):
        row = data[key].get(channel)
        if row is None:
            raise ValueError(f"Missing keyframe {key} {channel}")
        path = (root / row["filename"]).resolve(strict=True)
        if not path.is_relative_to(root):
            raise ValueError(f"Invalid sample path {path}")
        return path, row, ego[row["ego_pose_token"]], calibration[row["calibrated_sensor_token"]]

    for token, item in items.items():
        scene = NuScenes(item["name"], token)
        key = item["first_sample_token"]
        for _ in range(item["nbr_samples"]):
            if samples[key]["scene_token"] != token:
                raise ValueError("Broken nuScenes sample chain")
            lidar, stamp, origin, calib = sensor(key, "LIDAR_TOP")
            images = []
            for channel in CAMERAS:
                path, row, exposure, camera = sensor(key, channel)
                k = np.array(camera["camera_intrinsic"])
                intrinsic = np.array([k[0, 0], k[1, 1], k[0, 2], k[1, 2], 0.0, 0.0, 0.0, 0.0, 0.0])
                images.append(
                    Image(
                        path,
                        (row["width"], row["height"]),
                        intrinsic,
                        pose(camera),
                        exposure,
                        row["timestamp"],
                    )
                )
            scene.frames.append(
                Frame(origin, stamp["timestamp"], images, annotations[key], (lidar, pose(calib)))
            )
            last, key = key, samples[key]["next"]
        if key or last != item["last_sample_token"]:
            raise ValueError("Unexpected nuScenes sample count")
        yield scene


class NuScenes:
    dataset = "nuscenes"
    names = CAMERAS
    fps = 2

    def __init__(self, key, token):
        self.key, self.source, self.frames = key, token, []

    def decode_cloud(self, frame):
        path, _ = frame.cloud
        if path.stat().st_size % 20:
            raise ValueError(f"Truncated point cloud {path}")
        return np.fromfile(path, "<f4").reshape(-1, 5)[:, :3].copy()

    def project(self, frame, decoded):
        _, matrix = frame.cloud
        ext = torch.as_tensor(matrix, dtype=torch.float32, device="cuda")
        return (torch.from_numpy(decoded).cuda() @ ext[:3, :3].T + ext[:3, 3]).cpu().numpy()
