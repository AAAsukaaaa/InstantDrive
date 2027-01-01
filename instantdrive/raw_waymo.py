"""Read the subset of Waymo Perception v1 used by InstantDrive.

Only the first LiDAR return is used, as in the legacy loader. No TensorFlow
installation, flow labels or DriveStudio runtime is required.
"""

import math
import struct
import zlib

import numpy as np
import torch

from .waymo import OPENCV_TO_WAYMO


def messages():
    # Field numbers and wire types from Waymo Perception dataset.proto and
    # label.proto. Packed MatrixFloat.data is decoded directly as little-endian
    # float32, avoiding millions of Python floats per frame.
    try:
        from google.protobuf import descriptor_pb2, descriptor_pool, message_factory
    except ImportError as exc:
        raise ImportError("Install the optional waymo dependencies before reading TFRecords") from exc

    proto = descriptor_pb2.FileDescriptorProto(name="instantdrive_waymo.proto", syntax="proto2")

    def define(name, *fields):
        msg = proto.message_type.add(name=name)
        for number, key, kind in fields:
            repeated = key.endswith("*")
            field = msg.field.add(number=number, name=key.rstrip("*"), label=3 if repeated else 1)
            if isinstance(kind, str):
                field.type, field.type_name = 11, kind
            else:
                field.type = kind

    t = descriptor_pb2.FieldDescriptorProto
    double, integer, blob, string = t.TYPE_DOUBLE, t.TYPE_INT32, t.TYPE_BYTES, t.TYPE_STRING
    define("Shape", (1, "dims*", integer))
    define("Matrix", (1, "data", blob), (2, "shape", "Shape"))
    define("Transform", (1, "transform*", double))
    define(
        "Camera",
        (1, "name", integer),
        (2, "intrinsic*", double),
        (3, "extrinsic", "Transform"),
        (4, "width", integer),
        (5, "height", integer),
    )
    define(
        "LaserCalibration",
        (1, "name", integer),
        (2, "angles*", double),
        (3, "low", double),
        (4, "high", double),
        (5, "extrinsic", "Transform"),
    )
    define("Context", (1, "name", string), (2, "cameras*", "Camera"), (3, "lasers*", "LaserCalibration"))
    define("Image", (1, "name", integer), (2, "jpeg", blob))
    define("Return", (2, "ranges", blob), (4, "poses", blob))
    define("Laser", (1, "name", integer), (2, "first", "Return"))
    define(
        "Box",
        *[(i + 1, k, double) for i, k in enumerate(("x", "y", "z", "width", "length", "height", "yaw"))],
    )
    define("Speed", (1, "x", double), (2, "y", double))
    define("Label", (1, "box", "Box"), (2, "speed", "Speed"), (3, "kind", integer), (4, "id", string))
    define(
        "Frame",
        (1, "context", "Context"),
        (2, "timestamp", t.TYPE_INT64),
        (3, "pose", "Transform"),
        (4, "images*", "Image"),
        (5, "lasers*", "Laser"),
        (6, "labels*", "Label"),
    )
    pool = descriptor_pool.DescriptorPool()
    pool.Add(proto)
    return tuple(
        message_factory.GetMessageClass(pool.FindMessageTypeByName(k)) for k in ("Frame", "Matrix")
    )


def records(path):
    try:
        import google_crc32c
    except ImportError as exc:
        raise ImportError("Install the optional waymo dependencies before reading TFRecords") from exc

    def checksum(buf):
        crc = google_crc32c.value(buf)
        return struct.pack("<I", (((crc >> 15) | (crc << 17)) + 0xA282EAD8) & 0xFFFFFFFF)

    with path.open("rb") as f:
        while header := f.read(12):
            if len(header) != 12 or checksum(header[:8]) != header[8:]:
                raise ValueError(f"Corrupt TFRecord header at byte {f.tell() - len(header)}")
            size = int.from_bytes(header[:8], "little")
            if not 0 < size <= 128 << 20:
                raise ValueError(f"Unexpected frame size {size}")
            data = f.read(size)
            if len(data) != size or checksum(data) != f.read(4):
                raise ValueError(f"Corrupt TFRecord at byte {f.tell()}")
            yield data


def transform(x):
    return np.asarray(x.transform).reshape(4, 4)


def directions(sensor, h, w):
    ext = transform(sensor.extrinsic)
    inc = np.array(sensor.angles)
    if not len(inc):
        inc = sensor.low + (sensor.high - sensor.low) * (np.arange(h) + 0.5) / h
    az = ((np.arange(w, 0, -1) - 0.5) * (2 / w) - 1) * np.pi - np.arctan2(ext[1, 0], ext[0, 0])
    inc = inc[::-1, None]
    unit = np.stack(
        np.broadcast_arrays(np.cos(inc) * np.cos(az), np.cos(inc) * np.sin(az), np.sin(inc)), -1
    )
    return (unit @ ext[:3, :3].T).astype(np.float32), ext[:3, 3].astype(np.float32)


def compensate(xyz, poses, frame):
    """Apply individual TOP firing poses then return to frame-time ego axes."""
    roll, pitch, yaw = poses[..., :3].unbind(-1)
    x, y, z = xyz.unbind(-1)
    c, s = roll.cos(), roll.sin()
    y, z = c * y - s * z, s * y + c * z
    c, s = pitch.cos(), pitch.sin()
    x, z = c * x + s * z, c * z - s * x
    c, s = yaw.cos(), yaw.sin()
    rotated = torch.stack((c * x - s * y, s * x + c * y, z), -1)
    # Subtract the large global translation before adding local displacements.
    shifted = rotated + (poses[..., 3:] - frame[:3, 3])
    return shifted @ frame[:3, :3]


class Waymo:
    names = ("FRONT", "FRONT_LEFT", "FRONT_RIGHT", "SIDE_LEFT", "SIDE_RIGHT")
    fps = 10
    dataset = "waymo"

    def __init__(self, path, scene):
        from .preprocess import Box, Frame, Image

        self.key = scene
        self.frames = []
        self.rays = {}
        packet, self.matrix = messages()
        for raw in records(path):
            f = packet.FromString(raw)
            ego = transform(f.pose)
            sensors = sorted(f.context.cameras, key=lambda c: c.name)
            lidars = sorted(f.context.lasers, key=lambda c: c.name)
            images = sorted(f.images, key=lambda c: c.name)
            lasers = sorted(f.lasers, key=lambda c: c.name)
            if any(
                [c.name for c in group] != [1, 2, 3, 4, 5] for group in (sensors, lidars, images, lasers)
            ):
                raise ValueError("Expected five cameras and five lasers per Waymo frame")
            if not self.frames:
                self.source = f.context.name
                self.lidars = lidars
            if self.source != f.context.name or self.lidars != lidars:
                raise ValueError("Mixed Waymo contexts or changing laser calibration")
            views = [
                Image(
                    img.jpeg,
                    (c.width, c.height),
                    np.array(c.intrinsic),
                    transform(c.extrinsic) @ OPENCV_TO_WAYMO,
                    ego,
                    f.timestamp,
                )
                for img, c in zip(images, sensors)
            ]
            boxes = []
            for obj in f.labels:
                kind = {1: "Vehicle", 2: "Pedestrian", 4: "Cyclist"}.get(obj.kind)
                if not kind:
                    continue
                b = obj.box
                c, s = math.cos(b.yaw), math.sin(b.yaw)
                pose = ego @ np.array([[c, -s, 0, b.x], [s, c, 0, b.y], [0, 0, 1, b.z], [0, 0, 0, 1]])
                size = [b.length, b.width, b.height]
                boxes.append(Box(obj.id, kind, pose, size, math.hypot(obj.speed.x, obj.speed.y) > 1))
            cloud = ([l.first.ranges for l in lasers], lasers[0].first.poses)
            self.frames.append(Frame(ego, f.timestamp, views, boxes, cloud))

    def decode_cloud(self, frame):
        def unpack(blob):
            a = self.matrix.FromString(zlib.decompress(blob))
            return np.frombuffer(a.data, "<f4").reshape(tuple(a.shape.dims))

        ranges, pose = frame.cloud
        return [unpack(x)[:, :, 0].copy() for x in ranges], unpack(pose)

    def project(self, frame, decoded):
        ranges, pose = decoded
        points = []
        for i, (sensor, r) in enumerate(zip(self.lidars, ranges)):
            if i not in self.rays:
                self.rays[i] = tuple(
                    torch.as_tensor(x, device="cuda") for x in directions(sensor, *r.shape)
                )
            ray, origin = self.rays[i]
            distance = torch.from_numpy(r).cuda()
            xyz = distance[..., None] * ray + origin
            if i == 0:
                xyz = compensate(
                    xyz,
                    torch.tensor(pose, device="cuda"),
                    torch.as_tensor(frame.ego, device="cuda", dtype=torch.float32),
                )
            points.append(xyz[distance > 0])
        return torch.cat(points).cpu().numpy()
