"""Host supervision in the same order and layout consumed by the drive kernels."""

from dataclasses import dataclass

import numpy as np


def capacity(cams):
    return max(c["width"] * ((c["height"] + 1) & ~1) for c in cams)


def sky_color(cameras):
    samples = []
    for c in cameras:
        rgb = c.rgb[::4, ::8, ::8]
        bits = c.mask_bits[::4, ::8, ::8]
        samples.append(rgb[(bits & 1) > 0])
    samples = np.concatenate(samples)
    color = np.median(samples, axis=0) if len(samples) else np.full(3, 128.0)
    return color.astype(np.float32)


@dataclass
class Targets:
    sky: np.ndarray
    index: np.ndarray
    bits: np.ndarray
    rays: np.ndarray

    @classmethod
    def pack(cls, meta, cameras):
        from .engine import backend

        n = meta["frames"]
        sky = sky_color(cameras)
        maxpix = capacity(meta["cameras"])
        rows = [cameras[j].ray_sets[t] for t in range(n) for j in range(len(cameras))]
        index = np.asarray([(d, len(r) - d, int(active)) for r, d, active in rows], dtype=np.int32)
        sizes = index[:, :2].sum(axis=1, dtype=np.int64)
        count = len(rows)
        if sizes.sum() + count >= 2**31 or maxpix * count >= 2**31:
            raise ValueError("Scene exceeds CUDA index range")
        header = np.zeros((count, 2), dtype=np.int32)
        header[:, 0] = count + np.cumsum(sizes) - sizes
        rays = np.concatenate([header] + [r for r, _, _ in rows])
        bits = backend.pack_masks([c.mask_bits for c in cameras], maxpix)
        # The compact representation owns its storage from here on.
        for c in cameras:
            del c.mask_bits, c.ray_sets
        return cls(sky, index, bits, rays)

    def store(self, folder):
        # Uncompressed archives still have per-array checksums. Mask flags and
        # ray offsets may be consumed directly by a kernel after a cache hit.
        np.savez(folder / "targets.npz", sky=self.sky, index=self.index, bits=self.bits, rays=self.rays)

    @classmethod
    def read(cls, folder, meta):
        with np.load(folder / "targets.npz", allow_pickle=False) as data:
            obj = cls(*(data[k] for k in ("sky", "index", "bits", "rays")))
        obj.validate(meta)
        return obj

    def validate(self, meta):
        n = meta["frames"] * len(meta["cameras"])
        maxpix = capacity(meta["cameras"])
        if self.sky.shape != (3,) or self.sky.dtype != np.float32 or not np.isfinite(self.sky).all():
            raise ValueError("Invalid cached initial sky color")
        if (
            self.index.shape != (n, 3)
            or self.index.dtype != np.int32
            or np.any(self.index < 0)
            or np.any(self.index[:, 2] > 1)
        ):
            raise ValueError("Invalid cached camera index")
        size = self.index[:, :2].sum(axis=1, dtype=np.int64)
        stride = n + int(size.sum())
        if (
            stride >= 2**31
            or n * maxpix >= 2**31
            or self.rays.shape != (stride, 2)
            or self.rays.dtype != np.int32
            or not self.rays.flags.c_contiguous
        ):
            raise ValueError("Invalid cached ray table")
        if not np.array_equal(self.rays[:n, 0], n + size.cumsum() - size):
            raise ValueError("Invalid cached ray offsets")
        entries = n * ((maxpix + 63) // 64)
        if (
            self.bits.ndim != 1
            or self.bits.dtype != np.uint8
            or not self.bits.flags.c_contiguous
            or not 4 * entries <= len(self.bits) <= min(36 * entries, 2**31 - 1)
            or (len(self.bits) - 4 * entries) % 32
        ):
            raise ValueError("Invalid cached label table")
