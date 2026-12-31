"""Original-camera reconstruction statistics on normalized RGB arrays."""

import cv2
import numpy as np

from .waymo import mask_folder, read_pixels


def _ssim_y(target, rgb):
    """Sum of valid 11-pixel luminance windows and their count."""
    if min(rgb.shape[:2]) < 11:
        return 0.0, 0

    def mean(x):
        return cv2.GaussianBlur(x, (11, 11), 1.5)[5:-5, 5:-5]

    a = cv2.cvtColor(target, cv2.COLOR_RGB2GRAY)
    b = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    u, v = mean(a), mean(b)
    uv = u * v
    am = u * u + v * v
    num = (2 * uv + 0.0001) * (2 * (mean(a * b) - uv) + 0.0009)
    den = (am + 0.0001) * (mean(a * a) + mean(b * b) - am + 0.0009)
    return float((num / den).sum(dtype=np.float64)), num.size


def statistics(target, rgb, dynamic, people=None, *, detailed=False):
    """Sum squared error before converting to dB. Keep RGB component counts."""
    square = (rgb - target) ** 2
    result = (
        float(square.sum(dtype=np.float64)),
        square.size,
        float(square[dynamic].sum(dtype=np.float64)),
        int(dynamic.sum() * 3),
    )
    if not detailed:
        return result
    human = (
        (0.0, 0) if people is None else (float(square[people].sum(dtype=np.float64)), int(people.sum() * 3))
    )
    return (*result, *human, *_ssim_y(target, rgb))


def score(root, name, size, maps, rgb, *, detailed=False):
    masks = mask_folder(root)

    def fetch(path, mode):
        small = cv2.resize(read_pixels(path, mode), size, interpolation=cv2.INTER_AREA)
        return cv2.remap(small, *maps, interpolation=cv2.INTER_LINEAR)

    jpg = fetch(root / "images" / (name + ".jpg"), cv2.IMREAD_COLOR)
    target = jpg[:, :, ::-1].astype(np.float32) / 255
    dynamic = fetch(masks / "all" / (name + ".png"), cv2.IMREAD_GRAYSCALE) > 0
    people = None
    if detailed and (masks / "human").is_dir():
        people = fetch(masks / "human" / (name + ".png"), cv2.IMREAD_GRAYSCALE) > 0
    return statistics(target, rgb, dynamic, people, detailed=detailed)


def metrics(totals):
    s, n, d, m = totals[:4]
    detailed = len(totals) == 8

    def psnr(error, count):
        return (
            round(float(-10 * np.log10(max(error / count, 1.0e-12))), 5 if detailed else 4)
            if count
            else None
        )

    result = {
        "psnr": psnr(s, n),
        "dynamic_psnr": psnr(d, m),
        "pixels": int(n // 3),
        "dynamic_pixels": int(m // 3),
    }
    if detailed:
        h, k, ssim, windows = totals[4:]
        result.update(
            static_psnr=psnr(s - d, n - m),
            human_psnr=psnr(h, k),
            human_pixels=int(k // 3),
            ssim_y=round(float(ssim / windows), 6) if windows else None,
        )
    return result
