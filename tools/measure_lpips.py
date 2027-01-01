"""Score uncompressed RGB renders with LPIPS/AlexNet in an isolated, offline process.

The optional worker may use a different PyTorch environment from InstantDrive.
Run from a checkout with the project installed. See docs/benchmark-4090.zh-CN.md.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np


def _emit(obj):
    print(json.dumps(obj, allow_nan=False), flush=True)


def _worker(path, device):
    # Keep these imports out of the training process.
    from importlib.metadata import version

    import lpips
    import torch
    import torchvision

    checkpoint = Path(torch.hub.get_dir()) / "checkpoints" / "alexnet-owt-7be5be79.pth"
    weights = Path(lpips.__file__).parent / "weights/v0.1/alex.pth"
    if not checkpoint.is_file() or not weights.is_file():
        raise FileNotFoundError(f"Offline LPIPS needs {checkpoint} and {weights}")
    digest = hashlib.sha256()
    with checkpoint.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    if not digest.hexdigest().startswith("7be5be79"):
        raise ValueError("Unexpected AlexNet checkpoint")

    def offline(*args, **kwargs):
        raise RuntimeError("Automatic downloads are disabled for this evaluation")

    torch.hub.download_url_to_file = offline
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    model = lpips.LPIPS(net="alex", version="0.1", verbose=False).eval().to(device)
    pairs = np.load(path, mmap_mode="r+", allow_pickle=False)
    _emit(
        {
            "lpips": version("lpips"),
            "net": "alex",
            "version": "0.1",
            "device": device,
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
        }
    )
    with torch.inference_mode():
        for line in sys.stdin:
            count, h = map(int, line.split())
            if not (1 <= count <= pairs.shape[1] and 64 <= h <= pairs.shape[3]):
                raise ValueError("Invalid batch shape")
            batch = torch.from_numpy(pairs[:, :count, :, :h]).to(device)
            result = model(batch[0].contiguous(), batch[1].contiguous(), normalize=True).reshape(-1)
            if result.numel() != count or not torch.isfinite(result).all():
                raise ValueError("Non-finite or incomplete perceptual scores")
            _emit(result.cpu().tolist())


class AlexNet:
    """One reusable buffer, one outstanding batch. No video or PNG intermediates."""

    def __init__(self, python, device, *, height=640, width=960, batch=8, scratch=None):
        self.buffer = None
        self.worker = None
        self.temp = tempfile.TemporaryDirectory(dir=scratch, prefix="id-lpips-")
        path = Path(self.temp.name) / "rgb.npy"
        try:
            self.buffer = np.lib.format.open_memmap(
                path, mode="w+", dtype=np.float32, shape=(2, batch, 3, height, width)
            )
            env = os.environ.copy()
            for key in ("PYTHONPATH", "PYTHONHOME", "PYTHONSAFEPATH"):
                env.pop(key, None)
            self.worker = subprocess.Popen(
                [
                    str(python),
                    "-u",
                    str(Path(__file__).resolve()),
                    "--worker",
                    str(path),
                    "--device",
                    device,
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                text=True,
                env=env,
            )
            self.versions = self._read()
        except BaseException:
            self.close()
            raise

    def _read(self):
        msg = self.worker.stdout.readline()
        if not msg:
            raise RuntimeError("LPIPS process exited. Check the worker environment and local weights.")
        return json.loads(msg)

    def score(self, count, h):
        self.worker.stdin.write(f"{count} {h}\n")
        self.worker.stdin.flush()
        result = self._read()
        if len(result) != count or not np.isfinite(result).all():
            raise ValueError("Invalid LPIPS result")
        return result

    def close(self):
        if self.worker is not None:
            try:
                self.worker.stdin.close()
                self.worker.wait(timeout=30)
            except (subprocess.TimeoutExpired, BrokenPipeError):
                self.worker.kill()
                self.worker.wait()
            finally:
                self.worker.stdout.close()
                self.worker = None
        self.buffer = None
        self.temp.cleanup()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def measure(model, data, net, *, reference=None, on_camera=None, on_frame=None):
    """960-wide, all timestamps, all cameras. Optional callbacks only observe frames."""
    import cv2

    from instantdrive.checkpoint import Renderer
    from instantdrive.render import new_maps
    from instantdrive.waymo import read_pixels

    cv2.setNumThreads(1)
    renderer = Renderer(model, 960, 0, evaluate=data)
    root = renderer.reference_root
    scene = renderer.info["scene"]
    prior = {}
    if reference is not None:
        with reference.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                key = (int(row["camera"]), int(row["frame"]))
                if row["scene"] != scene or key in prior:
                    raise ValueError(f"Mismatched or duplicate view {key}")
                prior[key] = float(row["psnr"])
        if len(prior) != len(renderer.shapes) * renderer.frames:
            raise ValueError("Expected one reference PSNR per camera and time")
    output = []
    cameras = {}
    worst = 0.0
    for camera, (w, h) in enumerate(renderer.shapes):
        if w != net.buffer.shape[-1] or not 64 <= h <= net.buffer.shape[-2]:
            raise ValueError(f"Unsupported image shape {w} x {h}")
        maps = new_maps(renderer.info["cameras"][camera], (w, h), reference_root=root)
        distances = []
        if on_camera:
            on_camera(camera, (renderer.frames, h, w, 3))
        size = net.buffer.shape[1]
        for start in range(0, renderer.frames, size):
            count = min(size, renderer.frames - start)
            for i in range(count):
                frame = start + i
                img = read_pixels(root / "images" / f"{frame:03d}_{camera}.jpg", cv2.IMREAD_COLOR)
                bgr = cv2.remap(
                    cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA),
                    *maps,
                    interpolation=cv2.INTER_LINEAR,
                )
                ref = bgr[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255
                rgb = renderer.render(frame, camera).cpu().numpy()
                net.buffer[0, i, :, :h] = ref
                net.buffer[1, i, :, :h] = rgb
                if prior:
                    mse = np.mean((ref - rgb) ** 2, dtype=np.float64)
                    value = -10 * np.log10(max(mse, 1e-12))
                    err = abs(prior[camera, frame] - value)
                    if not np.isfinite(err) or err > 0.001:
                        raise ValueError(
                            f"Camera {camera}, frame {frame} disagrees with reference by {err} dB"
                        )
                    worst = max(worst, float(err))
                if on_frame:
                    on_frame(camera, frame, bgr, rgb)
            scores = net.score(count, h)
            distances.extend(scores)
            output.extend((scene, camera, start + i, v) for i, v in enumerate(scores))
        cameras[str(camera)] = float(np.mean(distances))
    summary = {
        "scene": scene,
        "count": len(output),
        "lpips_alex": float(np.mean([r[-1] for r in output])),
        "cameras": cameras,
        "max_psnr_err_db": worst if prior else None,
        "worker": net.versions,
    }
    return summary, output


def save(output, summary, values):
    output.mkdir(parents=True, exist_ok=False)
    with (output / "lpips.csv").open("x", encoding="utf8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["scene", "camera", "frame", "lpips_alex"])
        writer.writerows(values)
    (output / "lpips.json").write_text(
        json.dumps(summary, allow_nan=False, indent=2) + "\n", encoding="utf8"
    )


def main():
    if sys.argv[1:2] == ["--worker"]:
        _worker(Path(sys.argv[2]), sys.argv[4])
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="Run directory or model.pt")
    parser.add_argument(
        "--data", type=Path, required=True, help="Processed Waymo or nuScenes scene or dataset root"
    )
    parser.add_argument(
        "--output", "-o", type=Path, required=True, help="New directory for per-view and pooled scores"
    )
    parser.add_argument(
        "--reference", type=Path, help="Cross-check frame_metrics.csv from render --detailed-metrics"
    )
    parser.add_argument(
        "--lpips-python",
        type=Path,
        default=Path(sys.executable),
        help="Interpreter with lpips, torch and torchvision",
    )
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cuda",
        help="LPIPS worker only. The renderer requires CUDA.",
    )
    parser.add_argument("--scratch", type=Path, help="Directory for one temporary 112.5 MiB batch buffer")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory")
    if args.output.resolve().is_relative_to(args.data.resolve()):
        parser.error("Keep results outside the dataset")
    model = args.model / "model.pt" if args.model.is_dir() else args.model
    if not model.is_file():
        parser.error("Missing model.pt")
    with AlexNet(args.lpips_python, args.device, scratch=args.scratch) as net:
        summary, values = measure(model, args.data, net, reference=args.reference)
    save(args.output, summary, values)
    _emit(summary)


if __name__ == "__main__":
    main()
