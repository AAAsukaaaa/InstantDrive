"""Inference for the 4DHumans HMR2 ViT-H checkpoint on tracked RGB crops.

No detector, tracker, mesh renderer or training framework is needed. The
checkpoint is supplied locally by the user, never bundled or downloaded.
"""

from collections import defaultdict
from typing import Any

import torch
import torch.nn.functional as F


class _UnusedConfig:
    """Opaque metadata for the Lightning checkpoint's unused configuration."""


def weights(path):
    # Read tensor storage with the restricted loader, without importing or
    # executing the Lightning/OmegaConf objects embedded in hyper_parameters.
    config = [
        "omegaconf.nodes.AnyNode",
        "omegaconf.base.Metadata",
        "omegaconf.listconfig.ListConfig",
        "omegaconf.dictconfig.DictConfig",
        "omegaconf.base.ContainerMetadata",
    ]
    allowed = [dict, list, int, defaultdict, Any, *((_UnusedConfig, k) for k in config)]
    with torch.serialization.safe_globals(allowed):
        ckpt = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    state = ckpt.get("state_dict", ckpt)
    shapes = {
        "backbone.pos_embed": (1, 193, 1280),
        "backbone.patch_embed.proj.weight": (1280, 3, 16, 16),
        "backbone.blocks.31.attn.qkv.weight": (3840, 1280),
        "smpl_head.transformer.transformer.layers.5.1.fn.to_kv.weight": (1024, 1280),
        "smpl_head.decpose.weight": (144, 1024),
        "smpl_head.decshape.weight": (10, 1024),
    }
    for k, shape in shapes.items():
        if k not in state or tuple(state[k].shape) != shape:
            raise ValueError(f"Expected the HMR2 ViT-H checkpoint, invalid {k}")
    return state


def rotation_matrices(six):
    """The HMR2 output stores two consecutive 3-vectors for each joint."""
    u, v = six.float().reshape(-1, 24, 2, 3).unbind(2)
    u = F.normalize(u, dim=-1)
    v = F.normalize(v - (v * u).sum(-1, keepdim=True) * u, dim=-1)
    return torch.stack((u, v, torch.linalg.cross(u, v)), dim=-1)


def crop_grid(device):
    # Centre 192 columns of the model's 256x256 square patch.
    y = torch.arange(-128, 128, dtype=torch.float32, device=device)
    x = torch.arange(-96, 96, dtype=torch.float32, device=device)
    return torch.stack(torch.meshgrid(x, y, indexing="xy"), dim=-1) / 256.0


def crops(rgb, boxes, grid):
    """Bilinear samples in raw sensor coordinates, without duplicating full frames."""
    h, w = rgb.shape[:2]
    boxes = boxes.to(grid)
    # boxes are (cx, cy, square side) in source pixels.
    xy = boxes[:, None, None, :2] + boxes[:, None, None, 2:] * grid
    uv = (xy + 0.5) * xy.new_tensor([2.0 / w, 2.0 / h]) - 1
    pixels = rgb.permute(2, 0, 1).float()[None].expand(len(boxes), -1, -1, -1)
    return F.grid_sample(pixels, uv, mode="bilinear", padding_mode="zeros", align_corners=False)


def attend(q, k, v, heads):
    def split(x):
        return x.unflatten(-1, (heads, -1)).transpose(1, 2)

    return F.scaled_dot_product_attention(split(q), split(k), split(v)).transpose(1, 2).flatten(2)


class HMR2:
    def __init__(self, checkpoint, device="cuda", dtype=torch.float16):
        self.device = torch.device(device)
        self.dtype = dtype
        self.w = {}
        for k, v in weights(checkpoint).items():
            if k.startswith(("backbone.", "smpl_head.")):
                # The small regression head benefits from FP32 on distant people.
                dt = dtype if k.startswith("backbone.") else torch.float32
                self.w[k] = v.to(device=self.device, dtype=dt)
        self.grid = crop_grid(self.device)
        self.mean = torch.tensor([123.675, 116.28, 103.53], device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor([58.395, 57.12, 57.375], device=self.device).view(1, 3, 1, 1)

    def linear(self, x, key):
        return F.linear(x, self.w[key + ".weight"], self.w.get(key + ".bias"))

    def norm(self, x, key, eps=1e-5):
        return F.layer_norm(x, x.shape[-1:], self.w[key + ".weight"], self.w[key + ".bias"], eps)

    def encode(self, rgb):
        x = ((rgb - self.mean) / self.std).to(dtype=self.dtype, memory_format=torch.channels_last)
        p = "backbone.patch_embed.proj."
        x = F.conv2d(x, self.w[p + "weight"], self.w[p + "bias"], stride=16, padding=2)
        pos = self.w["backbone.pos_embed"]
        x = x.flatten(2).transpose(1, 2) + pos[:, 1:] + pos[:, :1]
        for i in range(32):
            b = f"backbone.blocks.{i}."
            q, k, v = self.linear(self.norm(x, b + "norm1", 1e-6), b + "attn.qkv").chunk(3, -1)
            x = x + self.linear(attend(q, k, v, 16), b + "attn.proj")
            hidden = self.linear(self.norm(x, b + "norm2", 1e-6), b + "mlp.fc1")
            x = x + self.linear(F.gelu(hidden), b + "mlp.fc2")
        return self.norm(x, "backbone.last_norm", 1e-6).float()

    def decode(self, context):
        p = "smpl_head.transformer."
        # A single zero input token. Self-attention's one-element softmax is 1.
        x = self.w[p + "pos_embedding"] + self.w[p + "to_token_embedding.bias"]
        x = x.expand(context.shape[0], -1, -1)
        for i in range(6):
            base = p + f"transformer.layers.{i}."
            a, b, c = [base + f"{j}." for j in range(3)]
            v = self.linear(self.norm(x, a + "norm"), a + "fn.to_qkv").chunk(3, -1)[2]
            x = x + self.linear(v, a + "fn.to_out.0")
            q = self.linear(self.norm(x, b + "norm"), b + "fn.to_q")
            k, v = self.linear(context, b + "fn.to_kv").chunk(2, -1)
            x = x + self.linear(attend(q, k, v, 8), b + "fn.to_out.0")
            h = self.linear(self.norm(x, c + "norm"), c + "fn.net.0")
            x = x + self.linear(F.gelu(h), c + "fn.net.3")
        pose = self.linear(x[:, 0], "smpl_head.decpose") + self.w["smpl_head.init_body_pose"]
        shape = self.linear(x[:, 0], "smpl_head.decshape") + self.w["smpl_head.init_betas"]
        return rotation_matrices(pose), shape

    @torch.inference_mode()
    def __call__(self, rgb):
        return self.decode(self.encode(rgb))
