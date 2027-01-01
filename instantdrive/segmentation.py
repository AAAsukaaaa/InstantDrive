"""Inference-only SegFormer B5 for the 19-class Cityscapes checkpoint.

The decoder's four affine maps commute with bilinear upsampling. Fold the
fusion weights and frozen batch norm into those maps before transferring
them to CUDA. This avoids the 3072-channel high-resolution concatenation.
"""

import torch
import torch.nn.functional as F


class Segmenter:
    def __init__(self, checkpoint):
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        state = state.get("state_dict", state)
        weights = {k.removeprefix("module."): v for k, v in state.items()}
        head = {k[12:]: v.float() for k, v in weights.items() if k.startswith("decode_head.")}
        if head["linear_pred.weight"].shape != (19, 768, 1, 1):
            raise ValueError("Expected SegFormer B5 Cityscapes weights")
        bn = "linear_fuse.bn."
        scale = head[bn + "weight"] / (head[bn + "running_var"] + 1e-5).sqrt()
        bias = head[bn + "bias"] - scale * head[bn + "running_mean"]
        fuse = head["linear_fuse.conv.weight"][:, :, 0, 0] * scale[:, None]
        self.maps = {}
        for stage, part in zip((4, 3, 2, 1), fuse.chunk(4, dim=1)):
            name = f"linear_c{stage}.proj."
            self.maps[stage] = (part @ head[name + "weight"]).half().cuda()
            bias += part @ head[name + "bias"]
        self.bias = bias.half().cuda()
        self.pred = (
            head["linear_pred.weight"][:, :, 0, 0].half().cuda(),
            head["linear_pred.bias"].half().cuda(),
        )
        self.w = {}
        for name, w in weights.items():
            if name.startswith("backbone."):
                value = w.half().cuda()
                if w.ndim == 4:
                    value = value.contiguous(memory_format=torch.channels_last)
                self.w[name[9:]] = value
        self.mean = torch.tensor([123.675, 116.28, 103.53], device="cuda")
        self.std = torch.tensor([58.395, 57.12, 57.375], device="cuda")

    def params(self, key):
        return self.w[key + ".weight"], self.w[key + ".bias"]

    def norm(self, x, key, eps=1e-6):
        return F.layer_norm(x, (x.size(-1),), *self.params(key), eps)

    def conv(self, x, key, stride, padding=0, groups=1):
        y = F.conv2d(x.movedim(-1, 1), *self.params(key), stride, padding, groups=groups)
        return y.movedim(1, -1).contiguous()

    def block(self, x, key, reduction):
        b, h, w, c = x.shape
        u = self.norm(x, key + ".norm1")
        attn = key + ".attn."
        q = F.linear(u, *self.params(attn + "q")).view(b, h * w, c // 64, 64)
        if reduction > 1:
            u = self.norm(self.conv(u, attn + "sr", reduction), attn + "norm", 1e-5)
        kv = F.linear(u, *self.params(attn + "kv")).view(b, -1, 2, c // 64, 64)
        k, v = kv.transpose(1, 3).unbind(2)
        y = F.scaled_dot_product_attention(q.transpose(1, 2), k, v)
        x = x + F.linear(y.transpose(1, 2).reshape(b, h, w, c), *self.params(attn + "proj"))
        u = F.linear(self.norm(x, key + ".norm2"), *self.params(key + ".mlp.fc1"))
        u = self.conv(u, key + ".mlp.dwconv.dwconv", 1, 1, groups=u.size(-1))
        return x + F.linear(F.gelu(u), *self.params(key + ".mlp.fc2"))

    @torch.inference_mode()
    def __call__(self, rgb):
        x = ((rgb.float() - self.mean) / self.std).half()
        for i, depth in enumerate((3, 6, 40, 3), 1):
            embed = f"patch_embed{i}."
            x = self.conv(x, embed + "proj", 4 if i == 1 else 2, 3 if i == 1 else 1)
            x = self.norm(x, embed + "norm", 1e-5)
            for j in range(depth):
                x = self.block(x, f"block{i}.{j}", 16 >> i)
            x = self.norm(x, f"norm{i}")
            y = F.linear(x, self.maps[i])
            if i == 1:
                features = y
            else:
                features.add_(
                    F.interpolate(
                        y.movedim(-1, 1), features.shape[1:3], mode="bilinear", align_corners=False
                    ).movedim(1, -1)
                )
        logits = F.linear((features + self.bias).relu_(), *self.pred)
        logits = F.interpolate(logits.movedim(-1, 1), rgb.shape[1:3], mode="bilinear", align_corners=False)
        return logits.argmax(1).byte()
