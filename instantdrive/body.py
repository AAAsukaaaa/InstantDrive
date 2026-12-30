"""Optional 24-joint initialization from user-provided, trusted SMPL files.

No model is distributed with InstantDrive. Use this branch only when you
have the required rights to the model and the input pose annotations.
"""

from __future__ import annotations

import pickle

import numpy as np
import torch
from scipy.spatial.transform import Rotation


class _Array:
    """Carrier for the value of a legacy chumpy array, without importing chumpy."""

    def __setstate__(self, state):
        self.x = state["x"]


class _TemplateReader(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "chumpy.ch" and name == "Ch":
            return _Array
        return super().find_class(module, name)


def rest_pose(model, betas):
    """Shape the supplied mesh, pose the two hips, and compute bind matrices."""
    with model.open("rb") as f:
        data = _TemplateReader(f, encoding="latin1").load()

    def tensor(key):
        value = data[key]
        if hasattr(value, "toarray"):
            value = value.toarray()
        if isinstance(value, _Array):
            value = value.x
        return torch.as_tensor(np.asarray(value), dtype=torch.float32)

    if betas.ndim != 2 or betas.shape[1] != 10:
        raise ValueError("Expected 10 shape coefficients per body")
    parents = torch.as_tensor(np.asarray(data["kintree_table"][0], dtype=np.int64)).clone()
    parents[0] = -1
    if len(parents) != 24 or any(p < 0 or p >= j for j, p in enumerate(parents.tolist()[1:], 1)):
        raise ValueError("Expected the neutral SMPL hierarchy with 24 joints")
    vertices = tensor("v_template") + torch.einsum("bi,vci->bvc", betas, tensor("shapedirs")[..., :10])
    weights = tensor("weights")
    if vertices.shape[1:] != (6890, 3) or weights.shape != (6890, 24):
        raise ValueError("Unsupported template dimensions")
    joints = torch.einsum("jv,bvc->bjc", tensor("J_regressor"), vertices)
    angles = np.zeros((24, 3))
    angles[1, 2], angles[2, 2] = np.pi / 6, -np.pi / 6
    rot = torch.from_numpy(Rotation.from_rotvec(angles).as_matrix()).float()
    offsets = torch.einsum("vci,i->vc", tensor("posedirs"), (rot[1:] - torch.eye(3)).flatten())
    local = torch.eye(4).repeat(len(betas), 24, 1, 1)
    local[:, :, :3, :3] = rot
    local[:, :, :3, 3] = joints
    local[:, 1:, :3, 3] -= joints[:, parents[1:]]
    for j, p in enumerate(parents.tolist()[1:], 1):
        local[:, j] = local[:, p] @ local[:, j]
    local[..., :3, 3] -= (local[..., :3, :3] @ joints[..., None]).squeeze(-1)
    blend = torch.einsum("vj,bjkl->bvkl", weights, local)
    posed = (blend[..., :3, :3] @ (vertices + offsets)[..., None]).squeeze(-1) + blend[..., :3, 3]
    template = {
        "_template_layer.parents": parents,
        "J_canonical": joints,
        "W": weights.expand(len(betas), -1, -1).contiguous(),
        "A0_inv": torch.linalg.inv(local),
    }
    return posed, template


def make_smpl(objects, human, cameras, cache, model):
    ids = [i for i, o in objects.items() if o["node"] == "SMPLNodes"]
    if not ids:
        return
    camera_rot = torch.stack([cam.cam_to_worlds[:, :3, :3] for cam in cameras], 1)
    betas, quats, masks = [], [], []
    for i in ids:
        item = human[i]
        mask = item["valid_mask"].bool() & torch.from_numpy(objects[i]["valid"])
        t = mask.nonzero().flatten()
        b = item["smpl"]
        betas.append(b["betas"][t[0]].float())
        selected = item["selected_cam_idx"][t].long().reshape(-1)
        orient = camera_rot[t, selected] @ b["global_orient"][t].reshape(-1, 3, 3).float()
        # Fill missing body estimates in the moving object's coordinates.
        # Track visibility is unchanged even when a nearby pose is borrowed.
        r = torch.from_numpy(objects[i]["poses"][:, :3, :3])
        match = (torch.arange(len(mask))[:, None] - t).abs().argmin(dim=1)
        root = r @ (r[t].mT @ orient)[match]
        root[t] = orient
        rotations = torch.cat((root[:, None], b["body_pose"][t[match]].float()), dim=1)
        q = Rotation.from_matrix(rotations.reshape(-1, 3, 3).numpy()).as_quat()
        q = torch.from_numpy(q[:, [3, 0, 1, 2]].copy()).float().reshape(len(mask), 24, 4)
        if not torch.isfinite(q).all():
            raise ValueError(f"Invalid rotations for body {i}")
        quats.append(q)
        masks.append(mask)
    vertices, template = rest_pose(model, torch.stack(betas))
    torch.save(
        {
            "ids": ids,
            "vertices": vertices.contiguous(),
            "quats": torch.stack(quats, 1),
            "measured": torch.stack(masks, 1),
            "template": template,
        },
        cache / "body.pt",
    )
