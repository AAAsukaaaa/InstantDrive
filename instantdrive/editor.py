"""Optional Tk desktop editor. All rendering stays on the local CUDA device."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import ClassVar

import numpy as np
import torch

from .actor_brush import actor_brush, actor_range, apply_actor_edits, pick_actor
from .checkpoint import Renderer, write_json
from .layers import (
    Transform,
    adjust_pose,
    compose_layers,
    export_layers,
    motion_curve,
    original_visibility,
    read_changes,
    save_composition,
    set_visibility,
)
from .static_edits import EDIT_FIELDS, brush, operation, pick_static
from .track_index import best_view


def match_view_yaw(transform, center, original, moved, frame, frames, *, keyframe=False):
    """Rotate about world Z so one selected camera sees the same horizontal bearing.

    Compute the angle between rays, independent of sensor roll. This changes
    the object's heading in the scene. It cannot recover unobserved surfaces.
    """
    delta = np.asarray([original, moved], dtype=np.float64) - np.asarray(center, dtype=np.float64)
    if delta.shape != (2, 3) or not np.isfinite(delta).all() or not 0 <= frame < frames:
        raise ValueError("Invalid camera center, actor position, or frame")
    rays = delta[:, :2]
    if np.any(np.linalg.norm(rays, axis=1) < 0.05):
        raise ValueError("Actor is too close to the camera's vertical axis")
    (x0, y0), (x1, y1) = rays
    heading = float(np.degrees(np.arctan2(x0 * y1 - y0 * x1, x0 * x1 + y0 * y1)))
    extra = motion_curve(transform.keys, frames)[frame] if transform.keys else np.zeros(4)
    # The key and trajectory headings add together. Replace exactly one of them.
    yaw = (heading - (transform.yaw if keyframe else float(extra[3])) + 180) % 360 - 180
    if not keyframe:
        return replace(transform, yaw=yaw)
    keys = [k for k in transform.keys if k[0] != frame]
    keys.append((frame, *extra[:3].tolist(), yaw))
    return replace(transform, keys=tuple(sorted(keys)))


class LiveScene:
    """All changes are relative to a frozen copy of the loaded trajectories."""

    def __init__(self, folder):
        self.folder = Path(folder).resolve()
        if self.folder.is_file():
            self.folder = self.folder.parent
        self.model = compose_layers(self.folder)
        self.renderer = Renderer(self.model)
        self.tracks = self.model["tracks"]
        self.ids = [t["id"] for t in self.tracks]
        t = self.model["tensors"]
        self.poses = t["poses"].clone()
        self.visible = t["valid"].clone()
        self.timeline = original_visibility(self.model)
        self.initial = {
            key: Transform(hidden=str(key) in self.model.get("hidden_tracks", {})) for key in self.ids
        }
        self.edits = {}
        self.brushes = []
        self._dirty_ranges = set()
        self._last = None
        self._rev = 0

    def set(self, track_id, transform):
        j = self.ids.index(track_id)
        delta = np.asarray(transform.offset, dtype=np.float64)
        if delta.shape != (3,) or not np.isfinite(delta).all() or not np.isfinite(transform.yaw):
            raise ValueError("Invalid transform")
        t = self.model["tensors"]
        active = self.timeline[:, j]
        self.visible[:, j] = active if not transform.hidden else False
        dst = self.poses[:, j]
        dst.copy_(t["poses"][:, j])
        adjust_pose(dst.numpy(), active.numpy(), delta, transform.yaw, transform.keys)
        if transform == self.initial[track_id]:
            self.edits.pop(track_id, None)
        else:
            self.edits[track_id] = transform
        self._rev += 1

    def _apply_brushes(self, changes, *, strict=False):
        # Restore only the ranges touched in the previous preview. Static
        # background and different object IDs never share a brush selection.
        buffers = {key: getattr(self.renderer.params, key) for key in EDIT_FIELDS}
        for start, end in self._dirty_ranges:
            for name, buf in buffers.items():
                buf[start:end].copy_(self.model["tensors"][name][start:end])
        self._dirty_ranges.clear()
        count = 0
        for edit in changes:
            if "id" in edit:
                start, end, _ = actor_range(self.model, edit["id"])
                self._dirty_ranges.add((start, end))
                count = actor_brush(self.model, buffers, edit)
            else:
                start = self.model["offsets"][-1]
                self._dirty_ranges.add((start, None))
                count = brush(buffers, start, edit)
            if strict and not count:
                raise ValueError("No matching Gaussian centers in brush")
        self._last = None
        return count

    def edit_points(self, edit, preview=False):
        count = self._apply_brushes([*self.brushes, edit])
        if count and not preview:
            self.brushes.append(edit)
        elif not count and not preview:
            self._apply_brushes(self.brushes)
        return count

    def undo_brush(self):
        if not self.brushes:
            return None
        edit = self.brushes.pop()
        self._apply_brushes(self.brushes)
        return edit

    def align_heading(self, track_id, frame, camera, *, keyframe=False):
        t = self.model["tensors"]
        j = self.ids.index(track_id)
        frames = self.model["frames"]
        if not (0 <= frame < frames and 0 <= camera < len(self.model["cameras"])):
            raise ValueError("Camera or frame outside scene")
        if not self.timeline[frame, j]:
            raise ValueError("Choose a frame where the track exists")
        edit = match_view_yaw(
            self.edits.get(track_id, self.initial[track_id]),
            t["center"][frame * len(self.model["cameras"]) + camera].numpy(),
            t["poses"][frame, j, :3, 3].numpy(),
            self.poses[frame, j, :3, 3].numpy(),
            frame,
            frames,
            keyframe=keyframe,
        )
        self.set(track_id, edit)
        return edit

    def actor_anchor(self, frame, camera, track_id, x, y):
        self.render(frame, camera, "solo", track_id)
        return pick_actor(self.renderer, track_id, frame, camera, x, y)

    def static_anchor(self, frame, camera, x, y):
        self.render(frame, camera, "static")
        return pick_static(self.renderer, frame, camera, x, y)

    def reset_track(self, key):
        self.set(key, self.initial[key])
        keep = [e for e in self.brushes if e.get("id") != key]
        if len(keep) != len(self.brushes):
            self.brushes = keep
            self._apply_brushes(keep)

    def reset(self):
        self.brushes.clear()
        self._apply_brushes([])
        for key in list(self.edits):
            self.set(key, self.initial[key])

    def render(self, frame, camera, mode="all", selected=None):
        """Layer visibility modes are previews. Saving always keeps the entire edited scene."""
        key = (self._rev, mode, selected if mode == "solo" else None)
        if key != self._last:
            if mode == "source" and self._dirty_ranges:
                self._apply_brushes([])
            elif mode != "source" and self.brushes and not self._dirty_ranges:
                self._apply_brushes(self.brushes)
            valid, poses = self.visible, self.poses
            if mode == "source":
                poses = self.model["tensors"]["poses"]
                valid = self.model["tensors"]["valid"]
            elif mode == "static":
                valid = torch.zeros_like(valid)
            elif mode == "solo":
                col = self.ids.index(selected)
                valid = torch.zeros_like(valid)
                valid[:, col] = self.visible[:, col]
            elif mode not in ("all", "dynamic"):
                raise ValueError(f"Unknown display mode {mode}")
            self.renderer.update_tracks(poses, valid, objects_only=mode in ("solo", "dynamic"))
            self._last = key
        return self.renderer.render(frame, camera)

    def project(self, frame, camera, source=False):
        """Projected object origins for picking, sorted front to back."""
        t = self.model["tensors"]
        poses = t["poses"] if source else self.poses
        visible = t["valid"] if source else self.visible
        centers = poses[frame, :, :3, 3].numpy()
        view = t["view"][frame * len(self.model["cameras"]) + camera].numpy()
        k = np.asarray(self.model["cameras"][camera]["K"])
        cam = centers @ view[:3, :3] + view[3, :3]
        width, height = self.renderer.shapes[camera]
        uvz = cam @ k.T
        result = []
        for j in np.argsort(uvz[:, 2]):
            x, y, z = uvz[j]
            if z <= 0.2 or not visible[frame, j]:
                continue
            x, y = x / z, y / z
            if 0 <= x < width and 0 <= y < height:
                result.append((self.ids[j], x, y))
        return result

    def best_view(self, track_id):
        """Choose a close view with the centre inside the camera frustum."""
        j = self.ids.index(track_id)
        return best_view(self.model, self.poses[:, j], self.timeline[:, j])

    def changes(self, frame, camera=None, selected=None):
        """A lightweight edit log relative to the originally opened layers."""
        return {
            "scene": self.model["scene"],
            "frame": frame,
            "camera": camera,
            "selected": selected,
            "static": [e for e in self.brushes if "id" not in e],
            "actor_brushes": [e for e in self.brushes if "id" in e],
            "brush_order": "".join("a" if "id" in e else "s" for e in self.brushes),
            "changes": [
                {
                    "id": k,
                    "translation_m": list(t.offset),
                    "yaw_deg": t.yaw,
                    "hidden": t.hidden,
                    "keyframes": list(t.keys),
                }
                for k, t in self.edits.items()
            ],
        }

    def save_changes(self, parent, frame, camera=None, selected=None):
        parent = Path(parent)
        parent.mkdir(parents=True, exist_ok=True)
        path = parent / datetime.now().strftime("changes_%Y%m%d_%H%M%S_%f.json")
        write_json(path, self.changes(frame, camera, selected))
        return path

    def load_changes(self, source):
        """Replace edits, restoring the previous preview if any brush fails."""
        transforms, brushes, view = read_changes(self.model, source)
        previous = list(self.brushes) if self._dirty_ranges else []
        try:
            self._apply_brushes(brushes, strict=True)
        except Exception:
            self._apply_brushes(previous)
            raise
        # Trajectories use the original poses, so re-opening a file is idempotent.
        for k in self.edits.keys() - transforms.keys():
            self.set(k, self.initial[k])
        for k, transform in transforms.items():
            self.set(k, transform)
        self.brushes = brushes
        return view

    def save(self, parent, frame, camera=None, selected=None):
        out = Path(parent) / datetime.now().strftime("edit_%Y%m%d_%H%M%S_%f")
        state = dict(self.model)
        state["tensors"] = dict(state["tensors"], poses=self.poses, valid=self.visible)
        if not torch.equal(self.poses, self.model["tensors"]["poses"]):
            state["tensors"].setdefault("appearance_poses", self.model["tensors"]["poses"])
        static = [e for e in self.brushes if "id" not in e]
        dynamic = [e for e in self.brushes if "id" in e]
        if self.brushes:
            # Saving in compare mode must preserve the edits, not the preview.
            from .static_edits import apply_edits

            for key in EDIT_FIELDS:
                state["tensors"][key] = state["tensors"][key].clone()
            apply_edits(state, static)
            apply_actor_edits(state, dynamic)
        state["tracks"] = [dict(track) for track in self.tracks]
        hidden = {key for key in self.ids if self.edits.get(key, self.initial[key]).hidden}
        set_visibility(state, self.timeline, hidden)
        save_composition(state, out)
        write_json(out / "changes.json", self.changes(frame, camera, selected))
        export_layers(state, out / "layers", frame)
        return out


class Editor:
    MODES = (("all", "合成"), ("source", "原始"), ("static", "静态"), ("dynamic", "动态"), ("solo", "所选"))
    TYPES: ClassVar = {"Vehicle": "车辆", "Pedestrian": "行人", "Cyclist": "骑行者"}

    def __init__(self, root, scene, output, frame=None, camera=0, actor=None):
        import tkinter as tk
        from tkinter import ttk

        self.root, self.scene, self.output = root, scene, Path(output)
        self.saved = (dict(self.scene.edits), list(self.scene.brushes))
        self.frames = scene.model["frames"]
        self.playing = False
        self.pending = None
        self.locked = True
        self.hits = []
        self.bg, self.panel, self.fg = "#10151c", "#1a2330", "#eef3f9"
        self.accent, self.muted = "#74e5c0", "#aec0d3"
        active = scene.model["tensors"]["valid"].sum(1)
        if frame is None:
            choices = torch.where(active == active.max())[0]
            frame = int(choices[len(choices) // 2])
        if not 0 <= frame < self.frames:
            raise ValueError("Frame outside scene")
        self.frame, self.camera = tk.IntVar(root, frame), tk.IntVar(root, camera)
        self.mode = tk.StringVar(root, "all")
        self.hidden, self.mark = tk.BooleanVar(root), tk.BooleanVar(root, True)
        self.values = [tk.DoubleVar(root) for _ in range(4)]
        self.key_mode = tk.BooleanVar(root, False)
        self.key_info = tk.StringVar(root)
        self.status, self.counter = tk.StringVar(root), tk.StringVar(root)
        self.description = tk.StringVar(root)
        self.numbers = [tk.StringVar(root) for _ in range(4)]
        self.font = (
            "Microsoft YaHei UI" if root.tk.call("tk", "windowingsystem") == "win32" else "TkDefaultFont"
        )
        root.title(f"InstantDrive    /    {scene.model['scene']}    ·    场景编辑")
        root.configure(bg=self.bg)
        width = min(1350, root.winfo_screenwidth() - 45)
        height = min(870, root.winfo_screenheight() - 100)
        root.geometry(f"{max(900, width)}x{max(620, height)}")
        root.minsize(900, 620)
        root.rowconfigure(1, weight=1)
        root.columnconfigure(0, weight=1)
        root.option_add("*TCombobox*Listbox.font", (self.font, 10))

        def label(parent, message, color=None, size=10, bold=False, **options):
            return tk.Label(
                parent,
                text=message,
                font=(self.font, size, "bold" if bold else "normal"),
                fg=color or self.fg,
                bg=parent.cget("bg"),
                anchor="w",
                **options,
            )

        def button(parent, message, command, primary=False):
            return tk.Button(
                parent,
                text=message,
                command=command,
                font=(self.font, 10, "bold"),
                bg=self.accent if primary else "#2a384b",
                fg=self.bg if primary else self.fg,
                activebackground=self.accent,
                activeforeground=self.bg,
                relief="flat",
                borderwidth=0,
                padx=11,
                pady=6,
                cursor="hand2",
            )

        def check(parent, message, variable, command):
            return tk.Checkbutton(
                parent,
                text=message,
                variable=variable,
                command=command,
                bg=self.panel,
                selectcolor=self.bg,
                fg=self.fg,
                activebackground=self.panel,
                activeforeground=self.accent,
                font=(self.font, 10),
                highlightthickness=0,
                cursor="hand2",
            )

        header = tk.Frame(root, bg=self.bg)
        header.grid(row=0, column=0, columnspan=2, sticky="ew", padx=18, pady=(12, 10))
        label(header, "InstantDrive", self.accent, 16, True).pack(side="left")
        label(
            header,
            f"    /    WAYMO   {scene.model['scene']}     ·     {len(scene.tracks)} 条轨迹",
            self.muted,
        ).pack(side="left")
        button(header, "保存场景副本", self.save, True).pack(side="right")
        button(header, "保存记录", self.save_log).pack(side="right", padx=8)
        button(header, "打开记录", self.open_log).pack(side="right")
        button(header, "导出当前画面", self.snapshot).pack(side="right", padx=8)

        left = tk.Frame(root, bg=self.bg)
        left.grid(row=1, column=0, padx=(18, 12), sticky="nsew")
        left.columnconfigure(0, weight=1)
        left.rowconfigure(1, weight=1)
        nav = tk.Frame(left, bg=self.bg)
        nav.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        for name, title in self.MODES:
            tk.Radiobutton(
                nav,
                text=title,
                value=name,
                variable=self.mode,
                command=self.queue,
                indicatoron=False,
                font=(self.font, 10, "bold"),
                fg=self.fg,
                bg=self.panel,
                selectcolor="#246656",
                activeforeground="white",
                activebackground="#246656",
                relief="flat",
                offrelief="flat",
                bd=0,
                padx=11,
                pady=5,
                cursor="hand2",
            ).pack(side="left", padx=(0, 4))
        self.view = ttk.Combobox(
            nav,
            state="readonly",
            width=13,
            font=(self.font, 10),
            values=(
                ("0   正前", "1   左前", "2   右前", "3   左后", "4   右后", "5   正后")
                if len(self.scene.model["cameras"]) == 6
                else ("0   正前", "1   左前", "2   右前", "3   左侧", "4   右侧")
            ),
        )
        self.view.current(camera)
        self.view.bind("<<ComboboxSelected>>", self.switch_camera)
        self.view.pack(side="right", pady=2)
        self.canvas = tk.Canvas(left, bg="#070a0f", highlightthickness=0, width=500, height=320)
        self.canvas.grid(row=1, column=0, sticky="nsew")
        self.canvas.bind("<Configure>", self.queue)
        self.canvas.bind("<Button-1>", self.pick)
        self.canvas.bind("<Button-3>", self.select_points)
        self.viewport = None
        timeline = tk.Frame(left, bg=self.bg)
        timeline.grid(row=2, column=0, sticky="ew", pady=(10, 3))
        self.play_btn = button(timeline, "播放", self.toggle)
        self.play_btn.pack(side="left")
        label(timeline, "", self.muted, textvariable=self.counter).pack(side="right", padx=(10, 0))
        tk.Scale(
            timeline,
            orient="horizontal",
            variable=self.frame,
            from_=0,
            to=self.frames - 1,
            command=self.queue,
            highlightthickness=0,
            troughcolor="#2a384b",
            bg=self.accent,
            activebackground="white",
            bd=0,
            sliderlength=13,
            width=10,
            showvalue=False,
        ).pack(side="left", fill="x", expand=True, padx=(12, 0))

        side = tk.Frame(root, bg=self.panel, padx=16, pady=12)
        side.grid(row=1, column=1, sticky="nsew", padx=(0, 18))
        top = tk.Frame(side, bg=self.panel)
        top.pack(fill="x")
        label(top, "动态目标", size=12, bold=True).pack(side="left")
        button(top, "定位目标", self.locate).pack(side="right")
        self.choice = ttk.Combobox(
            side,
            state="readonly",
            width=29,
            font=(self.font, 10),
            values=[
                f"ID {t['id']:03d}     {self.TYPES.get(t['kind'], t['kind'])}   ·   {t['points']:,} 点"
                for t in scene.tracks
            ],
        )
        self.choice.bind("<<ComboboxSelected>>", self.select)
        self.choice.pack(fill="x", pady=(6, 3))
        label(side, "", self.muted, 9, textvariable=self.description).pack(fill="x")
        toggles = tk.Frame(side, bg=self.panel)
        toggles.pack(fill="x", pady=(3, 6))
        check(toggles, "隐藏目标", self.hidden, self.hide_actor).pack(side="left")
        check(toggles, "标记 ID", self.mark, self.queue).pack(side="right")
        keybar = tk.Frame(side, bg=self.panel)
        keybar.pack(fill="x", pady=(2, 1))
        check(keybar, "关键帧", self.key_mode, self.select).pack(side="left")
        button(keybar, "打点", self.add_key).pack(side="left", padx=4)
        button(keybar, "删点", self.remove_key).pack(side="left")
        label(side, "", self.accent, 9, textvariable=self.key_info).pack(fill="x")
        for i, (name, limit, step) in enumerate(
            (("X   前后", 15, 0.05), ("Y   左右", 10, 0.05), ("Z   高度", 4, 0.05), ("朝向", 180, 0.1))
        ):
            line = tk.Frame(side, bg=self.panel)
            line.pack(fill="x", pady=(5, 0))
            label(line, name).pack(side="left")
            label(line, "", self.accent, textvariable=self.numbers[i]).pack(side="right")
            tk.Scale(
                side,
                orient="horizontal",
                from_=-limit,
                to=limit,
                resolution=step,
                variable=self.values[i],
                command=self.apply,
                showvalue=False,
                troughcolor="#334357",
                bg=self.accent,
                activebackground="white",
                width=10,
                bd=0,
                highlightthickness=0,
                sliderlength=14,
            ).pack(fill="x", pady=(4, 6))
        actions = tk.Frame(side, bg=self.panel)
        actions.pack(fill="x", pady=(10, 4))
        button(actions, "保持观察角", self.align_heading).pack(side="left")
        button(actions, "还原目标", self.reset_track).pack(side="left", padx=4)
        button(actions, "还原全部", self.reset_all).pack(side="right")
        label(
            side,
            "右键改背景，「所选」视图右键改目标\nCtrl+Z 撤销笔刷，保存包含完整场景",
            self.muted,
            9,
            justify="left",
            wraplength=250,
        ).pack(anchor="w", pady=(8, 0))
        label(root, "", self.muted, 9, textvariable=self.status).grid(
            row=2, column=0, columnspan=2, sticky="ew", padx=18, pady=(4, 8)
        )
        root.bind("<Control-s>", self.save)
        root.bind("<Control-Shift-S>", self.save_log)
        root.bind("<Control-o>", self.open_log)
        self.frame.trace_add("write", self.follow_frame)
        root.bind("<Control-z>", self.undo_brush)
        root.bind("<Left>", lambda e: self.step(-1))
        root.bind("<Right>", lambda e: self.step(1))
        root.bind("<space>", self.toggle)
        root.protocol("WM_DELETE_WINDOW", self.close)
        if actor is None:
            hits = scene.project(frame, camera)
            actor = hits[0][0] if hits else scene.ids[0]
        self.choice.current(scene.ids.index(actor))
        self.locked = False
        self.select()

    @property
    def track_id(self):
        return self.scene.ids[self.choice.current()]

    def current_edit(self):
        return self.scene.edits.get(self.track_id, self.scene.initial[self.track_id])

    def follow_frame(self, *_):
        if not self.locked and self.key_mode.get():
            self.select()

    def key_label(self):
        keys = [k[0] for k in self.current_edit().keys]
        frame = self.frame.get()
        if not self.key_mode.get():
            self.key_info.set(f"整条轨迹调整   ·   {len(keys)} 个关键帧")
        else:
            left = max((k for k in keys if k < frame), default="—")
            right = min((k for k in keys if k > frame), default="—")
            at = "已打点" if frame in keys else "滑动即打点"
            self.key_info.set(f"{left}    ‹    {at}    ›    {right}")

    def add_key(self):
        if self.playing:
            self.toggle()
        self.key_mode.set(True)
        self.select()
        self.apply()

    def remove_key(self):
        edit = self.current_edit()
        keys = tuple(k for k in edit.keys if k[0] != self.frame.get())
        self.scene.set(self.track_id, replace(edit, keys=keys))
        self.select()

    def hide_actor(self):
        self.scene.set(self.track_id, replace(self.current_edit(), hidden=self.hidden.get()))
        if self.mode.get() in ("source", "static"):
            self.mode.set("all")
        self.queue()

    def select(self, *_):
        edit = self.current_edit()
        self.key_label()
        values = (*edit.offset, edit.yaw)
        if self.key_mode.get():
            values = motion_curve(edit.keys, self.frames)[self.frame.get()] if edit.keys else (0, 0, 0, 0)
        self.locked = True
        self.hidden.set(edit.hidden)
        for variable, x in zip(self.values, values):
            variable.set(x)
        self.locked = False
        self.readouts()
        self.queue()

    def align_heading(self):
        from tkinter import messagebox

        if self.playing:
            self.toggle()
        try:
            self.scene.align_heading(
                self.track_id, self.frame.get(), self.camera.get(), keyframe=self.key_mode.get()
            )
        except ValueError as exc:
            messagebox.showerror("请先定位目标并选择有效帧", str(exc), parent=self.root)
            return
        if self.mode.get() in ("source", "static"):
            self.mode.set("all")
        self.select()

    def locate(self):
        best = self.scene.best_view(self.track_id)
        if best is None:
            self.status.set("选中目标的中心在五路画面之外")
            return
        if self.playing:
            self.toggle()
        f, camera = best
        self.view.current(camera)
        self.frame.set(f)
        if self.mode.get() in ("source", "static"):
            self.mode.set("all")
        self.switch_camera()

    def pick(self, event):
        if self.hits:
            distances = [(np.hypot(event.x - x, event.y - y), track) for track, x, y in self.hits]
            dist, track = min(distances)
            if dist < 50:
                self.choice.current(self.scene.ids.index(track))
                self.select()

    def undo_brush(self, *_):
        edit = self.scene.undo_brush()
        if edit:
            if "id" in edit:
                self.mode.set("all")
            elif self.mode.get() not in ("static", "all"):
                self.mode.set("static")
            self.queue()
        return "break"

    def select_points(self, event):
        if self.viewport is None:
            return
        if self.playing:
            self.toggle()
        ox, oy, sx, sy = self.viewport
        x, y = int(np.floor((event.x - ox) * sx)), int(np.floor((event.y - oy) * sy))
        if self.mode.get() == "solo":
            center = self.scene.actor_anchor(self.frame.get(), self.camera.get(), self.track_id, x, y)
            if center is None:
                self.status.set("没有选到目标高斯，请在目标上右击。可以先点击定位目标")
                return
            self.point_dialog(center, self.track_id)
            return
        center = self.scene.static_anchor(self.frame.get(), self.camera.get(), x, y)
        if center is None:
            self.status.set("没有选到静态表面，请在道路或建筑物上右击")
            return
        self.mode.set("static")
        self.point_dialog(center)

    def point_dialog(self, center, track_id=None):
        import tkinter as tk
        from tkinter import ttk

        popup = tk.Toplevel(self.root, bg=self.panel, padx=17, pady=16)
        actor = track_id is not None
        bound = actor and actor_range(self.scene.model, track_id)[2]
        title = f"目标 {track_id}" if actor else "静态层"
        popup.title(title + "  ·  球形选区")
        popup.transient(self.root)
        popup.geometry(
            f"+{self.root.winfo_rootx() + self.root.winfo_width() - 345}+{self.root.winfo_rooty() + 68}"
        )
        popup.resizable(False, False)

        def label(text, **kw):
            tk.Label(
                popup, text=text, bg=self.panel, fg=self.fg, font=(self.font, 10), anchor="w", **kw
            ).pack(fill="x")

        label(("局部坐标  " if actor else "世界坐标  ") + "   ".join(f"{k:.2f}" for k in center) + "  m")
        label("绑定点可改色、限制尺度或隐藏。" if bound else "青色为选区预览。调节后点应用写入。")
        channels = {
            "亮度": (1, 1, 1),
            "红色": (1, 0, 0),
            "绿色": (0, 1, 0),
            "蓝色": (0, 0, 1),
            "暖色": (1, 0.26, -0.58),
            "冷色": (-0.52, 0.1, 1),
        }
        tone = tk.StringVar(popup, "亮度")
        values = []
        hidden = tk.BooleanVar(popup, False)
        count = tk.StringVar(popup)
        ready = False

        def change(mark=False):
            radius, x, y, z, light, limit = [q.get() for q in values]
            edit = operation(
                center,
                radius,
                (x, y, z),
                (-0.2, 0.55, 0.35) if mark else tuple(light * q for q in channels[tone.get()]),
                False if mark else hidden.get(),
                max_scale_m=0 if mark else limit,
            )
            if actor:
                edit["id"] = track_id
            return edit

        def preview(*_, mark=False):
            if ready:
                n = self.scene.edit_points(change(mark), preview=True)
                count.set(f"选中 {n:,} 个高斯点")
                self.queue()

        def close(save=False):
            if save:
                edit = change()
                if not self.scene.edit_points(edit):
                    count.set("选区没有点，请稍微增大半径")
                    return
            else:
                self.scene._apply_brushes(self.scene.brushes)
            popup.grab_release()
            popup.destroy()
            self.queue()

        for title, low, high, step, initial in (
            (
                "选区半径  m",
                0.01 if actor else 0.05,
                5 if actor else 8,
                0.01 if actor else 0.05,
                0.2 if actor else 0.65,
            ),
            ("前后  X", -8, 8, 0.05, 0),
            ("左右  Y", -8, 8, 0.05, 0),
            ("高度  Z", -4, 4, 0.05, 0),
            ("颜色增量", -0.7, 0.7, 0.01, 0),
            ("单点尺度上限  m  ·  0 关闭", 0, 1.5, 0.01, 0),
        ):
            v = tk.DoubleVar(popup, initial)
            values.append(v)
            if bound and 2 <= len(values) <= 4:
                continue
            if len(values) == 5:
                channel = ttk.Combobox(popup, textvariable=tone, values=tuple(channels), state="readonly")
                channel.pack(fill="x", pady=4)
                channel.bind("<<ComboboxSelected>>", preview)
            tk.Scale(
                popup,
                orient="horizontal",
                length=270,
                label=title,
                from_=low,
                to=high,
                resolution=step,
                variable=v,
                command=preview,
                bg=self.panel,
                fg=self.fg,
                highlightthickness=0,
                activebackground=self.accent,
                troughcolor=self.bg,
                sliderlength=14,
                width=11,
            ).pack(fill="x", pady=2)
        tk.Checkbutton(
            popup,
            text="隐藏选区",
            variable=hidden,
            command=preview,
            font=(self.font, 10),
            bg=self.panel,
            fg=self.fg,
            selectcolor=self.bg,
            activebackground=self.panel,
            activeforeground=self.accent,
            highlightthickness=0,
        ).pack(anchor="w")
        label("", textvariable=count)
        buttons = tk.Frame(popup, bg=self.panel, pady=8)
        buttons.pack(fill="x")
        for title, cmd in (
            ("标记选区", lambda: preview(mark=True)),
            ("取消", close),
            ("应用", lambda: close(True)),
        ):
            ttk.Button(buttons, text=title, command=cmd).pack(side="left", padx=3)
        popup.bind("<Escape>", lambda _: close())
        popup.protocol("WM_DELETE_WINDOW", close)
        popup.grab_set()
        ready = True
        preview(mark=True)
        return popup

    def readouts(self):
        for i, v in enumerate(self.values):
            self.numbers[i].set(f"{v.get():+.2f} m" if i < 3 else f"{v.get():+.2f}°")

    def apply(self, *_):
        if self.locked:
            return
        self.readouts()
        dx, dy, dz, yaw = [v.get() for v in self.values]
        edit = self.current_edit()
        if self.key_mode.get():
            if self.playing:
                self.toggle()
            frame = self.frame.get()
            keys = [k for k in edit.keys if k[0] != frame]
            keys.append((frame, dx, dy, dz, yaw))
            edit = replace(edit, keys=tuple(sorted(keys)), hidden=self.hidden.get())
        else:
            edit = Transform((dx, dy, dz), yaw, self.hidden.get(), edit.keys)
        self.scene.set(self.track_id, edit)
        self.key_label()
        if self.mode.get() in ("source", "static"):
            self.mode.set("all")
        self.queue()

    def reset_track(self):
        self.scene.reset_track(self.track_id)
        self.select()

    def reset_all(self):
        self.scene.reset()
        self.select()

    def switch_camera(self, *_):
        self.camera.set(self.view.current())
        self.queue()

    def queue(self, *_):
        if not self.locked and self.pending is None:
            self.pending = self.root.after_idle(self.refresh)

    def refresh(self):
        from PIL import Image, ImageTk

        self.pending = None
        f, cam = self.frame.get(), self.camera.get()
        mode = self.mode.get()
        track = self.track_id
        result = self.scene.render(f, cam, mode, track)
        self.image = Image.fromarray((result.permute(1, 2, 0) * 255).round().byte().cpu().numpy())
        cw, ch = self.canvas.winfo_width(), self.canvas.winfo_height()
        w, h = self.image.size
        scale = min(cw / w, ch / h)
        size = max(1, round(w * scale)), max(1, round(h * scale))
        ox, oy = (cw - size[0]) // 2, (ch - size[1]) // 2
        self.viewport = (ox, oy, w / size[0], h / size[1])
        self.photo = ImageTk.PhotoImage(
            self.image.resize(size, Image.Resampling.BILINEAR), master=self.root
        )
        self.canvas.delete("all")
        self.canvas.create_image(ox, oy, anchor="nw", image=self.photo)
        self.hits = []
        if mode != "static" and self.mark.get():
            for key, x, y in reversed(self.scene.project(f, cam, mode == "source")):
                if mode == "solo" and key != track:
                    continue
                x, y = x * scale + ox, y * scale + oy
                color = self.accent if key == track else "#e6edf5"
                self.canvas.create_rectangle(x - 16, y - 10, x + 16, y + 10, fill="#131f2b", outline=color)
                self.canvas.create_text(x, y, text=str(key), font=(self.font, 9, "bold"), fill=color)
                self.hits.append((key, x, y))
        self.counter.set(f"{f:03d} / {self.frames - 1:03d}")
        v = self.scene.timeline[:, self.choice.current()]
        indices = torch.where(v)[0]
        span = f"{int(indices[0])} – {int(indices[-1])} 帧" if len(indices) else "无可用帧"
        current = "在当前时刻" if v[f] else "当前时刻未出现"
        self.description.set(f"{span}   ·   {current}")
        self.status.set(
            f"{w} × {h}     /     CUDA     /     已调整 {len(self.scene.edits)} 个目标和 {len(self.scene.brushes)} 处笔刷     ·     方向键切帧     空格播放     Ctrl+S 保存"
        )

    def step(self, delta):
        self.frame.set((self.frame.get() + delta) % self.frames)
        self.queue()
        return "break"

    def tick(self):
        if self.playing:
            self.step(1)
            self._tick = self.root.after(round(1000 / self.scene.model.get("fps", 10.0)), self.tick)

    def toggle(self, *_):
        self.playing = not self.playing
        self.play_btn.configure(text="暂停" if self.playing else "播放")
        if self.playing:
            self.tick()
        else:
            self.root.after_cancel(self._tick)
        return "break"

    def save_log(self, *_):
        from tkinter import messagebox

        try:
            path = self.scene.save_changes(self.output, self.frame.get(), self.camera.get(), self.track_id)
        except (OSError, ValueError, RuntimeError) as exc:
            messagebox.showerror("记录保存失败", str(exc), parent=self.root)
        else:
            self.saved = (dict(self.scene.edits), list(self.scene.brushes))
            self.status.set(f"已保存编辑记录    {path}")
            messagebox.showinfo(
                "编辑记录已保存", f"在这份原始图层上打开记录可继续调整。\n{path}", parent=self.root
            )
        return "break"

    def open_log(self, *_):
        from tkinter import filedialog, messagebox

        if self.playing:
            self.toggle()
        path = filedialog.askopenfilename(
            title="打开相对于当前图层的编辑记录",
            parent=self.root,
            initialdir=self.output if self.output.is_dir() else self.scene.folder.parent,
            filetypes=[("InstantDrive JSON", "*.json")],
        )
        if not path:
            return "break"
        if (self.scene.edits, self.scene.brushes) != self.saved and not messagebox.askyesno(
            "替换编辑", "打开记录会替换当前未保存的调整。继续吗？", parent=self.root
        ):
            return "break"
        try:
            frame, camera, actor = self.scene.load_changes(path)
        except (OSError, TypeError, ValueError, RuntimeError, KeyError, OverflowError) as exc:
            messagebox.showerror("无法载入记录", str(exc), parent=self.root)
            return "break"
        self.saved = (dict(self.scene.edits), list(self.scene.brushes))
        self.mode.set("all")
        self.key_mode.set(False)
        if actor is None:
            actor = next(iter(self.scene.edits), self.track_id)
        self.choice.current(self.scene.ids.index(actor))
        if frame is not None:
            self.frame.set(frame)
        if camera is not None:
            self.view.current(camera)
            self.switch_camera()
        self.select()
        return "break"

    def save(self, *_):
        from tkinter import messagebox

        if self.playing:
            self.toggle()
        try:
            self.status.set("保存新的检查点和独立高斯层…")
            self.root.update_idletasks()
            path = self.scene.save(self.output, self.frame.get(), self.camera.get(), self.track_id)
        except (OSError, ValueError, RuntimeError) as exc:
            messagebox.showerror("保存失败", str(exc), parent=self.root)
        else:
            self.saved = (dict(self.scene.edits), list(self.scene.brushes))
            self.status.set(f"已保存    {path}")
            messagebox.showinfo("场景已保存", str(path), parent=self.root)
        return "break"

    def snapshot(self):
        from tkinter import messagebox

        try:
            self.output.mkdir(exist_ok=True, parents=True)
            path = (
                self.output / f"cam{self.camera.get()}_{self.frame.get():03}_{datetime.now():%H%M%S_%f}.png"
            )
            self.image.save(path)
            self.status.set(f"已保存    {path}")
        except OSError as exc:
            messagebox.showerror("保存失败", str(exc), parent=self.root)

    def close(self):
        from tkinter import messagebox

        changes = (self.scene.edits, self.scene.brushes)
        if changes != getattr(self, "saved", ({}, [])) and not messagebox.askyesno(
            "退出编辑", "尚有未保存的修改，仍然退出？", parent=self.root
        ):
            return
        if self.playing:
            self.toggle()
        self.root.destroy()


def open_editor(args):
    try:
        import tkinter as tk
    except ImportError as exc:
        raise RuntimeError("The desktop editor requires Tk. You can also use compose and render.") from exc

    scene = LiveScene(args.model)
    output = args.output or scene.folder.parent / "edits"
    f, c, selected = scene.load_changes(args.changes) if args.changes else (None, None, None)
    frame = args.frame if args.frame is not None else f
    camera = args.camera if args.camera is not None else (c or 0)
    if not 0 <= camera < len(scene.model["cameras"]):
        raise ValueError("Selected camera is outside this scene")
    actor = args.actor if args.actor is not None else selected
    if actor is None:
        actor = next(iter(scene.edits), None)
    root = tk.Tk()
    Editor(root, scene, output, frame, camera, actor)
    root.mainloop()
