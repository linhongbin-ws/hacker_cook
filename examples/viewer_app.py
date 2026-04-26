"""
Live RGBD Segmentation Viewer — Tkinter UI with custom point cloud renderer.

UI style borrowed from ref/pointcloud_viewer.py:
  - Left panel  : live camera image + mask overlay + info
  - Right panel : interactive 3-D point cloud canvas (drag=rotate, scroll=zoom)
  - Status bar  : bottom status line

Usage:
  python3 examples/viewer_app.py --text "the brown handle of the black pot"
"""

from __future__ import annotations

import argparse
import math
import os
import queue
import sys
import threading
import time
from dataclasses import dataclass, field

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import cv2
import numpy as np
import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk

from camera import Gemini2Camera
from segmentation import GroundedSAM
from segmentation.mask_utils import apply_mask_to_rgbd, draw_overlay, draw_boxes
from pointcloud import masked_rgbd_to_pointcloud, save_ply

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
BG_RGB   = (14, 20, 28)          # dark canvas background (matches ref)
OUT_DIR  = "output"
MAX_PTS  = 80_000                 # subsample ceiling for rendering
_RESAMP  = getattr(Image, "Resampling", Image)


# ---------------------------------------------------------------------------
# State dataclasses
# ---------------------------------------------------------------------------
@dataclass
class ViewState:
    yaw_deg:   float = 20.0
    pitch_deg: float = -25.0
    zoom:      float = 1.0


@dataclass
class AppFrame:
    """One processed camera frame ready for display."""
    color_bgr:   np.ndarray          # HxWx3 uint8
    mask:        np.ndarray          # HxW bool
    boxes:       np.ndarray
    labels:      list
    scores:      np.ndarray
    pts_xyzrgb:  np.ndarray | None   # (N,6) float32 or None
    timestamp_ms: int = 0
    n_det:       int = 0


# ---------------------------------------------------------------------------
# Point cloud renderer (CPU, numpy, same approach as ref)
# ---------------------------------------------------------------------------

def _rotation_matrix(yaw_deg: float, pitch_deg: float) -> np.ndarray:
    yaw   = math.radians(yaw_deg)
    pitch = math.radians(pitch_deg)
    # base: flip Y↑ so the point cloud appears right-side up
    base = np.array([[1,0,0],[0,0,1],[0,-1,0]], dtype=np.float64)
    rz = np.array([[math.cos(yaw), -math.sin(yaw), 0],
                   [math.sin(yaw),  math.cos(yaw), 0],
                   [0,              0,              1]], dtype=np.float64)
    rx = np.array([[1, 0,               0             ],
                   [0, math.cos(pitch), -math.sin(pitch)],
                   [0, math.sin(pitch),  math.cos(pitch)]], dtype=np.float64)
    return (rx @ rz) @ base


def _subsample(n: int, max_n: int, seed: int = 0) -> np.ndarray:
    if n <= max_n:
        return np.arange(n)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n, size=max_n, replace=False))


def render_pointcloud(
    pts_xyzrgb: np.ndarray,
    canvas_w: int,
    canvas_h: int,
    view: ViewState,
    max_pts: int = MAX_PTS,
) -> np.ndarray:
    """Return a uint8 BGR image (canvas_h, canvas_w, 3) with the point cloud."""
    img = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
    img[..., 0] = BG_RGB[2]
    img[..., 1] = BG_RGB[1]
    img[..., 2] = BG_RGB[0]

    if pts_xyzrgb is None or len(pts_xyzrgb) == 0:
        cv2.putText(img, "No points", (canvas_w // 2 - 60, canvas_h // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (180, 190, 200), 2, cv2.LINE_AA)
        return img

    idx = _subsample(len(pts_xyzrgb), max_pts, seed=1)
    pts = pts_xyzrgb[idx]

    xyz  = pts[:, :3].astype(np.float64)
    rgb  = np.clip(pts[:, 3:6], 0, 255).astype(np.float32) / 255.0  # (N,3) [0,1]

    # Centre the cloud
    target = np.median(xyz, axis=0)
    rot    = _rotation_matrix(view.yaw_deg, view.pitch_deg)
    view_coords = (xyz - target) @ rot.T         # (N,3)

    sx    = view_coords[:, 0]
    sy    = -view_coords[:, 2]
    depth = view_coords[:, 1]

    span  = max(float(np.ptp(sx)), float(np.ptp(sy)), 1e-3)
    scale = 0.85 * min(canvas_w, canvas_h) / span * view.zoom

    xp = np.rint(canvas_w * 0.5 + sx * scale).astype(np.int32)
    yp = np.rint(canvas_h * 0.5 + sy * scale).astype(np.int32)

    inside = (xp >= 0) & (xp < canvas_w) & (yp >= 0) & (yp < canvas_h)
    xp, yp, depth, rgb = xp[inside], yp[inside], depth[inside], rgb[inside]

    # Painter's algorithm: draw far → near
    order    = np.argsort(depth)
    xp, yp   = xp[order], yp[order]
    cols_bgr = np.clip(rgb[order][:, ::-1] * 255, 0, 255).astype(np.uint8)

    img[yp, xp] = cols_bgr
    return img


# ---------------------------------------------------------------------------
# Main application
# ---------------------------------------------------------------------------

class ViewerApp:

    POLL_MS = 30   # Tk polling interval

    def __init__(self, root: tk.Tk, args: argparse.Namespace) -> None:
        self.root   = root
        self.args   = args
        self.text   = [args.text]   # mutable for live updates

        # Shared state (written by worker thread, read by UI)
        self._frame_q:  queue.Queue[AppFrame] = queue.Queue(maxsize=2)
        self._last_pts: np.ndarray | None     = None
        self._snap_idx  = 0
        self._busy      = False
        self._running   = True
        self._fps_ts: list[float] = []

        self.view = ViewState()
        self._drag_last: tuple[int, int] | None = None

        os.makedirs(OUT_DIR, exist_ok=True)
        self._build_ui()
        self._load_models()   # starts background load → then camera thread

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        self.root.title("RGBD Segmentation Viewer")
        self.root.geometry("1600x900")
        self.root.configure(bg="#1a2130")

        # ── Root pane ──────────────────────────────────────────────────
        pane = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        pane.pack(fill="both", expand=True, padx=6, pady=6)

        left  = ttk.Frame(pane, padding=6)
        right = ttk.Frame(pane, padding=6)
        pane.add(left,  weight=2)
        pane.add(right, weight=3)

        # ── Left: controls ─────────────────────────────────────────────
        ctrl = ttk.LabelFrame(left, text="Segmentation", padding=8)
        ctrl.pack(fill="x")

        ttk.Label(ctrl, text="Text prompt").grid(row=0, column=0, sticky="w", pady=2)
        self._prompt_var = tk.StringVar(value=self.args.text)
        prompt_entry = ttk.Entry(ctrl, textvariable=self._prompt_var, width=36)
        prompt_entry.grid(row=0, column=1, columnspan=2, sticky="ew", padx=(6, 0))
        prompt_entry.bind("<Return>", lambda _: self._apply_prompt())

        btn_row = ttk.Frame(ctrl)
        btn_row.grid(row=1, column=0, columnspan=3, sticky="ew", pady=(6, 0))
        ttk.Button(btn_row, text="Apply Prompt",  command=self._apply_prompt).pack(side="left")
        ttk.Button(btn_row, text="Save Snapshot", command=self._save_snapshot).pack(side="left", padx=6)
        ttk.Button(btn_row, text="Reset View",    command=self._reset_view).pack(side="left")

        ctrl.columnconfigure(1, weight=1)

        # ── Left: info ─────────────────────────────────────────────────
        info = ttk.LabelFrame(left, text="Info", padding=8)
        info.pack(fill="x", pady=(8, 0))

        self._info_vars: dict[str, tk.StringVar] = {}
        for i, key in enumerate(["Prompt", "Detections", "Points", "FPS", "Saved"]):
            tk.Label(info, text=f"{key}:", anchor="w", width=12,
                     bg="#1a2130", fg="#a0b0c0").grid(row=i, column=0, sticky="w")
            v = tk.StringVar(value="—")
            self._info_vars[key] = v
            tk.Label(info, textvariable=v, anchor="w",
                     bg="#1a2130", fg="#e0eaf4").grid(row=i, column=1, sticky="w")

        # ── Left: camera image ─────────────────────────────────────────
        img_frame = ttk.LabelFrame(left, text="Camera (color + mask)", padding=4)
        img_frame.pack(fill="both", expand=True, pady=(8, 0))

        self._cam_canvas = tk.Canvas(img_frame, bg="black", highlightthickness=0)
        self._cam_canvas.pack(fill="both", expand=True)
        self._cam_photo: ImageTk.PhotoImage | None = None
        self._cam_img_id: int | None = None

        # ── Right: point cloud canvas ───────────────────────────────────
        pc_frame = ttk.LabelFrame(right, text="Point Cloud  [drag=rotate · scroll=zoom]", padding=4)
        pc_frame.pack(fill="both", expand=True)

        self._pc_canvas = tk.Canvas(pc_frame, bg="#0e141c", highlightthickness=0)
        self._pc_canvas.pack(fill="both", expand=True)
        self._pc_photo: ImageTk.PhotoImage | None = None
        self._pc_img_id: int | None = None

        self._pc_canvas.bind("<ButtonPress-1>",   self._on_drag_start)
        self._pc_canvas.bind("<B1-Motion>",        self._on_drag)
        self._pc_canvas.bind("<ButtonRelease-1>",  self._on_drag_end)
        self._pc_canvas.bind("<MouseWheel>",       self._on_scroll)
        self._pc_canvas.bind("<Button-4>",         self._on_scroll)
        self._pc_canvas.bind("<Button-5>",         self._on_scroll)
        self._pc_canvas.bind("<Configure>",        lambda _: self._redraw_pc())

        # ── Status bar ─────────────────────────────────────────────────
        self._status_var = tk.StringVar(value="Loading models…")
        status = tk.Label(self.root, textvariable=self._status_var,
                          anchor="w", bg="#0d1117", fg="#8090a0",
                          font=("monospace", 9), padx=8)
        status.pack(fill="x", side="bottom", ipady=3)

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    # ------------------------------------------------------------------
    # Model loading (background → then start camera thread)
    # ------------------------------------------------------------------

    def _load_models(self) -> None:
        self._set_status("Loading GroundingDINO + SAM2… (first run downloads ~1 GB)")
        self._busy = True

        def _worker():
            try:
                gsam = GroundedSAM()
                return gsam
            except Exception as exc:
                return exc

        def _done(gsam):
            self._busy = False
            if isinstance(gsam, Exception):
                self._set_status(f"Model load failed: {gsam}")
                messagebox.showerror("Model error", str(gsam))
                return
            self._gsam = gsam
            self._set_status("Models ready. Starting camera…")
            self._start_pipeline()

        threading.Thread(target=lambda: self.root.after(
            0, _done, _worker()), daemon=True).start()

    # ------------------------------------------------------------------
    # Pipeline thread (camera + segmentation loop)
    # ------------------------------------------------------------------

    def _start_pipeline(self) -> None:
        threading.Thread(target=self._pipeline_loop, daemon=True).start()
        self._poll()   # start Tk polling

    def _pipeline_loop(self) -> None:
        try:
            cam = Gemini2Camera(align_depth_to_color=True)
            cam.start()
            param   = cam._pipeline.get_camera_param()
            intr    = param.rgb_intrinsic
            fx, fy, cx, cy = intr.fx, intr.fy, intr.cx, intr.cy
            self.root.after(0, self._set_status,
                f"Camera ready — fx={fx:.1f} fy={fy:.1f}  |  '{self.text[0]}'")

            while self._running:
                frame = cam.get_rgbd_frame()
                if frame is None:
                    continue

                color  = frame["color"]
                text   = self.text[0]
                result = self._gsam.predict(color, text)
                mask   = result["best_mask"]

                masked = apply_mask_to_rgbd(frame, mask)
                pts    = None
                if mask.any():
                    pts = masked_rgbd_to_pointcloud(
                        masked["color"], masked["depth_m"], mask, fx, fy, cx, cy)

                app_frame = AppFrame(
                    color_bgr    = color,
                    mask         = mask,
                    boxes        = result["boxes"],
                    labels       = result["labels"],
                    scores       = result["scores"],
                    pts_xyzrgb   = pts,
                    timestamp_ms = frame["timestamp_ms"],
                    n_det        = len(result["boxes"]),
                )
                try:
                    self._frame_q.put_nowait(app_frame)
                except queue.Full:
                    try:
                        self._frame_q.get_nowait()
                    except queue.Empty:
                        pass
                    self._frame_q.put_nowait(app_frame)

            cam.stop()
        except Exception as exc:
            self.root.after(0, self._set_status, f"Pipeline error: {exc}")

    # ------------------------------------------------------------------
    # Tk polling loop
    # ------------------------------------------------------------------

    def _poll(self) -> None:
        if not self._running:
            return
        try:
            frame = self._frame_q.get_nowait()
            self._on_frame(frame)
        except queue.Empty:
            pass
        self.root.after(self.POLL_MS, self._poll)

    def _on_frame(self, frame: AppFrame) -> None:
        # FPS
        now = time.monotonic()
        self._fps_ts.append(now)
        self._fps_ts = [t for t in self._fps_ts if now - t < 2.0]
        fps = len(self._fps_ts) / 2.0

        # Update last point cloud
        if frame.pts_xyzrgb is not None and len(frame.pts_xyzrgb) > 0:
            self._last_pts = frame.pts_xyzrgb

        # Render camera image
        self._render_cam_image(frame)

        # Render point cloud
        self._redraw_pc()

        # Update info
        n_pts = len(frame.pts_xyzrgb) if frame.pts_xyzrgb is not None else 0
        self._info_vars["Prompt"].set(f"'{self.text[0]}'")
        self._info_vars["Detections"].set(str(frame.n_det))
        self._info_vars["Points"].set(f"{n_pts:,}")
        self._info_vars["FPS"].set(f"{fps:.1f}")
        self._set_status(
            f"'{self.text[0]}'  ·  det={frame.n_det}  ·  pts={n_pts:,}  ·  fps={fps:.1f}")

    # ------------------------------------------------------------------
    # Camera image renderer
    # ------------------------------------------------------------------

    def _render_cam_image(self, frame: AppFrame) -> None:
        vis = draw_boxes(frame.color_bgr, frame.boxes, frame.labels, frame.scores)
        vis = draw_overlay(vis, frame.mask)

        cw = self._cam_canvas.winfo_width()
        ch = self._cam_canvas.winfo_height()
        if cw < 2 or ch < 2:
            return

        h, w = vis.shape[:2]
        scale = min(cw / w, ch / h)
        nw, nh = int(w * scale), int(h * scale)
        vis_rgb = cv2.cvtColor(
            cv2.resize(vis, (nw, nh), interpolation=cv2.INTER_LINEAR),
            cv2.COLOR_BGR2RGB)

        pil = Image.fromarray(vis_rgb)
        self._cam_photo = ImageTk.PhotoImage(pil)
        if self._cam_img_id is None:
            self._cam_img_id = self._cam_canvas.create_image(
                cw // 2, ch // 2, anchor="center", image=self._cam_photo)
        else:
            self._cam_canvas.itemconfig(self._cam_img_id, image=self._cam_photo)
            self._cam_canvas.coords(self._cam_img_id, cw // 2, ch // 2)

    # ------------------------------------------------------------------
    # Point cloud renderer
    # ------------------------------------------------------------------

    def _redraw_pc(self) -> None:
        cw = self._pc_canvas.winfo_width()
        ch = self._pc_canvas.winfo_height()
        if cw < 2 or ch < 2:
            return

        img_bgr = render_pointcloud(self._last_pts, cw, ch, self.view)

        # Axes hint overlay (bottom-left corner)
        self._draw_axes_hint(img_bgr, cw, ch)

        pil = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
        self._pc_photo = ImageTk.PhotoImage(pil)
        if self._pc_img_id is None:
            self._pc_img_id = self._pc_canvas.create_image(0, 0, anchor="nw", image=self._pc_photo)
        else:
            self._pc_canvas.itemconfig(self._pc_img_id, image=self._pc_photo)

    def _draw_axes_hint(self, img: np.ndarray, w: int, h: int) -> None:
        """Draw a small XYZ trident in the bottom-left corner."""
        origin = np.array([60.0, h - 60.0], dtype=np.float64)
        length = 32.0
        rot = _rotation_matrix(self.view.yaw_deg, self.view.pitch_deg)
        axes_world = np.eye(3, dtype=np.float64)
        colors_bgr = [(0, 0, 220), (0, 200, 0), (200, 50, 50)]  # X=red Y=green Z=blue
        for i, (ax, col) in enumerate(zip(axes_world, colors_bgr)):
            proj = rot @ ax
            end  = origin + np.array([proj[0], -proj[2]]) * length
            cv2.arrowedLine(img,
                            tuple(origin.astype(int)),
                            tuple(end.astype(int)),
                            col, 2, cv2.LINE_AA, tipLength=0.25)
            label_pos = (int(end[0] + 4), int(end[1] + 4))
            cv2.putText(img, "XYZ"[i], label_pos,
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)

    # ------------------------------------------------------------------
    # Mouse events (point cloud canvas)
    # ------------------------------------------------------------------

    def _on_drag_start(self, event) -> None:
        self._drag_last = (event.x, event.y)

    def _on_drag(self, event) -> None:
        if self._drag_last is None:
            return
        dx = event.x - self._drag_last[0]
        dy = event.y - self._drag_last[1]
        self._drag_last = (event.x, event.y)
        self.view.yaw_deg   = float(self.view.yaw_deg   + 0.40 * dx)
        self.view.pitch_deg = float(np.clip(self.view.pitch_deg - 0.40 * dy, -89, 89))
        self._redraw_pc()

    def _on_drag_end(self, _event) -> None:
        self._drag_last = None

    def _on_scroll(self, event) -> None:
        delta = getattr(event, "delta", 0)
        if not delta:
            delta = 120 if getattr(event, "num", 0) == 4 else -120
        factor = 1.10 if delta > 0 else 1.0 / 1.10
        self.view.zoom = float(np.clip(self.view.zoom * factor, 0.2, 8.0))
        self._redraw_pc()

    # ------------------------------------------------------------------
    # Controls
    # ------------------------------------------------------------------

    def _apply_prompt(self) -> None:
        new = self._prompt_var.get().strip()
        if new:
            self.text[0] = new
            self._set_status(f"Prompt updated → '{new}'")

    def _reset_view(self) -> None:
        self.view = ViewState()
        self._redraw_pc()
        self._set_status("View reset.")

    def _save_snapshot(self) -> None:
        if self._last_pts is None:
            self._set_status("Nothing to save yet.")
            return
        try:
            ts  = int(time.time())
            tag = self.text[0].replace(" ", "_")[:40]
            ply_path = os.path.join(OUT_DIR, f"{tag}_{self._snap_idx}_{ts}.ply")
            save_ply(self._last_pts, ply_path)
            self._snap_idx += 1
            self._info_vars["Saved"].set(str(self._snap_idx))
            self._set_status(f"Saved → {ply_path}")
        except Exception as exc:
            self._set_status(f"Save failed: {exc}")

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _set_status(self, msg: str) -> None:
        self._status_var.set(msg)

    def _on_close(self) -> None:
        self._running = False
        self.root.after(200, self.root.destroy)

    # ------------------------------------------------------------------
    # Entry point
    # ------------------------------------------------------------------

    def run(self) -> None:
        self.root.mainloop()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--text", default="object",
                   help='Initial text prompt, e.g. "the brown handle of the black pot"')
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    root = tk.Tk()
    app  = ViewerApp(root, args)
    app.run()
