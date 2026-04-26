"""
Text-prompted RGBD segmentation + live point cloud visualizer.

Usage:
  python3 examples/segment_object.py --text "the brown handle of the black pot" --continuous

Keys (OpenCV window):
  t       — type a new text prompt in the terminal
  s       — save current frame (overlay PNG + depth npy + .ply)
  q / ESC — quit
"""

from __future__ import annotations

import argparse
import os
import sys
import threading
import time
import queue

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import cv2
import numpy as np
import open3d as o3d

from camera import Gemini2Camera
from segmentation import GroundedSAM
from segmentation.mask_utils import apply_mask_to_rgbd, draw_overlay, draw_boxes
from pointcloud import masked_rgbd_to_pointcloud, save_ply

ESC = 27
OUT_DIR = "output"


# ---------------------------------------------------------------------------
# Live Open3D point cloud viewer (runs in its own thread)
# ---------------------------------------------------------------------------

class LivePointCloudViewer:
    """Non-blocking Open3D window updated from a background thread."""

    def __init__(self, title: str = "Point Cloud"):
        self._queue: queue.Queue = queue.Queue(maxsize=1)
        self._thread = threading.Thread(target=self._loop, args=(title,), daemon=True)
        self._thread.start()

    def update(self, points: np.ndarray | None) -> None:
        """Push latest (N,6) XYZRGB array; drops frame if viewer is busy."""
        if points is not None and len(points) > 0:
            try:
                self._queue.put_nowait(points)
            except queue.Full:
                pass  # drop frame — viewer hasn't consumed previous one yet

    def _loop(self, title: str) -> None:
        vis = o3d.visualization.Visualizer()
        vis.create_window(title, width=720, height=540)

        pcd = o3d.geometry.PointCloud()
        vis.add_geometry(pcd)

        # Nice defaults
        opt = vis.get_render_option()
        opt.point_size = 2.0
        opt.background_color = np.array([0.05, 0.05, 0.05])

        first = True
        while True:
            # Drain queue — take the newest frame available
            pts = None
            while True:
                try:
                    pts = self._queue.get_nowait()
                except queue.Empty:
                    break

            if pts is not None:
                pcd.points = o3d.utility.Vector3dVector(pts[:, :3])
                pcd.colors = o3d.utility.Vector3dVector(pts[:, 3:6] / 255.0)
                vis.update_geometry(pcd)
                if first:
                    vis.reset_view_point(True)
                    first = False

            if not vis.poll_events():
                break
            vis.update_renderer()
            time.sleep(0.02)

        vis.destroy_window()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def get_camera_intrinsics(pipeline):
    param = pipeline.get_camera_param()
    intr = param.rgb_intrinsic
    return intr.fx, intr.fy, intr.cx, intr.cy


def prompt_input_thread(current_text: list[str], stop_event: threading.Event) -> None:
    while not stop_event.is_set():
        try:
            new = input()
            if new.strip():
                current_text[0] = new.strip()
                print(f"[prompt] → '{current_text[0]}'")
        except EOFError:
            break


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run(args):
    os.makedirs(OUT_DIR, exist_ok=True)

    print("[main] loading GroundedSAM…")
    gsam = GroundedSAM()

    print("[main] starting Live Point Cloud viewer…")
    pc_viewer = LivePointCloudViewer(title=f"Point Cloud: {args.text}")

    current_text = [args.text]
    stop_event = threading.Event()
    input_thread = threading.Thread(
        target=prompt_input_thread, args=(current_text, stop_event), daemon=True
    )
    input_thread.start()

    print("[main] starting camera…")
    with Gemini2Camera(align_depth_to_color=True) as cam:
        fx, fy, cx, cy = get_camera_intrinsics(cam._pipeline)
        print(f"[main] intrinsics  fx={fx:.1f}  fy={fy:.1f}  cx={cx:.1f}  cy={cy:.1f}")

        cv2.namedWindow("Segmentation", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Segmentation", 1280, 720)
        print("\n[s] save  [t] change prompt  [q/ESC] quit\n")

        idx = 0
        pts = None
        masked = None
        waiting_for_prompt = False

        while True:
            # 1. Capture
            frame = cam.get_rgbd_frame()
            if frame is None:
                continue

            color = frame["color"]
            text = current_text[0]

            # 2 & 3. Segment
            result = gsam.predict(color, text)
            mask = result["best_mask"]

            # 4. Mask RGBD
            masked = apply_mask_to_rgbd(frame, mask)

            # 5. Point cloud + send to viewer
            pts = None
            if mask.any():
                pts = masked_rgbd_to_pointcloud(
                    masked["color"], masked["depth_m"], mask,
                    fx, fy, cx, cy,
                )
                pc_viewer.update(pts)

            # 6. OpenCV overlay
            vis = draw_boxes(color, result["boxes"], result["labels"], result["scores"])
            vis = draw_overlay(vis, mask)

            n_pts = len(pts) if pts is not None else 0
            status = (
                f"'{text}'  |  {len(result['boxes'])} det  |  {n_pts:,} pts"
                if not waiting_for_prompt
                else "Type new prompt in terminal then press Enter…"
            )
            cv2.putText(vis, status, (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
            cv2.putText(vis, "[s] save  [t] prompt  [q] quit", (10, 58),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1)

            cv2.imshow("Segmentation", vis)
            key = cv2.waitKey(1 if args.continuous else 0) & 0xFF

            if key in (ord("q"), ESC):
                break

            elif key == ord("t"):
                print(f"\nCurrent: '{text}'\nNew prompt: ", end="", flush=True)
                waiting_for_prompt = True

            elif key == ord("s"):
                ts = int(time.time())
                tag = text.replace(" ", "_")[:40]
                cv2.imwrite(os.path.join(OUT_DIR, f"overlay_{idx}_{ts}.png"), vis)
                cv2.imwrite(os.path.join(OUT_DIR, f"masked_{idx}_{ts}.png"), masked["color"])
                np.save(os.path.join(OUT_DIR, f"depth_{idx}_{ts}.npy"), masked["depth_m"])
                if pts is not None:
                    save_ply(pts, os.path.join(OUT_DIR, f"{tag}_{idx}_{ts}.ply"))
                print(f"[main] saved snapshot {idx}")
                idx += 1
                if not args.continuous:
                    break

            if waiting_for_prompt and current_text[0] != text:
                waiting_for_prompt = False

            if not args.continuous and key not in (255, -1):
                break

    stop_event.set()
    cv2.destroyAllWindows()


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--text", required=True, help='Object to segment, e.g. "water bottle"')
    p.add_argument("--save-ply", action="store_true", help="Auto-save PLY on first detection")
    p.add_argument("--continuous", action="store_true",
                   help="Continuous mode (s=save, t=prompt, q=quit)")
    return p.parse_args()


if __name__ == "__main__":
    run(parse_args())
