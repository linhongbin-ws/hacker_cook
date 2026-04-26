"""
Live RGBD viewer.

Shows side-by-side color and depth (JET-colorized) streams.
Press 'q' or ESC to quit.
Press 's' to save a snapshot pair to disk.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import cv2
import numpy as np

from camera import Gemini2Camera
from camera.utils import colorize_depth

ESC = 27
WINDOW = "Gemini2 RGBD — q to quit | s to save"


def main():
    snapshot_idx = 0
    with Gemini2Camera(align_depth_to_color=True) as cam:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        print("Streaming… press 'q' or ESC to quit, 's' to save a snapshot.")

        while True:
            frame = cam.get_rgbd_frame()
            if frame is None:
                continue

            color = frame["color"]
            depth_vis = colorize_depth(frame["depth_m"])

            # Resize depth to match color for display
            if color.shape[:2] != depth_vis.shape[:2]:
                depth_vis = cv2.resize(depth_vis, (color.shape[1], color.shape[0]))

            display = np.hstack([color, depth_vis])
            cv2.imshow(WINDOW, display)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ESC):
                break
            if key == ord("s"):
                cv2.imwrite(f"snapshot_{snapshot_idx}_color.png", color)
                cv2.imwrite(f"snapshot_{snapshot_idx}_depth_vis.png", depth_vis)
                np.save(f"snapshot_{snapshot_idx}_depth_m.npy", frame["depth_m"])
                np.save(f"snapshot_{snapshot_idx}_depth_raw.npy", frame["depth_raw"])
                print(f"Saved snapshot {snapshot_idx}")
                snapshot_idx += 1

        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
