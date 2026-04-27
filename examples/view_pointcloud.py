"""
Live RGBD point cloud viewer using Open3D.

Press 'q' in the terminal to stop capturing.
The Open3D window updates in place.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import threading
import time

import numpy as np
import open3d as o3d

from camera import Gemini2Camera

_stop = threading.Event()


def _input_thread():
    input("Press ENTER to stop…\n")
    _stop.set()


def main():
    thread = threading.Thread(target=_input_thread, daemon=True)
    thread.start()

    pcd = o3d.geometry.PointCloud()
    vis = o3d.visualization.Visualizer()
    vis.create_window("Gemini2 Live Point Cloud", width=1280, height=720)
    vis.add_geometry(pcd)

    first = True
    with Gemini2Camera(align_depth_to_color=True) as cam:
        print("Streaming point cloud — press ENTER to quit.")
        while not _stop.is_set():
            pts = cam.get_rgbd_point_cloud()
            if pts is None or len(pts) == 0:
                time.sleep(0.01)
                continue

            xyz = pts[:, :3]
            # SDK returns RGB, Open3D expects [0,1] float colours
            rgb = pts[:, 3:6].astype(np.float64) / 255.0

            pcd.points = o3d.utility.Vector3dVector(xyz)
            pcd.colors = o3d.utility.Vector3dVector(rgb)

            if first:
                vis.reset_view_point(True)
                first = False

            vis.update_geometry(pcd)
            vis.poll_events()
            vis.update_renderer()

    vis.destroy_window()


if __name__ == "__main__":
    main()
