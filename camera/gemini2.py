"""
High-level wrapper around pyorbbecsdk v2 for the ORBBEC Gemini2 camera.

Provides:
  - color (BGR) frames
  - depth frames (uint16 raw + float32 metres)
  - hardware-aligned RGBD frame pairs  (via AlignFilter)
  - depth-only and RGBD point clouds as numpy arrays (via PointCloudFilter)
"""

from __future__ import annotations

import numpy as np

from pyorbbecsdk import (
    Pipeline,
    Config,
    OBSensorType,
    OBError,
    OBFormat,
    OBStreamType,
    OBFrameAggregateOutputMode,
    AlignFilter,
    PointCloudFilter,
    FrameSet,
)

from .utils import frame_to_bgr_image, depth_frame_to_meters


class Gemini2Camera:
    """Context-manager wrapper for the Orbbec Gemini2 RGBD camera."""

    def __init__(
        self,
        align_depth_to_color: bool = True,
        enable_frame_sync: bool = True,
        frame_timeout_ms: int = 1000,
    ) -> None:
        self._align = align_depth_to_color
        self._sync = enable_frame_sync
        self._timeout = frame_timeout_ms

        self._pipeline: Pipeline | None = None
        self._align_filter: AlignFilter | None = None
        self._pc_filter: PointCloudFilter | None = None

    # ------------------------------------------------------------------
    # Context-manager interface
    # ------------------------------------------------------------------

    def __enter__(self) -> "Gemini2Camera":
        self.start()
        return self

    def __exit__(self, *_) -> None:
        self.stop()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> None:
        self._pipeline = Pipeline()
        info = self._pipeline.get_device().get_device_info()
        print(f"[Gemini2] {info.get_name()}  serial={info.get_serial_number()}")

        config = Config()

        # Depth stream
        depth_profiles = self._pipeline.get_stream_profile_list(OBSensorType.DEPTH_SENSOR)
        depth_profile = depth_profiles.get_default_video_stream_profile()
        config.enable_stream(depth_profile)
        print(f"[Gemini2] depth  {depth_profile.get_width()}x{depth_profile.get_height()}"
              f"@{depth_profile.get_fps()} {depth_profile.get_format()}")

        # Color stream (optional — depth-only still works)
        self._has_color = False
        try:
            color_profiles = self._pipeline.get_stream_profile_list(OBSensorType.COLOR_SENSOR)
            color_profile = color_profiles.get_default_video_stream_profile()
            config.enable_stream(color_profile)
            self._has_color = True
            print(f"[Gemini2] color  {color_profile.get_width()}x{color_profile.get_height()}"
                  f"@{color_profile.get_fps()} {color_profile.get_format()}")
        except OBError as e:
            print(f"[Gemini2] no color sensor: {e}")

        # Require both color + depth before delivering a frameset
        if self._has_color:
            try:
                config.set_frame_aggregate_output_mode(OBFrameAggregateOutputMode.FULL_FRAME_REQUIRE)
            except Exception:
                pass  # older firmware may not support this flag

        if self._sync:
            try:
                self._pipeline.enable_frame_sync()
            except OBError as e:
                print(f"[Gemini2] frame sync not available: {e}")

        self._pipeline.start(config)

        # Alignment and point-cloud filters (software, applied per frame)
        if self._align and self._has_color:
            self._align_filter = AlignFilter(align_to_stream=OBStreamType.COLOR_STREAM)
        self._pc_filter = PointCloudFilter()

    def stop(self) -> None:
        if self._pipeline is not None:
            self._pipeline.stop()
            self._pipeline = None

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _wait(self) -> FrameSet | None:
        assert self._pipeline is not None, "Camera not started — use start() or the context manager."
        return self._pipeline.wait_for_frames(self._timeout)

    def _aligned(self, frames: FrameSet) -> FrameSet:
        if self._align_filter is not None:
            result = self._align_filter.process(frames)
            if result is not None:
                return result.as_frame_set()
        return frames

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_color_frame(self) -> np.ndarray | None:
        """Return the latest color frame as a BGR uint8 HxWx3 array, or None."""
        frames = self._wait()
        if frames is None:
            return None
        color_frame = frames.get_color_frame()
        if color_frame is None:
            return None
        return frame_to_bgr_image(color_frame)

    def get_depth_frame(self) -> tuple[np.ndarray, np.ndarray] | None:
        """Return (depth_raw_uint16 HxW, depth_metres_float32 HxW), or None."""
        frames = self._wait()
        if frames is None:
            return None
        depth_frame = frames.get_depth_frame()
        if depth_frame is None:
            return None
        w, h = depth_frame.get_width(), depth_frame.get_height()
        raw = np.frombuffer(depth_frame.get_data(), dtype=np.uint16).reshape((h, w))
        metres = depth_frame_to_meters(depth_frame)
        return raw, metres

    def get_rgbd_frame(self) -> dict | None:
        """
        Return a dict with keys:
          'color'        - BGR uint8  HxWx3
          'depth_raw'    - uint16     HxW   (raw sensor units)
          'depth_m'      - float32    HxW   (metres)
          'timestamp_ms' - int
        Depth is spatially aligned to the color frame when align_depth_to_color=True.
        Returns None if frames are not yet available.
        """
        frames = self._wait()
        if frames is None:
            return None

        frames = self._aligned(frames)

        color_frame = frames.get_color_frame()
        depth_frame = frames.get_depth_frame()
        if color_frame is None or depth_frame is None:
            return None

        color_bgr = frame_to_bgr_image(color_frame)
        if color_bgr is None:
            return None

        w, h = depth_frame.get_width(), depth_frame.get_height()
        depth_raw = np.frombuffer(depth_frame.get_data(), dtype=np.uint16).reshape((h, w))
        depth_m = depth_frame_to_meters(depth_frame)

        return {
            "color": color_bgr,
            "depth_raw": depth_raw,
            "depth_m": depth_m,
            "timestamp_ms": depth_frame.get_timestamp(),
        }

    def get_point_cloud(self) -> np.ndarray | None:
        """
        Return a depth-only point cloud as float32 (N, 3) with columns [X, Y, Z] in mm.
        Returns None on failure.
        """
        frames = self._wait()
        if frames is None:
            return None
        frames = self._aligned(frames)
        if frames.get_depth_frame() is None:
            return None

        self._pc_filter.set_create_point_format(OBFormat.POINT)
        pc_frame = self._pc_filter.process(frames)
        if pc_frame is None:
            return None

        data = np.frombuffer(pc_frame.get_data(), dtype=np.float32)
        if data.size == 0:
            return None
        return data.reshape(-1, 3)

    def get_rgbd_point_cloud(self) -> np.ndarray | None:
        """
        Return a colored point cloud as float32 (N, 6) with columns [X, Y, Z, R, G, B].
        XYZ is in mm; RGB is in [0, 255].
        Returns None on failure.
        """
        if not self._has_color:
            print("[Gemini2] no color sensor — use get_point_cloud() instead")
            return None

        frames = self._wait()
        if frames is None:
            return None
        frames = self._aligned(frames)
        if frames.get_depth_frame() is None or frames.get_color_frame() is None:
            return None

        self._pc_filter.set_create_point_format(OBFormat.RGB_POINT)
        pc_frame = self._pc_filter.process(frames)
        if pc_frame is None:
            return None

        data = np.frombuffer(pc_frame.get_data(), dtype=np.float32)
        if data.size == 0:
            return None
        return data.reshape(-1, 6)
