"""Utilities for applying segmentation masks to RGBD frames."""

from __future__ import annotations

import cv2
import numpy as np


def apply_mask_to_rgbd(rgbd: dict, mask: np.ndarray) -> dict:
    """
    Apply a binary mask to an RGBD frame dict.

    Args:
        rgbd:  dict with 'color' (HxWx3 uint8), 'depth_m' (HxW float32),
               'depth_raw' (HxW uint16), 'timestamp_ms'.
        mask:  bool HxW — True = keep.

    Returns a new dict with the same keys; pixels outside the mask are zeroed.
    """
    m = mask.astype(bool)

    color_masked = rgbd["color"].copy()
    color_masked[~m] = 0

    depth_m_masked = rgbd["depth_m"].copy()
    depth_m_masked[~m] = 0.0

    depth_raw_masked = rgbd["depth_raw"].copy()
    depth_raw_masked[~m] = 0

    return {
        "color": color_masked,
        "depth_m": depth_m_masked,
        "depth_raw": depth_raw_masked,
        "timestamp_ms": rgbd["timestamp_ms"],
        "mask": m,
    }


def draw_overlay(image_bgr: np.ndarray, mask: np.ndarray, color=(0, 255, 0), alpha=0.4) -> np.ndarray:
    """Return image with a semi-transparent mask overlay and contour."""
    m = mask.astype(bool)
    out = image_bgr.copy()
    overlay = image_bgr.copy()
    overlay[m] = color
    cv2.addWeighted(overlay, alpha, out, 1 - alpha, 0, out)

    contours, _ = cv2.findContours(
        m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    cv2.drawContours(out, contours, -1, color, 2)
    return out


def draw_boxes(image_bgr: np.ndarray, boxes: np.ndarray, labels: list[str], scores: np.ndarray) -> np.ndarray:
    """Draw GroundingDINO bounding boxes on image."""
    out = image_bgr.copy()
    for box, label, score in zip(boxes, labels, scores):
        x1, y1, x2, y2 = box.astype(int)
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 200, 255), 2)
        cv2.putText(
            out, f"{label} {score:.2f}",
            (x1, max(y1 - 6, 12)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2,
        )
    return out
