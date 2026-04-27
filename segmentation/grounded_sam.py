"""
GroundedSAM: text prompt → segmentation mask.

Pipeline:
  1. GroundingDINO  (HuggingFace transformers) : text → bounding boxes
  2. SAM 2.1        (sam2 library)             : boxes → binary masks
"""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
from sam2.build_sam import build_sam2_hf
from sam2.sam2_image_predictor import SAM2ImagePredictor


# ---------------------------------------------------------------------------
# Default model IDs  (all loaded from HuggingFace — no local checkpoint needed)
# ---------------------------------------------------------------------------
_GDINO_MODEL_ID = "IDEA-Research/grounding-dino-tiny"
_SAM2_MODEL_ID  = "facebook/sam2.1-hiera-small"   # tiny / small / base-plus / large


class GroundedSAM:
    """
    Load once, call repeatedly.

    Args:
        grounding_dino_id: HuggingFace model ID for GroundingDINO.
        sam2_model_id:     HuggingFace model ID for SAM2.
        device:            'cuda' or 'cpu'.
        box_threshold:     Min confidence for GroundingDINO detections.
        text_threshold:    Min per-token confidence for GroundingDINO.
    """

    def __init__(
        self,
        grounding_dino_id: str = _GDINO_MODEL_ID,
        sam2_model_id: str = _SAM2_MODEL_ID,
        device: str | None = None,
        box_threshold: float = 0.35,
        text_threshold: float = 0.25,
    ) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.box_threshold = box_threshold
        self.text_threshold = text_threshold

        print(f"[GroundedSAM] device={self.device}")
        print(f"[GroundedSAM] loading GroundingDINO ({grounding_dino_id})…")
        self._gdino_processor = AutoProcessor.from_pretrained(grounding_dino_id)
        self._gdino_model = AutoModelForZeroShotObjectDetection.from_pretrained(
            grounding_dino_id
        ).to(self.device)

        print(f"[GroundedSAM] loading SAM2 ({sam2_model_id})…")
        sam2_model = build_sam2_hf(sam2_model_id, device=self.device)
        self._sam2 = SAM2ImagePredictor(sam2_model)
        print("[GroundedSAM] ready.")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def predict(
        self,
        image_bgr: np.ndarray,
        text: str,
    ) -> dict:
        """
        Segment objects matching *text* in *image_bgr*.

        Args:
            image_bgr: uint8 HxWx3 BGR image (OpenCV format).
            text:      Free-form text prompt, e.g. "water bottle".

        Returns dict with keys:
            'masks'   : bool  (N, H, W)  — one mask per detected object
            'boxes'   : float (N, 4)     — xyxy pixel coordinates
            'scores'  : float (N,)       — detection confidence
            'labels'  : list[str]        — matched label per detection
            'best_mask': bool (H, W)     — mask with highest score (or all-False)
        """
        rgb = image_bgr[:, :, ::-1].copy()  # BGR → RGB (copy to avoid negative stride)
        pil = Image.fromarray(rgb)

        # --- GroundingDINO: text → boxes ---
        boxes, scores, labels = self._detect(pil, text)

        if len(boxes) == 0:
            h, w = image_bgr.shape[:2]
            empty = np.zeros((h, w), dtype=bool)
            return {
                "masks": np.zeros((0, h, w), dtype=bool),
                "boxes": np.zeros((0, 4)),
                "scores": np.zeros(0),
                "labels": [],
                "best_mask": empty,
            }

        # --- SAM2: boxes → masks ---
        masks, mask_scores = self._segment(rgb, boxes)

        best_idx = int(np.argmax(scores))
        return {
            "masks": masks,
            "boxes": boxes,
            "scores": scores,
            "labels": labels,
            "best_mask": masks[best_idx],
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _detect(self, pil_image: Image.Image, text: str):
        # GroundingDINO expects text ending with '.'
        if not text.strip().endswith("."):
            text = text.strip() + "."

        inputs = self._gdino_processor(
            images=pil_image,
            text=text,
            return_tensors="pt",
        ).to(self.device)

        with torch.no_grad():
            outputs = self._gdino_model(**inputs)

        results = self._gdino_processor.post_process_grounded_object_detection(
            outputs,
            inputs.input_ids,
            threshold=self.box_threshold,
            text_threshold=self.text_threshold,
            target_sizes=[pil_image.size[::-1]],
        )[0]

        boxes = results["boxes"].cpu().numpy()    # (N,4) xyxy
        scores = results["scores"].cpu().numpy()  # (N,)
        labels = results["labels"]                # list[str]
        return boxes, scores, labels

    def _segment(self, rgb: np.ndarray, boxes_xyxy: np.ndarray):
        self._sam2.set_image(rgb)
        masks_list, scores_list = [], []

        for box in boxes_xyxy:
            masks, scores, _ = self._sam2.predict(
                box=box,
                multimask_output=False,
            )
            # masks: (1, H, W) bool
            masks_list.append(masks[0])
            scores_list.append(float(scores[0]))

        return np.stack(masks_list), np.array(scores_list)
