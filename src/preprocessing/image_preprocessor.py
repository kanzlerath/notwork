from __future__ import annotations

import cv2
import numpy as np


class ImagePreprocessor:
    def __init__(self, crop_size: tuple[int, int] = (128, 256)):
        self.crop_size = crop_size

    def preprocess_frame(self, image: np.ndarray) -> np.ndarray:
        if image is None or image.size == 0:
            raise ValueError("Empty frame image")
        return image

    def preprocess_crop(self, crop: np.ndarray) -> np.ndarray:
        if crop is None or crop.size == 0:
            raise ValueError("Empty person crop")
        resized = cv2.resize(crop, self.crop_size, interpolation=cv2.INTER_AREA)
        return resized

    @staticmethod
    def crop_bbox(image: np.ndarray, bbox: list[float]) -> np.ndarray | None:
        height, width = image.shape[:2]
        x1 = max(0, min(width - 1, int(bbox[0])))
        y1 = max(0, min(height - 1, int(bbox[1])))
        x2 = max(1, min(width, int(bbox[2])))
        y2 = max(1, min(height, int(bbox[3])))
        if x2 <= x1 or y2 <= y1:
            return None
        return image[y1:y2, x1:x2].copy()

