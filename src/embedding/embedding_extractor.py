from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from config import REID_MODEL_NAME, REID_MODEL_URL, REID_MODEL_WEIGHTS
from src.embedding.siamese_model import SiameseNetwork, TorchreidBackbone


class EmbeddingExtractor:
    def __init__(
        self,
        model_path: str | None = None,
        device: str = "cpu",
        embedding_mode: str = "reid",
        reid_model_name: str = REID_MODEL_NAME,
    ):
        if embedding_mode not in {"reid", "baseline"}:
            raise ValueError("embedding_mode must be `reid` or `baseline`")
        self.model_path = Path(model_path) if model_path else (Path(REID_MODEL_WEIGHTS) if REID_MODEL_WEIGHTS else None)
        self.device = device
        self.embedding_mode = embedding_mode
        self.reid_model_name = reid_model_name
        self.embedding_dim = 512 if embedding_mode == "reid" else 512
        self._network = None

    def extract(self, crop_image) -> np.ndarray:
        if crop_image is None or crop_image.size == 0:
            raise ValueError("Empty crop for embedding extraction")
        if self.embedding_mode == "baseline":
            return self._extract_baseline(crop_image)
        return self._extract_reid(crop_image)

    def extract_pair(self, first_crop, second_crop) -> tuple[np.ndarray, np.ndarray]:
        """Run both images through the same Siamese branch weights."""
        if self.embedding_mode == "baseline":
            return self.extract(first_crop), self.extract(second_crop)
        network = self._ensure_network()
        first_tensor = self._to_tensor(first_crop)
        second_tensor = self._to_tensor(second_crop)
        import torch

        with torch.no_grad():
            first_embedding, second_embedding = network(first_tensor, second_tensor)
        return self._normalize_tensor(first_embedding), self._normalize_tensor(second_embedding)

    def _extract_reid(self, crop_image) -> np.ndarray:
        network = self._ensure_network()
        tensor = self._to_tensor(crop_image)
        import torch

        with torch.no_grad():
            embedding = network.forward_once(tensor)
        return self._normalize_tensor(embedding)

    def _ensure_network(self):
        if self._network is not None:
            return self._network
        import torch

        backbone = TorchreidBackbone(
            model_name=self.reid_model_name,
            weights_path=self._resolve_reid_weights(),
            pretrained=self.model_path is None,
        )
        network = SiameseNetwork(backbone).to(self.device)
        network.eval()
        self._network = network
        return self._network

    def _resolve_reid_weights(self) -> Path | None:
        if self.model_path is None:
            return None
        if self.model_path.exists():
            return self.model_path
        if not REID_MODEL_URL:
            raise FileNotFoundError(f"Re-ID weights not found: {self.model_path}")
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            import gdown
        except Exception as exc:
            raise RuntimeError("gdown is required to download pretrained Re-ID weights") from exc
        downloaded = gdown.download(REID_MODEL_URL, str(self.model_path), quiet=False)
        if not downloaded or not self.model_path.exists():
            raise RuntimeError(f"Failed to download Re-ID weights to {self.model_path}")
        return self.model_path

    def _to_tensor(self, crop_image):
        import torch

        if crop_image is None or crop_image.size == 0:
            raise ValueError("Empty crop for embedding extraction")
        rgb = cv2.cvtColor(crop_image, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (128, 256), interpolation=cv2.INTER_AREA)
        array = resized.astype("float32") / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype="float32")
        std = np.array([0.229, 0.224, 0.225], dtype="float32")
        array = (array - mean) / std
        tensor = torch.from_numpy(array.transpose(2, 0, 1)).unsqueeze(0)
        return tensor.to(self.device)

    @staticmethod
    def _normalize_tensor(tensor) -> np.ndarray:
        vector = tensor.detach().cpu().numpy().reshape(-1).astype("float32")
        norm = np.linalg.norm(vector)
        return vector / norm if norm else vector

    @staticmethod
    def _extract_baseline(crop_image) -> np.ndarray:
        hsv = cv2.cvtColor(crop_image, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1, 2], None, [8, 8, 8], [0, 180, 0, 256, 0, 256])
        vector = hist.flatten().astype("float32")
        norm = np.linalg.norm(vector)
        return vector / norm if norm else vector
