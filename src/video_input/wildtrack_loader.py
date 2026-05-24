from __future__ import annotations

from pathlib import Path
from typing import Iterator, Optional

import cv2

from src.video_input.wildtrack_dataset import WildtrackDataset


class WildtrackLoader:
    def __init__(self, dataset_path: str | Path, camera_ids: list[str] | None = None):
        self.dataset_path = Path(dataset_path)
        self.dataset = WildtrackDataset(self.dataset_path)
        available = {camera.name: camera.index for camera in self.dataset.cameras}
        selected = camera_ids or list(available.keys())
        self.camera_ids = [camera_id for camera_id in selected if camera_id in available]
        self._camera_to_index = available

    @property
    def frame_ids(self) -> list[str]:
        return self.dataset.frame_ids

    def get_frame(self, camera_id: str | int, frame_id: str | int) -> Optional[dict]:
        camera_name = self._normalize_camera_id(camera_id)
        frame_key = self._normalize_frame_id(frame_id)
        if camera_name not in self._camera_to_index or frame_key not in self.dataset.frame_ids:
            return None

        frame = self.dataset.get_frame(self.dataset.frame_ids.index(frame_key))
        camera_index = self._camera_to_index[camera_name]
        image_path = frame.image_paths.get(camera_index)
        if image_path is None:
            return None
        image = cv2.imread(str(image_path))
        if image is None:
            return None
        return {
            "camera_id": camera_name,
            "camera_index": camera_index,
            "frame_id": frame_key,
            "image": image,
            "image_path": str(image_path),
            "annotations": frame.annotations,
        }

    def iter_frames(
        self,
        frame_start: int = 0,
        frame_end: int | None = None,
    ) -> Iterator[dict]:
        end = len(self.frame_ids) - 1 if frame_end is None else min(frame_end, len(self.frame_ids) - 1)
        for frame_index in range(max(0, frame_start), end + 1):
            frame_id = self.frame_ids[frame_index]
            for camera_id in self.camera_ids:
                item = self.get_frame(camera_id, frame_id)
                if item is not None:
                    yield item

    def annotations_for_frame(self, frame_id: str | int):
        frame_key = self._normalize_frame_id(frame_id)
        return self.dataset.get_frame(self.dataset.frame_ids.index(frame_key)).annotations

    @staticmethod
    def _normalize_frame_id(frame_id: str | int) -> str:
        if isinstance(frame_id, int):
            return f"{frame_id:08d}"
        return frame_id

    @staticmethod
    def _normalize_camera_id(camera_id: str | int) -> str:
        if isinstance(camera_id, int):
            return f"C{camera_id}"
        return camera_id
