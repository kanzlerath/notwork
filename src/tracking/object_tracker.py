from __future__ import annotations

from collections import defaultdict


class ObjectTracker:
    def __init__(self):
        self._next_id: dict[str, int] = defaultdict(lambda: 1)
        self._source_to_track: dict[str, dict[int, int]] = defaultdict(dict)

    def update(self, detections: list[dict], camera_id: str, frame_id: str) -> list[dict]:
        tracked = []
        for detection in detections:
            source_id = detection.get("person_id")
            if source_id is not None:
                source_key = int(source_id)
                if source_key not in self._source_to_track[camera_id]:
                    self._source_to_track[camera_id][source_key] = self._next_id[camera_id]
                    self._next_id[camera_id] += 1
                track_id = self._source_to_track[camera_id][source_key]
            else:
                track_id = self._next_id[camera_id]
                self._next_id[camera_id] += 1
            tracked.append(
                {
                    "track_id": track_id,
                    "bbox": detection["bbox"],
                    "camera_id": camera_id,
                    "frame_id": frame_id,
                    "confidence": detection.get("confidence"),
                    "person_id": detection.get("person_id"),
                    "position_id": detection.get("position_id"),
                }
            )
        return tracked
