from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

import cv2
import numpy as np


class ResultWriter:
    def __init__(self, output_dir: str | Path):
        self.output_dir = Path(output_dir)
        for name in [
            "detections",
            "crops",
            "embeddings",
            "matches",
            "match_pairs",
            "metrics",
            "visualizations",
            "logs",
        ]:
            (self.output_dir / name).mkdir(parents=True, exist_ok=True)

    def clear(self) -> None:
        protected_dirs = {"runs"}
        for subdir in self.output_dir.iterdir() if self.output_dir.exists() else []:
            if not subdir.is_dir():
                continue
            if subdir.name in protected_dirs:
                continue
            for path in subdir.rglob("*"):
                if path.is_file():
                    path.unlink()
            for path in sorted(subdir.rglob("*"), reverse=True):
                if path.is_dir():
                    try:
                        path.rmdir()
                    except OSError:
                        pass

    @staticmethod
    def clear_directory(path: str | Path) -> None:
        directory = Path(path)
        if not directory.exists():
            return
        for item in directory.iterdir():
            if item.is_dir():
                shutil.rmtree(item)
            else:
                item.unlink()

    def write_json(self, relative_path: str, payload) -> Path:
        path = self.output_dir / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return path

    def save_crop(self, camera_id: str, frame_id: str, track_id: int, crop) -> Path:
        path = self.output_dir / "crops" / f"{camera_id}_frame_{self._format_frame_id(frame_id)}_track_{track_id:03d}.jpg"
        cv2.imwrite(str(path), crop)
        return path

    def save_embedding(self, camera_id: str, frame_id: str, track_id: int, embedding: np.ndarray) -> Path:
        path = self.output_dir / "embeddings" / f"{camera_id}_frame_{self._format_frame_id(frame_id)}_track_{track_id:03d}.npy"
        np.save(path, embedding)
        return path

    def write_metrics_rows(self, rows: list[dict]) -> Path:
        path = self.output_dir / "metrics" / "metrics.csv"
        fieldnames = [
            "frame_id",
            "camera_id",
            "track_id",
            "matched_track_id",
            "distance",
            "similarity",
            "is_match",
            "processing_time",
        ]
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                writer.writerow({key: row.get(key) for key in fieldnames})
        return path

    def save_match_pair(self, filename: str, image) -> Path:
        path = self.output_dir / "match_pairs" / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), image)
        return path

    @staticmethod
    def _format_frame_id(frame_id: str) -> str:
        frame_key = str(frame_id)
        if frame_key.isdigit():
            return f"{int(frame_key):06d}"
        return "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in frame_key)
