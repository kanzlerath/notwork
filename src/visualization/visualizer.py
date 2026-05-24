from __future__ import annotations

from pathlib import Path

import cv2


class Visualizer:
    def draw(self, image, objects: list[dict], matches: list[dict] | None = None):
        rendered = image.copy()
        best_by_track = {}
        for match in matches or []:
            if "query_track_id" in match:
                best_by_track[match["query_track_id"]] = match.get("best_match") or {}
            else:
                best_by_track[match["track_id"]] = match
        for obj in objects:
            x1, y1, x2, y2 = [int(value) for value in obj["bbox"]]
            cv2.rectangle(rendered, (x1, y1), (x2, y2), (40, 220, 90), 2)
            label = f"track {obj['track_id']}"
            match = best_by_track.get(obj["track_id"])
            if match:
                label += f" sim={match['similarity']:.2f} d={match['distance']:.2f}"
            cv2.putText(
                rendered,
                label,
                (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (40, 220, 90),
                2,
                cv2.LINE_AA,
            )
        return rendered

    @staticmethod
    def save(image, output_dir: str | Path, camera_id: str, frame_id: str) -> Path:
        frame_key = str(frame_id)
        if frame_key.isdigit():
            frame_key = f"{int(frame_key):06d}"
        else:
            frame_key = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in frame_key)
        path = Path(output_dir) / "visualizations" / f"{camera_id}_frame_{frame_key}_result.jpg"
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), image)
        return path

    @staticmethod
    def draw_match_pair(query_crop, match_crop, match: dict):
        import numpy as np

        panel_width = 220
        panel_height = 320
        divider_width = 8
        canvas = np.full((panel_height, panel_width * 2 + divider_width, 3), 242, dtype=np.uint8)
        canvas[:, panel_width : panel_width + divider_width] = 24

        def place_crop(source, x_offset: int) -> None:
            height, width = source.shape[:2]
            if height <= 0 or width <= 0:
                return
            scale = min(panel_width / width, panel_height / height)
            resized_width = max(1, int(width * scale))
            resized_height = max(1, int(height * scale))
            resized = cv2.resize(source, (resized_width, resized_height), interpolation=cv2.INTER_AREA)
            x = x_offset + (panel_width - resized_width) // 2
            y = (panel_height - resized_height) // 2
            canvas[y : y + resized_height, x : x + resized_width] = resized

        place_crop(query_crop, 0)
        place_crop(match_crop, panel_width + divider_width)
        return canvas
