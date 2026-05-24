from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from src.models import BoundingBox, CameraInfo, FrameSample, PersonAnnotation


class WildtrackError(Exception):
    pass


@dataclass
class WildtrackStructure:
    root: Path
    image_root: Path
    annotation_root: Path
    cameras: List[CameraInfo]


def _find_first_existing(root: Path, names: Iterable[str]) -> Optional[Path]:
    for name in names:
        candidate = root / name
        if candidate.exists():
            return candidate
    return None


def _sort_key(path: Path) -> Tuple[int, str]:
    digits = "".join(ch for ch in path.name if ch.isdigit())
    return (int(digits) if digits else 10_000, path.name.lower())


def discover_structure(root: Path) -> WildtrackStructure:
    image_root = _find_first_existing(root, ["Image_subsets", "images", "Images", "image_subsets"])
    annotation_root = _find_first_existing(
        root,
        ["annotations_positions", "annotations", "Annotations", "annotation_positions"],
    )
    if image_root is None or annotation_root is None:
        raise WildtrackError(
            "Не удалось найти структуру WILDTRACK. Ожидаются каталоги `Image_subsets` "
            "и `annotations_positions` внутри выбранной папки."
        )

    camera_dirs = [path for path in image_root.iterdir() if path.is_dir()]
    camera_dirs.sort(key=_sort_key)
    if not camera_dirs:
        raise WildtrackError("В каталоге изображений не найдены папки камер.")

    cameras = [
        CameraInfo(index=index, name=path.name, directory=path)
        for index, path in enumerate(camera_dirs)
    ]
    return WildtrackStructure(
        root=root,
        image_root=image_root,
        annotation_root=annotation_root,
        cameras=cameras,
    )


class WildtrackDataset:
    def __init__(self, root: Path):
        self.structure = discover_structure(root)
        self._annotation_cache: Dict[str, List[PersonAnnotation]] = {}
        self.frame_ids = self._load_frame_ids()

    @property
    def cameras(self) -> List[CameraInfo]:
        return self.structure.cameras

    def _load_frame_ids(self) -> List[str]:
        frame_ids = sorted(
            path.stem for path in self.structure.annotation_root.glob("*.json")
        )
        if not frame_ids:
            raise WildtrackError("В каталоге аннотаций не найдены `.json` файлы.")
        return frame_ids

    def get_frame(self, frame_index: int) -> FrameSample:
        frame_id = self.frame_ids[frame_index]
        return FrameSample(
            frame_id=frame_id,
            image_paths=self._resolve_images(frame_id),
            annotations=self._load_annotations(frame_id),
        )

    def _resolve_images(self, frame_id: str) -> Dict[int, Path]:
        image_paths: Dict[int, Path] = {}
        for camera in self.cameras:
            matches = sorted(camera.directory.glob(f"{frame_id}.*"))
            if matches:
                image_paths[camera.index] = matches[0]
        return image_paths

    def _load_annotations(self, frame_id: str) -> List[PersonAnnotation]:
        cached = self._annotation_cache.get(frame_id)
        if cached is not None:
            return cached

        annotation_path = self.structure.annotation_root / f"{frame_id}.json"
        with annotation_path.open("r", encoding="utf-8") as handle:
            raw = json.load(handle)

        if not isinstance(raw, list):
            raise WildtrackError(f"Неожиданный формат аннотаций в {annotation_path.name}")

        parsed = [self._parse_person_entry(entry) for entry in raw]
        self._annotation_cache[frame_id] = parsed
        return parsed

    def _parse_person_entry(self, entry: object) -> PersonAnnotation:
        if not isinstance(entry, dict):
            return PersonAnnotation(person_id=None, position_id=None, camera_boxes={})

        person_id = _safe_int(entry.get("personID", entry.get("person_id", entry.get("personId"))))
        position_id = _safe_int(
            entry.get("positionID", entry.get("position_id", entry.get("positionId")))
        )
        views = self._extract_views(entry)
        return PersonAnnotation(
            person_id=person_id,
            position_id=position_id,
            camera_boxes=views,
        )

    def _extract_views(self, entry: dict) -> Dict[int, BoundingBox]:
        raw_views = entry.get("views")
        if isinstance(raw_views, list):
            return self._parse_views_from_list(raw_views)
        if isinstance(raw_views, dict):
            return self._parse_views_from_mapping(raw_views)

        view_candidates = {
            key: value
            for key, value in entry.items()
            if key.lower().startswith(("view", "cam", "camera"))
        }
        if view_candidates:
            return self._parse_views_from_mapping(view_candidates)
        return {}

    def _parse_views_from_list(self, raw_views: List[object]) -> Dict[int, BoundingBox]:
        camera_boxes: Dict[int, BoundingBox] = {}
        for fallback_index, view in enumerate(raw_views):
            if not isinstance(view, dict):
                continue
            camera_index = _safe_int(
                view.get("viewNum", view.get("view_num", view.get("cameraNum", view.get("camera"))))
            )
            if camera_index is None:
                camera_index = fallback_index
            box = _extract_box(view)
            if box is not None and box.is_valid:
                camera_boxes[camera_index] = box
        return camera_boxes

    def _parse_views_from_mapping(self, raw_views: Dict[object, object]) -> Dict[int, BoundingBox]:
        camera_boxes: Dict[int, BoundingBox] = {}
        for key, value in raw_views.items():
            camera_index = _camera_index_from_key(key)
            if camera_index is None:
                continue
            if isinstance(value, dict):
                box = _extract_box(value)
                if box is not None and box.is_valid:
                    camera_boxes[camera_index] = box
        return camera_boxes


def _safe_int(value: object) -> Optional[int]:
    try:
        if value is None:
            return None
        return int(value)
    except (TypeError, ValueError):
        return None


def _camera_index_from_key(key: object) -> Optional[int]:
    if isinstance(key, int):
        return key
    if not isinstance(key, str):
        return None
    digits = "".join(ch for ch in key if ch.isdigit())
    if not digits:
        return None
    index = int(digits)
    return index - 1 if index > 0 else index


def _extract_box(raw: dict) -> Optional[BoundingBox]:
    keys = (
        ("xmin", "ymin", "xmax", "ymax"),
        ("x1", "y1", "x2", "y2"),
        ("left", "top", "right", "bottom"),
    )
    for keyset in keys:
        if all(key in raw for key in keyset):
            box = BoundingBox(
                xmin=float(raw[keyset[0]]),
                ymin=float(raw[keyset[1]]),
                xmax=float(raw[keyset[2]]),
                ymax=float(raw[keyset[3]]),
            )
            if box.is_valid:
                return box

    if "bbox" in raw:
        bbox = raw["bbox"]
        if isinstance(bbox, list) and len(bbox) == 4:
            box = BoundingBox(
                xmin=float(bbox[0]),
                ymin=float(bbox[1]),
                xmax=float(bbox[2]),
                ymax=float(bbox[3]),
            )
            if box.is_valid:
                return box
        if isinstance(bbox, dict):
            return _extract_box(bbox)

    return None
