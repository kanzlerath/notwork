from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional


@dataclass(frozen=True)
class BoundingBox:
    xmin: float
    ymin: float
    xmax: float
    ymax: float

    @property
    def width(self) -> float:
        return max(0.0, self.xmax - self.xmin)

    @property
    def height(self) -> float:
        return max(0.0, self.ymax - self.ymin)

    @property
    def is_valid(self) -> bool:
        return self.width > 0 and self.height > 0


@dataclass
class PersonAnnotation:
    person_id: Optional[int]
    position_id: Optional[int]
    camera_boxes: Dict[int, BoundingBox] = field(default_factory=dict)


@dataclass
class FrameSample:
    frame_id: str
    image_paths: Dict[int, Path]
    annotations: List[PersonAnnotation]


@dataclass
class CameraInfo:
    index: int
    name: str
    directory: Path


@dataclass
class ReIDObservation:
    camera_index: int
    box: BoundingBox
    track_id: Optional[str] = None
    global_id: Optional[str] = None
    confidence: Optional[float] = None
    similarity: Optional[float] = None
    person_id: Optional[int] = None
    position_id: Optional[int] = None
    source: str = "unknown"
