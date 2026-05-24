from __future__ import annotations

from typing import Any


class PersonDetector:
    def __init__(self, model_path: str = "yolov8n.pt", confidence_threshold: float = 0.5):
        self.model_path = model_path
        self.confidence_threshold = confidence_threshold
        self._model = None

    def _ensure_model(self):
        if self._model is None:
            from ultralytics import YOLO

            self._model = YOLO(self.model_path)
        return self._model

    def detect(self, image) -> list[dict]:
        model = self._ensure_model()
        results = model.predict(
            source=image,
            conf=self.confidence_threshold,
            classes=[0],
            verbose=False,
        )
        detections: list[dict] = []
        for result in results:
            boxes = getattr(result, "boxes", None)
            if boxes is None:
                continue
            for coords, confidence in zip(boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy()):
                detections.append(
                    {
                        "bbox": [float(coords[0]), float(coords[1]), float(coords[2]), float(coords[3])],
                        "confidence": float(confidence),
                        "class_name": "person",
                    }
                )
        return detections


class AnnotationPersonDetector:
    """Uses WILDTRACK annotations as person boxes for reproducible offline runs."""

    def detect(self, image, annotations: list[Any], camera_index: int) -> list[dict]:
        detections: list[dict] = []
        for annotation in annotations:
            box = annotation.camera_boxes.get(camera_index)
            if box is None:
                continue
            detections.append(
                {
                    "bbox": [box.xmin, box.ymin, box.xmax, box.ymax],
                    "confidence": 1.0,
                    "class_name": "person",
                    "person_id": annotation.person_id,
                    "position_id": annotation.position_id,
                }
            )
        return detections


def attach_annotation_identity(
    detections: list[dict],
    annotations: list[Any],
    camera_index: int,
    iou_threshold: float = 0.3,
) -> list[dict]:
    """Attach WILDTRACK identity fields to detector boxes when annotations are available."""
    if not detections or not annotations:
        return detections

    candidates = []
    for annotation in annotations:
        box = getattr(annotation, "camera_boxes", {}).get(camera_index)
        if box is None:
            continue
        candidates.append(
            {
                "bbox": [box.xmin, box.ymin, box.xmax, box.ymax],
                "person_id": getattr(annotation, "person_id", None),
                "position_id": getattr(annotation, "position_id", None),
            }
        )
    if not candidates:
        return detections

    used: set[int] = set()
    for detection in detections:
        if detection.get("person_id") is not None:
            continue
        bbox = detection.get("bbox")
        if not isinstance(bbox, list) or len(bbox) != 4:
            continue

        best_index = None
        best_iou = 0.0
        for index, candidate in enumerate(candidates):
            if index in used:
                continue
            score = _bbox_iou(bbox, candidate["bbox"])
            if score > best_iou:
                best_iou = score
                best_index = index

        if best_index is None or best_iou < iou_threshold:
            continue
        used.add(best_index)
        candidate = candidates[best_index]
        detection["person_id"] = candidate["person_id"]
        detection["position_id"] = candidate["position_id"]
        detection["gt_iou"] = best_iou
    return detections


def _bbox_iou(first: list[float], second: list[float]) -> float:
    x1 = max(float(first[0]), float(second[0]))
    y1 = max(float(first[1]), float(second[1]))
    x2 = min(float(first[2]), float(second[2]))
    y2 = min(float(first[3]), float(second[3]))
    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    intersection = inter_w * inter_h
    first_area = max(0.0, float(first[2]) - float(first[0])) * max(0.0, float(first[3]) - float(first[1]))
    second_area = max(0.0, float(second[2]) - float(second[0])) * max(0.0, float(second[3]) - float(second[1]))
    union = first_area + second_area - intersection
    return intersection / union if union else 0.0
