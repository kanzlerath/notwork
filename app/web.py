from __future__ import annotations

import json
import mimetypes
import csv
import hashlib
import html
import math
import os
import re
import subprocess
import sys
import signal
import time
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict

from config import EMBEDDING_MODE, MATCH_METRIC, REID_MODEL_NAME, SIMILARITY_THRESHOLD, TOP_K
from src.models import BoundingBox, FrameSample, ReIDObservation
from src.video_input.wildtrack_dataset import WildtrackDataset, WildtrackError
from src.detection.person_detector import AnnotationPersonDetector, PersonDetector, attach_annotation_identity
from src.embedding.embedding_extractor import EmbeddingExtractor
from src.matching.embedding_matcher import EmbeddingMatcher
from src.preprocessing.image_preprocessor import ImagePreprocessor
from src.storage.result_writer import ResultWriter
from src.tracking.object_tracker import ObjectTracker
from src.utils.metrics import summarize_processing
from src.evaluation.evaluator import ReIDEvaluator
from src.visualization.visualizer import Visualizer


HOST = "127.0.0.1"
PORT = 8000
STATIC_DIR = Path(__file__).with_name("static")
INDEX_FILE = STATIC_DIR / "index.html"
ROOT_DIR = Path(__file__).resolve().parents[1]
VIDEO_FRAME_DIR = ROOT_DIR / "tmp" / "video_frames"
WEB_OUTPUT_DIR = ROOT_DIR / "outputs"

_DATASET_CACHE: Dict[str, WildtrackDataset] = {}
_REID_JOB: dict = {
    "running": False,
    "kind": None,
    "status": "idle",
    "started_at": None,
    "finished_at": None,
    "command": [],
    "log_path": None,
    "returncode": None,
    "weights_path": None,
}


def _json_bytes(payload: dict) -> bytes:
    return json.dumps(payload, ensure_ascii=False).encode("utf-8")


def _get_dataset(root: str) -> WildtrackDataset:
    normalized = str(Path(root).expanduser().resolve())
    cached = _DATASET_CACHE.get(normalized)
    if cached is not None:
        return cached
    dataset = WildtrackDataset(Path(normalized))
    _DATASET_CACHE[normalized] = dataset
    return dataset


class WebReIDPipeline:
    modes = ["annotations", "yolo"]

    def __init__(self):
        self.preprocessor = ImagePreprocessor()
        self.annotation_detector = AnnotationPersonDetector()
        self.yolo_detector = PersonDetector("yolov8n.pt", confidence_threshold=0.5)
        self.tracker = ObjectTracker()
        self.extractor = EmbeddingExtractor(device="cpu", embedding_mode=EMBEDDING_MODE, reid_model_name=REID_MODEL_NAME)
        self.matcher = EmbeddingMatcher(
            distance_threshold=0.7,
            similarity_threshold=SIMILARITY_THRESHOLD,
            top_k=TOP_K,
            metric=MATCH_METRIC,
        )
        self.writer = ResultWriter(WEB_OUTPUT_DIR)
        self.visualizer = Visualizer()
        self.gallery: list[dict] = []
        self.detections_payload: list[dict] = []
        self.matches_payload: list[dict] = []
        self.metrics_rows: list[dict] = []
        self.next_identity = 1
        self.saved_match_pairs = 0
        self.current_output_run_id = ""
        self.current_output_run_metadata: dict = {}
        self.match_run_index = 0
        self.current_match_run_id = ""
        self.current_match_run_metadata: dict = {}

    def configure(
        self,
        embedding_mode: str,
        similarity_threshold: float,
        top_k: int,
        model_path: str | None = None,
    ) -> None:
        if embedding_mode not in {"reid", "baseline"}:
            raise ValueError("embedding_mode must be reid or baseline")
        previous_signature = self._match_run_signature()
        encoder_reloaded = embedding_mode != self.extractor.embedding_mode or bool(model_path)
        if encoder_reloaded:
            self.extractor = EmbeddingExtractor(
                model_path=model_path,
                device="cpu",
                embedding_mode=embedding_mode,
                reid_model_name=REID_MODEL_NAME,
            )
            self.gallery = []
        self.matcher.similarity_threshold = similarity_threshold
        self.matcher.top_k = max(1, int(top_k))
        if encoder_reloaded or self._match_run_signature() != previous_signature:
            self.reset_session()

    def reset_session(self) -> None:
        self.tracker = ObjectTracker()
        self.gallery = []
        self.detections_payload = []
        self.matches_payload = []
        self.metrics_rows = []
        self.next_identity = 1
        self.saved_match_pairs = 0
        self.current_output_run_id = ""
        self.current_output_run_metadata = {}
        self.current_match_run_id = ""
        self.current_match_run_metadata = {}

    def cleanup_session_files(self) -> None:
        self.reset_session()
        ResultWriter.clear_directory(VIDEO_FRAME_DIR)

    def export_labeled_frames(
        self,
        root: str | Path,
        source: str,
        mode: str,
        start: int = 0,
        end: int | None = None,
        step: int = 1,
    ) -> dict:
        import cv2

        root_path = Path(root).expanduser().resolve()
        source = source if source in {"frames", "video"} else "frames"
        mode = mode if mode in self.modes else "annotations"
        step = max(1, int(step))
        tracker = ObjectTracker()
        export_id = f"{int(time.time())}_{source}_{mode}"
        output_root = WEB_OUTPUT_DIR / "exports" / export_id

        if source == "video":
            metadata = _load_video_metadata(root_path)
            frames_count = int(metadata["frames_count"])

            def load_sample(frame_index: int) -> FrameSample:
                return FrameSample(
                    frame_id=f"video_{frame_index:09d}",
                    image_paths=_extract_video_frames(root_path, frame_index),
                    annotations=_video_annotations(root_path, frame_index),
                )
        else:
            dataset = _get_dataset(str(root_path))
            frames_count = len(dataset.frame_ids)

            def load_sample(frame_index: int) -> FrameSample:
                return dataset.get_frame(frame_index)

        if frames_count <= 0:
            raise ValueError("Нет кадров для экспорта.")
        start = max(0, min(int(start), frames_count - 1))
        end_index = frames_count - 1 if end is None else max(0, min(int(end), frames_count - 1))
        if end_index < start:
            raise ValueError("Конечный кадр должен быть не меньше начального.")

        processed_frames = 0
        saved_images = 0
        detections_count = 0
        warnings: list[str] = []
        cameras_seen: set[str] = set()

        for frame_index in range(start, end_index + 1, step):
            frame = load_sample(frame_index)
            processed_frames += 1
            for camera_index, image_path in sorted(frame.image_paths.items()):
                image = cv2.imread(str(image_path))
                camera_id = f"C{camera_index + 1}"
                cameras_seen.add(camera_id)
                if image is None:
                    warnings.append(f"Не удалось прочитать {image_path}.")
                    continue
                try:
                    if mode == "yolo":
                        detections = self.yolo_detector.detect(image)
                        detections = attach_annotation_identity(detections, frame.annotations, camera_index)
                    else:
                        detections = self.annotation_detector.detect(image, frame.annotations, camera_index)
                    tracked = tracker.update(detections, camera_id, frame.frame_id)
                except Exception as exc:
                    warnings.append(f"{camera_id}, frame {frame.frame_id}: {exc}")
                    tracked = []
                detections_count += len(tracked)
                rendered = self._draw_export_frame(image, tracked)
                camera_dir = output_root / camera_id
                camera_dir.mkdir(parents=True, exist_ok=True)
                frame_token = _safe_file_token(frame.frame_id)
                output_path = camera_dir / f"{frame_index:09d}_{frame_token}.jpg"
                cv2.imwrite(str(output_path), rendered)
                saved_images += 1

        metadata = {
            "export_id": export_id,
            "created_at": int(time.time()),
            "root": str(root_path),
            "source": source,
            "mode": mode,
            "start": start,
            "end": end_index,
            "step": step,
            "frames_count": frames_count,
            "processed_frames": processed_frames,
            "saved_images": saved_images,
            "detections": detections_count,
            "cameras": sorted(cameras_seen),
            "output_dir": str(output_root),
            "warnings": warnings[:50],
        }
        output_root.mkdir(parents=True, exist_ok=True)
        (output_root / "export.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
        return metadata

    @staticmethod
    def _draw_export_frame(image, objects: list[dict]):
        import cv2

        rendered = image.copy()
        height, width = rendered.shape[:2]
        for obj in objects:
            x1, y1, x2, y2 = [int(round(value)) for value in obj["bbox"]]
            x1 = max(0, min(width - 1, x1))
            x2 = max(0, min(width - 1, x2))
            y1 = max(0, min(height - 1, y1))
            y2 = max(0, min(height - 1, y2))
            if x2 <= x1 or y2 <= y1:
                continue
            color = (40, 220, 90)
            cv2.rectangle(rendered, (x1, y1), (x2, y2), color, 2)
            person_id = obj.get("person_id")
            global_label = person_id if person_id is not None else obj.get("position_id")
            global_label = global_label if global_label is not None else obj.get("track_id")
            label = f"ID {global_label} (t{obj.get('track_id', '?')})"
            confidence = obj.get("confidence")
            if confidence is not None:
                label += f" {float(confidence):.2f}"
            (label_width, label_height), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.58, 2)
            label_y = max(label_height + 8, y1)
            cv2.rectangle(
                rendered,
                (x1, label_y - label_height - baseline - 8),
                (min(width - 1, x1 + label_width + 10), label_y + baseline - 2),
                color,
                -1,
            )
            cv2.putText(
                rendered,
                label,
                (x1 + 5, label_y - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                (12, 24, 16),
                2,
                cv2.LINE_AA,
            )
        return rendered

    def process_frame(self, frame: FrameSample, mode: str = "annotations", context: dict | None = None):
        import cv2

        mode = mode if mode in self.modes else "annotations"
        run_context = self._normalize_run_context(context, mode)
        if self.current_output_run_id and self._run_context_signature(run_context) != self._run_context_signature(
            self.current_output_run_metadata.get("run_context") or {}
        ):
            self.reset_session()
        if not self.current_output_run_id:
            self._start_output_run("processing", run_context)
        observations: list[ReIDObservation] = []
        warnings: list[str] = []

        for camera_index, image_path in sorted(frame.image_paths.items()):
            started = time.perf_counter()
            image = cv2.imread(str(image_path))
            if image is None:
                warnings.append(f"Не удалось прочитать изображение {image_path.name}.")
                continue

            camera_id = f"C{camera_index + 1}"
            try:
                if mode == "yolo":
                    detections = self.yolo_detector.detect(image)
                    detections = attach_annotation_identity(detections, frame.annotations, camera_index)
                else:
                    detections = self.annotation_detector.detect(image, frame.annotations, camera_index)
            except Exception as exc:
                warnings.append(f"Detection error on {camera_id}: {exc}")
                continue

            tracked = self.tracker.update(detections, camera_id, frame.frame_id)
            camera_matches: list[dict] = []
            for obj in tracked:
                crop = self.preprocessor.crop_bbox(image, obj["bbox"])
                if crop is None:
                    continue
                crop = self.preprocessor.preprocess_crop(crop)
                try:
                    embedding = self.extractor.extract(crop)
                except Exception as exc:
                    warnings.append(f"Embedding error on {camera_id}: {exc}")
                    continue

                crop_path = self.writer.save_crop(camera_id, frame.frame_id, obj["track_id"], crop)
                embedding_path = self.writer.save_embedding(camera_id, frame.frame_id, obj["track_id"], embedding)
                global_id, similarity = self._resolve_identity(obj, embedding, camera_id)
                query = {
                    **obj,
                    "frame_id": frame.frame_id,
                    "camera_id": camera_id,
                    "global_id": global_id,
                    "embedding": embedding,
                    "crop_path": str(crop_path),
                }
                object_matches = self._match_gallery(query)
                for match_record in object_matches:
                    pair_path = self._save_match_pair(crop, match_record)
                    if pair_path:
                        match_record["match_pair_path"] = str(pair_path)
                        self.saved_match_pairs += 1
                camera_matches.extend(object_matches)
                self.matches_payload.extend(object_matches)

                box = BoundingBox(*obj["bbox"])
                observation = ReIDObservation(
                    camera_index=camera_index,
                    box=box,
                    track_id=f"{camera_id}-t{obj['track_id']}",
                    global_id=global_id,
                    confidence=obj.get("confidence"),
                    similarity=similarity,
                    person_id=obj.get("person_id"),
                    position_id=obj.get("position_id"),
                    source=f"src_{mode}",
                )
                observations.append(observation)

                self.detections_payload.append(
                    {
                        "frame_id": frame.frame_id,
                        "camera_id": camera_id,
                        "track_id": obj["track_id"],
                        "global_id": global_id,
                        "person_id": obj.get("person_id"),
                        "position_id": obj.get("position_id"),
                        "confidence": obj.get("confidence"),
                        "bbox": obj["bbox"],
                        "crop_path": str(crop_path),
                        "embedding_path": str(embedding_path),
                        "embedding_mode": self.extractor.embedding_mode,
                        "detection_mode": mode,
                        "source": run_context.get("source"),
                        "gt_iou": obj.get("gt_iou"),
                    }
                )

                self.gallery.append(
                    {
                        "camera_id": camera_id,
                        "frame_id": frame.frame_id,
                        "track_id": obj["track_id"],
                        "global_id": global_id,
                        "person_id": obj.get("person_id"),
                        "position_id": obj.get("position_id"),
                        "crop_path": str(crop_path),
                        "embedding": embedding,
                    }
                )

            elapsed = time.perf_counter() - started
            if camera_matches:
                for match in camera_matches:
                    self.metrics_rows.append(
                        {
                            "frame_id": frame.frame_id,
                            "camera_id": camera_id,
                            "track_id": match["query_track_id"],
                            "matched_track_id": (match.get("best_match") or {}).get("track_id"),
                            "distance": (match.get("best_match") or {}).get("distance"),
                            "similarity": (match.get("best_match") or {}).get("similarity"),
                            "is_match": match["is_match"],
                            "processing_time": elapsed,
                        }
                    )
            else:
                self.metrics_rows.append(
                    {
                        "frame_id": frame.frame_id,
                        "camera_id": camera_id,
                        "track_id": None,
                        "matched_track_id": None,
                        "distance": None,
                        "similarity": None,
                        "is_match": False,
                        "processing_time": elapsed,
                    }
                )

        self.writer.write_json("detections/detections.json", self.detections_payload)
        self.writer.write_json("matches/matches.json", self.matches_payload)
        self.writer.write_metrics_rows(self.metrics_rows)
        summary = summarize_processing(
            self.metrics_rows,
            len(self.detections_payload),
            len(self.detections_payload),
            sum(1 for match in self.matches_payload if match.get("is_match")),
        )
        self.writer.write_json("metrics/summary.json", summary)
        self._write_current_run_metadata()
        return type(
            "PipelineOutput",
            (),
            {"mode": f"src_{mode}", "observations": observations, "warnings": warnings},
        )()

    def _resolve_identity(self, obj: dict, embedding, camera_id: str) -> tuple[str, float | None]:
        if obj.get("person_id") is not None:
            return f"gid-{obj['person_id']}", 1.0
        candidates = self.matcher.rank_candidates(embedding, self.gallery, query_camera_id=camera_id, top_k=1)
        best = candidates[0] if candidates and candidates[0]["is_match"] else None
        if best is not None:
            return best["global_id"], best["similarity"]
        global_id = f"gid-{self.next_identity}"
        self.next_identity += 1
        return global_id, None

    def _match_gallery(self, query: dict) -> list[dict]:
        match_record = self.matcher.match_gallery(query, self.gallery)
        if match_record["best_match"] is None:
            return []
        return [match_record]

    def _save_match_pair(self, query_crop, match_record: dict) -> Path | None:
        import cv2

        best = match_record.get("best_match") or {}
        match_crop_path = best.get("crop_path")
        if not match_crop_path:
            return None
        matched_crop = cv2.imread(str(match_crop_path))
        if matched_crop is None:
            return None
        rendered = self.visualizer.draw_match_pair(query_crop, matched_crop, match_record)
        match_record["pair_run_id"] = self.current_match_run_id
        match_record["pair_run"] = self.current_match_run_metadata
        match_record["search_params"] = self.current_match_run_metadata.get("search_params", {})
        filename = (
            f"match_{_safe_file_token(match_record.get('query_frame_id'))}_"
            f"{match_record.get('query_camera_id')}_track{int(match_record.get('query_track_id')):03d}_"
            f"{_safe_file_token(best.get('frame_id'))}_"
            f"{best.get('camera_id')}_track{int(best.get('track_id')):03d}_"
            f"{self.saved_match_pairs + 1:03d}.jpg"
        )
        return self.writer.save_match_pair(filename, rendered)

    def _normalize_run_context(self, context: dict | None, mode: str) -> dict:
        raw = dict(context or {})
        raw.setdefault("detection_mode", mode)
        normalized = {}
        for key in ("source", "dataset_root", "detection_mode"):
            value = raw.get(key)
            if value is not None and value != "":
                normalized[key] = str(value)
        return normalized

    def _run_context_signature(self, context: dict) -> str:
        return json.dumps(
            {key: context.get(key) for key in ("source", "dataset_root", "detection_mode")},
            sort_keys=True,
            ensure_ascii=False,
        )

    def _start_output_run(self, reason: str, context: dict | None = None) -> None:
        self.match_run_index += 1
        params = json.loads(self._match_run_signature())
        stamp = int(time.time())
        digest = hashlib.sha1(f"{stamp}:{self.match_run_index}:{self._match_run_signature()}".encode("utf-8")).hexdigest()[:8]
        mode = params.get("embedding_mode") or "reid"
        raw_model_token = Path(params.get("model_path") or params.get("model_name") or "default").stem
        model_token = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in raw_model_token).strip("_") or "default"
        run_id = f"{stamp}_{mode}_{model_token}_{digest}"
        self.current_output_run_id = run_id
        self.current_output_run_metadata = {
            "run_id": run_id,
            "created_at": stamp,
            "reason": reason,
            "search_params": params,
            "run_context": context or {},
            "source": (context or {}).get("source"),
            "dataset_root": (context or {}).get("dataset_root"),
            "detection_mode": (context or {}).get("detection_mode"),
            "output_dir": str(WEB_OUTPUT_DIR / "runs" / run_id),
        }
        self.current_match_run_id = run_id
        self.current_match_run_metadata = self.current_output_run_metadata
        self.writer = ResultWriter(WEB_OUTPUT_DIR / "runs" / run_id)
        self._write_current_run_metadata()

    def _write_current_run_metadata(self) -> None:
        if not self.current_output_run_id:
            return
        self.writer.write_json("run.json", self.current_output_run_metadata)
        self.writer.write_json("match_pairs/metadata.json", self.current_match_run_metadata)

    def _match_run_signature(self) -> str:
        payload = {
            "embedding_mode": self.extractor.embedding_mode,
            "model_name": REID_MODEL_NAME,
            "model_path": str(self.extractor.model_path) if self.extractor.model_path else None,
            "metric": self.matcher.metric,
            "distance_threshold": self.matcher.distance_threshold,
            "similarity_threshold": self.matcher.similarity_threshold,
            "top_k": self.matcher.top_k,
        }
        return json.dumps(payload, sort_keys=True, ensure_ascii=False)

class ReIDRequestHandler(BaseHTTPRequestHandler):
    pipeline = WebReIDPipeline()

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/":
            self._serve_file(INDEX_FILE, "text/html; charset=utf-8")
            return
        if parsed.path == "/api/load":
            self._handle_load(parsed.query)
            return
        if parsed.path == "/api/frame":
            self._handle_frame(parsed.query)
            return
        if parsed.path == "/api/video/load":
            self._handle_video_load(parsed.query)
            return
        if parsed.path == "/api/video/frame":
            self._handle_video_frame(parsed.query)
            return
        if parsed.path == "/api/video/batch":
            self._handle_video_batch(parsed.query)
            return
        if parsed.path == "/api/export/frames":
            self._handle_export_frames(parsed.query)
            return
        if parsed.path == "/api/outputs":
            self._handle_outputs()
            return
        if parsed.path == "/api/reid/config":
            self._handle_reid_config(parsed.query)
            return
        if parsed.path == "/api/reid/build-dataset":
            self._handle_reid_build_dataset(parsed.query)
            return
        if parsed.path == "/api/reid/train":
            self._handle_reid_train(parsed.query)
            return
        if parsed.path == "/api/reid/job-status":
            self._handle_reid_job_status()
            return
        if parsed.path == "/api/evaluate":
            self._handle_evaluate()
            return
        if parsed.path == "/api/calibrate":
            self._handle_calibrate(parsed.query)
            return
        if parsed.path == "/api/match-pair":
            self._handle_match_pair(parsed.query)
            return
        if parsed.path == "/api/report":
            self._handle_report(parsed.query)
            return
        if parsed.path == "/image":
            self._handle_image(parsed.query)
            return
        if parsed.path == "/video-image":
            self._handle_video_image(parsed.query)
            return
        self.send_error(HTTPStatus.NOT_FOUND, "Not found")

    def log_message(self, format: str, *args) -> None:
        return

    def _handle_load(self, query_string: str) -> None:
        params = urllib.parse.parse_qs(query_string)
        root = params.get("root", [""])[0].strip()
        if not root:
            self._send_json(
                {"ok": False, "error": "Передайте параметр root с путем к корню датасета."},
                HTTPStatus.BAD_REQUEST,
            )
            return

        try:
            dataset = _get_dataset(root)
        except WildtrackError as exc:
            self._send_json({"ok": False, "error": str(exc)}, HTTPStatus.BAD_REQUEST)
            return

        self.pipeline.reset_session()
        payload = {
            "ok": True,
            "root": str(Path(root).expanduser().resolve()),
            "frames_count": len(dataset.frame_ids),
            "pipeline_modes": self.pipeline.modes,
            "cameras": [
                {"index": camera.index, "name": camera.name}
                for camera in dataset.cameras
            ],
        }
        self._send_json(payload)

    def _handle_video_batch(self, query_string: str) -> None:
        params = urllib.parse.parse_qs(query_string)
        root = params.get("root", [""])[0].strip()
        if not root:
            self._send_json({"ok": False, "error": "Не указан путь к датасету."}, HTTPStatus.BAD_REQUEST)
            return

        try:
            start = max(0, int(params.get("start", ["0"])[0]))
            limit = max(1, min(200, int(params.get("limit", ["20"])[0])))
            step = max(1, int(params.get("step", ["300"])[0]))
            reset = params.get("reset", ["0"])[0] == "1"
            root_path = Path(root).expanduser().resolve()
            metadata = _load_video_metadata(root_path)
            if reset or start == 0:
                self.pipeline.reset_session()
            processed = []
            for frame_index in range(start, min(metadata["frames_count"], start + limit * step), step):
                frame_id = f"video_{frame_index:09d}"
                image_paths = _extract_video_frames(root_path, frame_index)
                frame = FrameSample(
                    frame_id=frame_id,
                    image_paths=image_paths,
                    annotations=_video_annotations(root_path, frame_index),
                )
                mode = params.get("mode", ["annotations"])[0].strip() or "annotations"
                self.pipeline.process_frame(
                    frame,
                    mode,
                    {
                        "source": "video",
                        "dataset_root": str(root_path),
                        "detection_mode": mode,
                    },
                )
                processed.append(frame_index)
        except ValueError:
            self._send_json({"ok": False, "error": "Параметры start, limit и step должны быть числами."}, HTTPStatus.BAD_REQUEST)
            return
        except Exception as exc:
            self._send_json(
                {"ok": False, "error": f"Ошибка пакетной обработки: {exc}"},
                HTTPStatus.INTERNAL_SERVER_ERROR,
            )
            return

        self._send_json(
            {
                "ok": True,
                "root": str(root_path),
                "processed": processed,
                "count": len(processed),
                "next_start": processed[-1] + step if processed else start,
            }
        )

    def _handle_export_frames(self, query_string: str) -> None:
        params = urllib.parse.parse_qs(query_string)
        root = params.get("root", [""])[0].strip()
        if not root:
            self._send_json({"ok": False, "error": "Не указан путь к датасету."}, HTTPStatus.BAD_REQUEST)
            return
        try:
            source = params.get("source", ["frames"])[0].strip() or "frames"
            mode = params.get("mode", ["annotations"])[0].strip() or "annotations"
            start = int(params.get("start", ["0"])[0])
            raw_end = params.get("end", [""])[0].strip()
            end = int(raw_end) if raw_end else None
            step = int(params.get("step", ["1"])[0])
            result = self.pipeline.export_labeled_frames(root, source, mode, start=start, end=end, step=step)
        except ValueError as exc:
            self._send_json({"ok": False, "error": str(exc)}, HTTPStatus.BAD_REQUEST)
            return
        except Exception as exc:
            self._send_json(
                {"ok": False, "error": f"Ошибка экспорта кадров: {exc}"},
                HTTPStatus.INTERNAL_SERVER_ERROR,
            )
            return
        self._send_json({"ok": True, "export": result})

    def _handle_video_load(self, query_string: str) -> None:
        params = urllib.parse.parse_qs(query_string)
        root = params.get("root", [""])[0].strip()
        if not root:
            self._send_json({"ok": False, "error": "Не указан путь к датасету."}, HTTPStatus.BAD_REQUEST)
            return

        try:
            metadata = _load_video_metadata(Path(root).expanduser().resolve())
        except (OSError, ValueError) as exc:
            self._send_json({"ok": False, "error": str(exc)}, HTTPStatus.BAD_REQUEST)
            return

        self._send_json({"ok": True, **metadata})

    def _handle_outputs(self) -> None:
        params = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
        run_id = params.get("run_id", [self.pipeline.current_output_run_id])[0].strip() or self.pipeline.current_output_run_id
        try:
            self._send_json({"ok": True, **_read_outputs_summary(WEB_OUTPUT_DIR, run_id=run_id)})
        except Exception as exc:
            self._send_json(
                {"ok": False, "error": f"Ошибка чтения outputs: {exc}"},
                HTTPStatus.INTERNAL_SERVER_ERROR,
            )
            return

    def _handle_reid_config(self, query_string: str) -> None:
        params = urllib.parse.parse_qs(query_string)
        embedding_mode = params.get("embedding_mode", [self.pipeline.extractor.embedding_mode])[0]
        model_path = params.get("model_path", [""])[0].strip() or None
        try:
            similarity_threshold = float(params.get("similarity_threshold", [str(self.pipeline.matcher.similarity_threshold)])[0])
            top_k = int(params.get("top_k", [str(self.pipeline.matcher.top_k)])[0])
            self.pipeline.configure(embedding_mode, similarity_threshold, top_k, model_path=model_path)
        except (TypeError, ValueError) as exc:
            self._send_json({"ok": False, "error": f"Некорректные настройки Re-ID: {exc}"}, HTTPStatus.BAD_REQUEST)
            return
        self._send_json(
            {
                "ok": True,
                "embedding_mode": self.pipeline.extractor.embedding_mode,
                "similarity_threshold": self.pipeline.matcher.similarity_threshold,
                "top_k": self.pipeline.matcher.top_k,
                "metric": self.pipeline.matcher.metric,
                "model_path": str(self.pipeline.extractor.model_path) if self.pipeline.extractor.model_path else None,
            }
        )

    def _handle_reid_build_dataset(self, query_string: str) -> None:
        params = urllib.parse.parse_qs(query_string)
        root = params.get("root", [""])[0].strip()
        output_dir = params.get("output_dir", ["data/reid_wildtrack"])[0].strip() or "data/reid_wildtrack"
        if not root:
            self._send_json({"ok": False, "error": "Сначала укажите и загрузите WILDTRACK dataset."}, HTTPStatus.BAD_REQUEST)
            return
        try:
            command = [
                sys.executable,
                "main.py",
                "build-reid-dataset",
                "--dataset_path",
                root,
                "--reid_data_dir",
                output_dir,
                "--train_ratio",
                str(float(params.get("train_ratio", ["0.7"])[0])),
                "--frame_step",
                str(max(1, int(params.get("frame_step", ["1"])[0]))),
                "--clear_reid_data",
            ]
            job = _start_reid_job("build-dataset", command)
            self._send_json({"ok": True, "job": job})
        except Exception as exc:
            self._send_json({"ok": False, "error": f"Ошибка сборки Re-ID dataset: {exc}"}, HTTPStatus.INTERNAL_SERVER_ERROR)

    def _handle_reid_train(self, query_string: str) -> None:
        params = urllib.parse.parse_qs(query_string)
        data_root = params.get("data_root", ["data/reid_wildtrack"])[0].strip() or "data/reid_wildtrack"
        loss = params.get("loss", ["siamese"])[0].strip().lower()
        if loss not in {"siamese", "triplet", "softmax"}:
            loss = "siamese"
        default_weights = "tmp/torch/checkpoints/osnet_x1_0_wildtrack_siamese.pt" if loss == "siamese" else "tmp/torch/checkpoints/osnet_x1_0_wildtrack.pt"
        output_weights = params.get("output_weights", [default_weights])[0].strip() or default_weights
        try:
            command_name = "train-siamese" if loss == "siamese" else "train-reid"
            command = [
                sys.executable,
                "main.py",
                command_name,
                "--reid_data_dir",
                data_root,
                "--train_save_dir",
                params.get("save_dir", ["runs/reid_train"])[0].strip() or "runs/reid_train",
                "--trained_weights",
                output_weights,
                "--reid_model_name",
                REID_MODEL_NAME,
                "--max_epoch",
                str(max(0, int(params.get("max_epoch", ["30"])[0]))),
                "--batch_size",
                str(max(1, int(params.get("batch_size", ["32"])[0]))),
                "--lr",
                str(float(params.get("lr", ["0.0003"])[0])),
                "--workers",
                str(max(0, int(params.get("workers", ["0"])[0]))),
            ]
            if loss == "siamese":
                command.extend(
                    [
                        "--pairs_per_epoch",
                        str(max(2, int(params.get("pairs_per_epoch", ["4000"])[0]))),
                    ]
                )
            else:
                command.extend(["--loss", loss])
            if params.get("gpu", ["0"])[0] == "1":
                command.append("--gpu")
            job = _start_reid_job("train", command, weights_path=output_weights)
            self._send_json({"ok": True, "job": job})
        except Exception as exc:
            self._send_json({"ok": False, "error": f"Ошибка обучения Re-ID: {exc}"}, HTTPStatus.INTERNAL_SERVER_ERROR)

    def _handle_reid_job_status(self) -> None:
        self._send_json({"ok": True, "job": _read_reid_job_status()})

    def _handle_evaluate(self) -> None:
        params = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
        run_id = params.get("run_id", [self.pipeline.current_output_run_id])[0].strip() or self.pipeline.current_output_run_id
        run_dir = _resolve_output_run_dir(WEB_OUTPUT_DIR, run_id)
        try:
            result = ReIDEvaluator(run_dir).evaluate()
            self._send_json({"ok": True, "evaluation": result})
        except Exception as exc:
            self._send_json({"ok": False, "error": f"Ошибка evaluation: {exc}"}, HTTPStatus.INTERNAL_SERVER_ERROR)

    def _handle_calibrate(self, query_string: str) -> None:
        params = urllib.parse.parse_qs(query_string)
        raw = params.get("thresholds", ["0.50,0.55,0.60,0.65,0.70,0.75,0.80,0.85"])[0]
        run_id = params.get("run_id", [self.pipeline.current_output_run_id])[0].strip() or self.pipeline.current_output_run_id
        run_dir = _resolve_output_run_dir(WEB_OUTPUT_DIR, run_id)
        try:
            thresholds = [float(item.strip()) for item in raw.split(",") if item.strip()]
            result = ReIDEvaluator(run_dir).calibrate(thresholds)
            self._send_json({"ok": True, "calibration": result})
        except Exception as exc:
            self._send_json({"ok": False, "error": f"Ошибка калибровки: {exc}"}, HTTPStatus.INTERNAL_SERVER_ERROR)

    def _handle_match_pair(self, query_string: str) -> None:
        params = urllib.parse.parse_qs(query_string)
        path_raw = params.get("path", [""])[0].strip()
        if not path_raw:
            self.send_error(HTTPStatus.BAD_REQUEST, "Missing path")
            return
        path = Path(path_raw)
        if not path.is_absolute():
            path = ROOT_DIR / path
        try:
            resolved = path.resolve()
            allowed = WEB_OUTPUT_DIR.resolve()
            if allowed not in [resolved, *resolved.parents]:
                raise ValueError
        except ValueError:
            self.send_error(HTTPStatus.BAD_REQUEST, "Invalid match pair path")
            return
        if not resolved.exists():
            self.send_error(HTTPStatus.NOT_FOUND, "Match pair not found")
            return
        self._serve_file(resolved, "image/jpeg")

    def _handle_report(self, query_string: str) -> None:
        params = urllib.parse.parse_qs(query_string)
        run_id = params.get("run_id", [self.pipeline.current_output_run_id])[0].strip() or self.pipeline.current_output_run_id
        run_dir = _resolve_output_run_dir(WEB_OUTPUT_DIR, run_id)
        report_path = run_dir / "metrics" / "testing_report.html"
        if not report_path.exists():
            _read_outputs_summary(WEB_OUTPUT_DIR, run_id=run_id)
        if not report_path.exists():
            self.send_error(HTTPStatus.NOT_FOUND, "Report not found")
            return
        self._serve_file(report_path, "text/html; charset=utf-8")

    def _handle_frame(self, query_string: str) -> None:
        params = urllib.parse.parse_qs(query_string)
        root = params.get("root", [""])[0].strip()
        mode = params.get("mode", ["annotations"])[0].strip() or "annotations"
        if not root:
            self._send_json({"ok": False, "error": "Не указан путь к датасету."}, HTTPStatus.BAD_REQUEST)
            return

        try:
            index = int(params.get("index", ["0"])[0])
        except ValueError:
            self._send_json({"ok": False, "error": "Параметр index должен быть числом."}, HTTPStatus.BAD_REQUEST)
            return

        try:
            dataset = _get_dataset(root)
            if index < 0 or index >= len(dataset.frame_ids):
                raise IndexError
            frame = dataset.get_frame(index)
            output = self.pipeline.process_frame(
                frame,
                mode,
                {
                    "source": "frames",
                    "dataset_root": str(Path(root).expanduser().resolve()),
                    "detection_mode": mode,
                },
            )
        except WildtrackError as exc:
            self._send_json({"ok": False, "error": str(exc)}, HTTPStatus.BAD_REQUEST)
            return
        except IndexError:
            self._send_json({"ok": False, "error": "Индекс кадра вне диапазона."}, HTTPStatus.BAD_REQUEST)
            return
        except Exception as exc:
            self._send_json(
                {"ok": False, "error": f"Ошибка обработки кадра: {exc}"},
                HTTPStatus.INTERNAL_SERVER_ERROR,
            )
            return

        per_camera = {}
        for detection in output.observations:
            per_camera.setdefault(str(detection.camera_index), []).append(
                {
                    "xmin": detection.box.xmin,
                    "ymin": detection.box.ymin,
                    "xmax": detection.box.xmax,
                    "ymax": detection.box.ymax,
                    "track_id": detection.track_id,
                    "global_id": detection.global_id,
                    "person_id": detection.person_id,
                    "position_id": detection.position_id,
                    "confidence": detection.confidence,
                    "similarity": detection.similarity,
                    "source": detection.source,
                }
            )

        images = {}
        for camera_index, image_path in frame.image_paths.items():
            images[str(camera_index)] = {
                "url": (
                    "/image?"
                    + urllib.parse.urlencode(
                        {
                            "root": str(Path(root).expanduser().resolve()),
                            "camera": str(camera_index),
                            "frame_id": frame.frame_id,
                        }
                    )
                ),
                "name": image_path.name,
            }

        payload = {
            "ok": True,
            "mode": output.mode,
            "frame_id": frame.frame_id,
            "frame_index": index,
            "frames_count": len(dataset.frame_ids),
            "images": images,
            "detections": per_camera,
            "warnings": output.warnings,
        }
        self._send_json(payload)

    def _handle_video_frame(self, query_string: str) -> None:
        params = urllib.parse.parse_qs(query_string)
        root = params.get("root", [""])[0].strip()
        mode = params.get("mode", ["annotations"])[0].strip() or "annotations"
        if not root:
            self._send_json({"ok": False, "error": "Не указан путь к датасету."}, HTTPStatus.BAD_REQUEST)
            return

        try:
            index = int(params.get("index", ["0"])[0])
        except ValueError:
            self._send_json({"ok": False, "error": "Параметр index должен быть числом."}, HTTPStatus.BAD_REQUEST)
            return

        try:
            root_path = Path(root).expanduser().resolve()
            metadata = _load_video_metadata(root_path)
            if index < 0 or index >= metadata["frames_count"]:
                raise IndexError
            image_paths = _extract_video_frames(root_path, index)
            frame = FrameSample(
                frame_id=f"video_{index:09d}",
                image_paths=image_paths,
                annotations=_video_annotations(root_path, index),
            )
            output = self.pipeline.process_frame(
                frame,
                mode,
                {
                    "source": "video",
                    "dataset_root": str(root_path),
                    "detection_mode": mode,
                },
            )
        except IndexError:
            self._send_json({"ok": False, "error": "Индекс кадра вне диапазона."}, HTTPStatus.BAD_REQUEST)
            return
        except Exception as exc:
            self._send_json(
                {"ok": False, "error": f"Ошибка обработки видеокадра: {exc}"},
                HTTPStatus.INTERNAL_SERVER_ERROR,
            )
            return

        per_camera = {}
        for detection in output.observations:
            per_camera.setdefault(str(detection.camera_index), []).append(
                {
                    "xmin": detection.box.xmin,
                    "ymin": detection.box.ymin,
                    "xmax": detection.box.xmax,
                    "ymax": detection.box.ymax,
                    "track_id": detection.track_id,
                    "global_id": detection.global_id,
                    "person_id": detection.person_id,
                    "position_id": detection.position_id,
                    "confidence": detection.confidence,
                    "similarity": detection.similarity,
                    "source": detection.source,
                }
            )

        images = {}
        for camera_index, image_path in image_paths.items():
            images[str(camera_index)] = {
                "url": (
                    "/video-image?"
                    + urllib.parse.urlencode(
                        {
                            "root": str(root_path),
                            "camera": str(camera_index),
                            "index": str(index),
                        }
                    )
                ),
                "name": image_path.name,
            }

        payload = {
            "ok": True,
            "mode": output.mode,
            "source": "video",
            "frame_id": frame.frame_id,
            "frame_index": index,
            "frames_count": metadata["frames_count"],
            "fps": metadata["fps"],
            "images": images,
            "detections": per_camera,
            "warnings": output.warnings,
        }
        self._send_json(payload)

    def _handle_image(self, query_string: str) -> None:
        params = urllib.parse.parse_qs(query_string)
        root = params.get("root", [""])[0].strip()
        frame_id = params.get("frame_id", [""])[0].strip()
        camera_raw = params.get("camera", [""])[0].strip()
        if not root or not frame_id or camera_raw == "":
            self.send_error(HTTPStatus.BAD_REQUEST, "Missing parameters")
            return

        try:
            camera_index = int(camera_raw)
            dataset = _get_dataset(root)
            frame = dataset.get_frame(dataset.frame_ids.index(frame_id))
        except (ValueError, WildtrackError):
            self.send_error(HTTPStatus.BAD_REQUEST, "Invalid image parameters")
            return

        image_path = frame.image_paths.get(camera_index)
        if image_path is None or not image_path.exists():
            self.send_error(HTTPStatus.NOT_FOUND, "Image not found")
            return

        content_type = mimetypes.guess_type(image_path.name)[0] or "application/octet-stream"
        self._serve_file(image_path, content_type)

    def _handle_video_image(self, query_string: str) -> None:
        params = urllib.parse.parse_qs(query_string)
        root = params.get("root", [""])[0].strip()
        camera_raw = params.get("camera", [""])[0].strip()
        index_raw = params.get("index", [""])[0].strip()
        if not root or camera_raw == "" or index_raw == "":
            self.send_error(HTTPStatus.BAD_REQUEST, "Missing parameters")
            return

        try:
            root_path = Path(root).expanduser().resolve()
            camera_index = int(camera_raw)
            frame_index = int(index_raw)
            image_path = _video_frame_path(root_path, frame_index, camera_index)
            if not image_path.exists():
                _extract_video_frames(root_path, frame_index)
        except (ValueError, OSError):
            self.send_error(HTTPStatus.BAD_REQUEST, "Invalid image parameters")
            return

        image_path = _video_frame_path(root_path, frame_index, camera_index)
        if not image_path.exists():
            self.send_error(HTTPStatus.NOT_FOUND, "Image not found")
            return

        self._serve_file(image_path, "image/jpeg")

    def _serve_file(self, path: Path, content_type: str) -> None:
        data = path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _send_json(self, payload: dict, status: HTTPStatus = HTTPStatus.OK) -> None:
        data = _json_bytes(payload)
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def run_server(host: str = HOST, port: int = PORT) -> None:
    ReIDRequestHandler.pipeline.cleanup_session_files()
    server = ThreadingHTTPServer((host, port), ReIDRequestHandler)
    previous_sigterm = signal.getsignal(signal.SIGTERM)

    def _stop_server(signum, frame) -> None:
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _stop_server)
    print(f"Re-ID web GUI: http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        signal.signal(signal.SIGTERM, previous_sigterm)
        ReIDRequestHandler.pipeline.cleanup_session_files()
        server.server_close()


def _video_paths(root: Path) -> Dict[int, Path]:
    paths: Dict[int, Path] = {}
    for path in root.glob("cam*.mp4"):
        digits = "".join(ch for ch in path.stem if ch.isdigit())
        if not digits:
            continue
        camera_index = int(digits) - 1
        if camera_index >= 0:
            paths[camera_index] = path
    if not paths:
        raise ValueError("В корне датасета не найдены видеофайлы `cam1.mp4 ... cam7.mp4`.")
    return dict(sorted(paths.items()))


def _load_video_metadata(root: Path) -> dict:
    import cv2

    videos = []
    frame_counts = []
    fps_values = []
    for camera_index, path in _video_paths(root).items():
        capture = cv2.VideoCapture(str(path))
        try:
            if not capture.isOpened():
                raise ValueError(f"Не удалось открыть видео {path.name}.")
            frames_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = float(capture.get(cv2.CAP_PROP_FPS) or 0)
            width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        finally:
            capture.release()
        frame_counts.append(frames_count)
        fps_values.append(fps)
        videos.append(
            {
                "index": camera_index,
                "name": f"C{camera_index + 1}",
                "file": path.name,
                "frames_count": frames_count,
                "fps": fps,
                "width": width,
                "height": height,
            }
        )

    return {
        "root": str(root),
        "frames_count": min(frame_counts),
        "fps": fps_values[0] if fps_values else 0,
        "cameras": videos,
    }


def _read_outputs_summary(output_dir: Path, run_id: str | None = None) -> dict:
    processing_runs = _processing_runs(output_dir)
    selected_run_id = run_id or (processing_runs[0]["run_id"] if processing_runs else "legacy")
    run_dir = _resolve_output_run_dir(output_dir, selected_run_id)
    if run_dir == output_dir:
        selected_run_id = "legacy"
    elif run_dir.parent.name == "runs":
        selected_run_id = run_dir.name
    detections = _read_json_list(run_dir / "detections" / "detections.json")
    matches = _read_json_list(run_dir / "matches" / "matches.json")
    metrics_rows = _read_csv_rows(run_dir / "metrics" / "metrics.csv")
    summary = _read_json_object(run_dir / "metrics" / "summary.json")

    evaluation = _read_json_object(run_dir / "metrics" / "evaluation.json")
    calibration = _read_json_list(run_dir / "metrics" / "calibration.json")
    run_metadata = _read_json_object(run_dir / "run.json")
    pair_records = _match_pair_records(matches, run_dir, run_metadata)
    charts = _run_charts(matches, metrics_rows)
    comparison = _comparison_rows(output_dir, processing_runs)
    training_runs = _training_runs()
    report_path = _write_testing_report(run_dir, run_metadata, summary, evaluation, calibration, charts, comparison, training_runs)

    file_counts = {
        "crops": _count_files(run_dir / "crops", "*.jpg"),
        "embeddings": _count_files(run_dir / "embeddings", "*.npy"),
        "match_pairs": _count_files(run_dir / "match_pairs", "*.jpg"),
        "true_positive_pairs": _count_files(run_dir / "match_pairs" / "true_positive", "*.jpg", recursive=True),
        "false_positive_pairs": _count_files(run_dir / "match_pairs" / "false_positive", "*.jpg", recursive=True),
        "visualizations": _count_files(run_dir / "visualizations", "*.jpg"),
        "logs": _count_files(run_dir / "logs", "*.log"),
    }
    output_files = {
        "run": _file_info(run_dir / "run.json"),
        "detections": _file_info(run_dir / "detections" / "detections.json"),
        "matches": _file_info(run_dir / "matches" / "matches.json"),
        "metrics": _file_info(run_dir / "metrics" / "metrics.csv"),
        "summary": _file_info(run_dir / "metrics" / "summary.json"),
        "evaluation": _file_info(run_dir / "metrics" / "evaluation.json"),
        "calibration": _file_info(run_dir / "metrics" / "calibration.json"),
        "testing_report": _file_info(report_path),
        "log": _file_info(run_dir / "logs" / "processing.log"),
    }

    cameras = sorted({item.get("camera_id") for item in detections if item.get("camera_id")})
    frame_ids = sorted({str(item.get("frame_id")) for item in detections if item.get("frame_id") is not None})
    tracks = {f"{item.get('camera_id')}:{item.get('track_id')}" for item in detections if item.get("track_id") is not None}

    return {
        "output_dir": str(run_dir),
        "root_output_dir": str(output_dir),
        "selected_run_id": selected_run_id,
        "processing_runs": processing_runs,
        "comparison": comparison,
        "training_runs": training_runs,
        "records": {
            "detections": len(detections),
            "matches": sum(1 for item in matches if item.get("is_match")),
            "match_records": len(matches),
            "metrics_rows": len(metrics_rows),
            "unique_tracks": len(tracks),
            "frames": len(frame_ids),
            "cameras": len(cameras),
        },
        "file_counts": file_counts,
        "files": output_files,
        "summary": summary,
        "evaluation": evaluation,
        "calibration": calibration,
        "charts": charts,
        "report": {"path": str(report_path), "url": "/api/report?" + urllib.parse.urlencode({"run_id": selected_run_id})},
        "run_metadata": run_metadata,
        "match_pair_runs": _match_pair_runs(run_dir),
        "pair_stats": _pair_stats(pair_records, matches),
        "match_pairs": pair_records,
        "recent_detections": detections[-120:],
        "recent_matches": matches[-120:],
        "recent_metrics": metrics_rows[-120:],
        "cameras": cameras,
        "frame_ids": frame_ids[-20:],
    }


def _read_json_list(path: Path) -> list:
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if isinstance(data, list) else []


def _read_json_object(path: Path) -> dict:
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


def _read_csv_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _resolve_output_run_dir(output_dir: Path, run_id: str | None) -> Path:
    if run_id and run_id != "legacy":
        candidate = output_dir / "runs" / _safe_file_token(run_id)
        if candidate.exists():
            return candidate
    runs = _processing_runs(output_dir)
    if runs:
        return Path(runs[0]["path"])
    return output_dir


def _processing_runs(output_dir: Path) -> list[dict]:
    runs_dir = output_dir / "runs"
    runs: list[dict] = []
    if runs_dir.exists():
        for run_path in runs_dir.iterdir():
            if not run_path.is_dir():
                continue
            meta = _read_json_object(run_path / "run.json")
            stat = run_path.stat()
            run_id = meta.get("run_id") or run_path.name
            evaluation = _read_json_object(run_path / "metrics" / "evaluation.json")
            summary = _read_json_object(run_path / "metrics" / "summary.json")
            file_counts = {
                "detections": _count_files(run_path / "detections", "*.json"),
                "pairs": _count_files(run_path / "match_pairs", "*.jpg"),
                "crops": _count_files(run_path / "crops", "*.jpg"),
            }
            runs.append(
                {
                    **meta,
                    "run_id": run_id,
                    "path": str(run_path),
                    "created_at": int(meta.get("created_at") or stat.st_mtime),
                    "evaluation": evaluation,
                    "summary": summary,
                    "file_counts": file_counts,
                }
            )
    legacy_has_data = any(
        (output_dir / rel).exists()
        for rel in ("detections/detections.json", "matches/matches.json", "metrics/summary.json")
    )
    if legacy_has_data:
        runs.append(
            {
                "run_id": "legacy",
                "created_at": 0,
                "reason": "legacy-flat-outputs",
                "search_params": {},
                "path": str(output_dir),
                "evaluation": _read_json_object(output_dir / "metrics" / "evaluation.json"),
                "summary": _read_json_object(output_dir / "metrics" / "summary.json"),
                "file_counts": {
                    "detections": _count_files(output_dir / "detections", "*.json"),
                    "pairs": _count_files(output_dir / "match_pairs", "*.jpg"),
                    "crops": _count_files(output_dir / "crops", "*.jpg"),
                },
            }
        )
    return sorted(runs, key=lambda item: (int(item.get("created_at") or 0), item.get("run_id") or ""), reverse=True)


def _comparison_rows(output_dir: Path, runs: list[dict]) -> list[dict]:
    rows = []
    for run in runs:
        run_path = Path(run.get("path") or output_dir)
        evaluation = run.get("evaluation") or _read_json_object(run_path / "metrics" / "evaluation.json")
        summary = run.get("summary") or _read_json_object(run_path / "metrics" / "summary.json")
        params = run.get("search_params") or {}
        rows.append(
            {
                "run_id": run.get("run_id"),
                "created_at": run.get("created_at"),
                "model": Path(params.get("model_path") or params.get("model_name") or "-").name,
                "metric": params.get("metric"),
                "threshold": params.get("similarity_threshold"),
                "top_k": params.get("top_k"),
                "Precision": evaluation.get("Precision"),
                "Recall": evaluation.get("Recall"),
                "F1-score": evaluation.get("F1-score"),
                "Rank-1": evaluation.get("Rank-1"),
                "Rank-5": evaluation.get("Rank-5"),
                "avg_processing_time": evaluation.get("avg_processing_time", summary.get("avg_processing_time")),
                "pairs": (run.get("file_counts") or {}).get("pairs"),
            }
        )
    return rows


def _run_charts(matches: list[dict], metrics_rows: list[dict]) -> dict:
    similarities = []
    distances = []
    status_counts = {"match": 0, "candidate": 0, "true": 0, "false": 0, "unknown": 0}
    camera_pairs: dict[str, int] = {}
    for match in matches:
        best = match.get("best_match") or {}
        try:
            similarities.append(float(best.get("similarity")))
        except (TypeError, ValueError):
            pass
        try:
            distances.append(float(best.get("distance")))
        except (TypeError, ValueError):
            pass
        is_match = bool(match.get("is_match"))
        status_counts["match" if is_match else "candidate"] += 1
        query_person = match.get("query_person_id")
        best_person = best.get("person_id")
        if query_person is None or best_person is None:
            status_counts["unknown"] += 1
        elif query_person == best_person:
            status_counts["true"] += 1
        else:
            status_counts["false"] += 1
        pair_key = f"{match.get('query_camera_id') or '-'}→{best.get('camera_id') or '-'}"
        camera_pairs[pair_key] = camera_pairs.get(pair_key, 0) + 1
    processing_times = []
    for row in metrics_rows:
        try:
            processing_times.append(float(row.get("processing_time")))
        except (TypeError, ValueError):
            pass
    return {
        "similarity_histogram": _histogram(similarities, 10, 0.0, 1.0),
        "distance_histogram": _histogram(distances, 10),
        "processing_time_histogram": _histogram(processing_times, 8),
        "status_counts": status_counts,
        "camera_pairs": [{"label": key, "value": value} for key, value in sorted(camera_pairs.items())],
        "stats": {
            "similarity": _series_stats(similarities),
            "distance": _series_stats(distances),
            "processing_time": _series_stats(processing_times),
        },
    }


def _series_stats(values: list[float]) -> dict:
    values = sorted(value for value in values if value == value and math.isfinite(value))
    if not values:
        return {"count": 0}
    count = len(values)
    mean = sum(values) / count
    variance = sum((value - mean) ** 2 for value in values) / count

    def percentile(percent: float) -> float:
        if count == 1:
            return values[0]
        position = (count - 1) * percent
        lower = int(math.floor(position))
        upper = int(math.ceil(position))
        if lower == upper:
            return values[lower]
        weight = position - lower
        return values[lower] * (1 - weight) + values[upper] * weight

    return {
        "count": count,
        "mean": mean,
        "std": math.sqrt(variance),
        "min": values[0],
        "p25": percentile(0.25),
        "median": percentile(0.50),
        "p75": percentile(0.75),
        "max": values[-1],
    }


def _histogram(values: list[float], bins: int, minimum: float | None = None, maximum: float | None = None) -> list[dict]:
    values = [value for value in values if value == value]
    if not values:
        return []
    low = min(values) if minimum is None else minimum
    high = max(values) if maximum is None else maximum
    if high <= low:
        high = low + 1.0
    step = (high - low) / bins
    counts = [0 for _ in range(bins)]
    for value in values:
        index = int((value - low) / step)
        index = max(0, min(bins - 1, index))
        counts[index] += 1
    return [
        {
            "from": low + step * index,
            "to": low + step * (index + 1),
            "count": count,
        }
        for index, count in enumerate(counts)
    ]


def _write_testing_report(
    run_dir: Path,
    run_metadata: dict,
    summary: dict,
    evaluation: dict,
    calibration: list[dict],
    charts: dict,
    comparison: list[dict],
    training_runs: list[dict],
) -> Path:
    metrics_dir = run_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    report_path = metrics_dir / "testing_report.html"

    def esc(value) -> str:
        return html.escape(str(value if value is not None else "-"))

    def pct(value) -> str:
        try:
            return f"{float(value) * 100:.1f}%"
        except (TypeError, ValueError):
            return "-"

    def num(value, digits: int = 3) -> str:
        try:
            return f"{float(value):.{digits}f}"
        except (TypeError, ValueError):
            return "-"

    def dt(value) -> str:
        try:
            return time.strftime("%d.%m.%Y %H:%M:%S", time.localtime(int(value)))
        except (TypeError, ValueError):
            return "-"

    figure_counter = 0

    def next_figure_caption(title: str) -> str:
        nonlocal figure_counter
        figure_counter += 1
        return f"Рисунок {figure_counter} — {title}"

    def histogram_svg(title: str, bins: list[dict], width: int = 680, height: int = 220) -> str:
        if not bins:
            return f"<p>Нет данных для графика «{esc(title)}».</p>"
        max_count = max(1, *[int(bin_item.get("count") or 0) for bin_item in bins])
        plot_height = height - 44
        bar_gap = 4
        bar_width = max(4, (width - 40 - bar_gap * (len(bins) - 1)) / len(bins))
        bars = []
        labels = []
        for index, bin_item in enumerate(bins):
            count = int(bin_item.get("count") or 0)
            bar_height = max(1, count / max_count * plot_height)
            x = 20 + index * (bar_width + bar_gap)
            y = 18 + plot_height - bar_height
            bars.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_width:.1f}" height="{bar_height:.1f}" rx="2"><title>{esc(num(bin_item.get("from"), 2))}-{esc(num(bin_item.get("to"), 2))}: {count}</title></rect>')
            if index in {0, len(bins) - 1}:
                labels.append(f'<text x="{x:.1f}" y="{height - 8}" font-size="10">{esc(num(bin_item.get("from"), 2))}</text>')
        caption = next_figure_caption(title)
        return (
            f'<figure>'
            f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{esc(title)}">'
            f'<style>rect{{fill:#2f6fdd}} text{{font-family:Arial,sans-serif;fill:#444}}</style>'
            f'<line x1="20" y1="{height - 26}" x2="{width - 12}" y2="{height - 26}" stroke="#777" stroke-width="1"/>'
            f'{"".join(bars)}{"".join(labels)}'
            f'</svg><figcaption>{esc(caption)}</figcaption></figure>'
        )

    def count_svg(title: str, rows) -> str:
        items = rows if isinstance(rows, list) else [{"label": key, "value": value} for key, value in (rows or {}).items()]
        if not items:
            return f"<p>Нет данных для графика «{esc(title)}».</p>"
        max_value = max(1, *[int(item.get("value") or 0) for item in items])
        body = []
        for item in items[:16]:
            value = int(item.get("value") or 0)
            width = value / max_value * 100
            body.append(
                f'<div class="bar-row"><span>{esc(item.get("label"))}</span>'
                f'<b style="width:{width:.1f}%"></b><strong>{value}</strong></div>'
            )
        caption = next_figure_caption(title)
        return f'<figure><div class="bar-chart">{"".join(body)}</div><figcaption>{esc(caption)}</figcaption></figure>'

    params = run_metadata.get("search_params") or {}
    comparison_rows = "".join(
        "<tr>"
        f"<td>{esc(row.get('run_id'))}</td>"
        f"<td>{esc(row.get('model'))}</td>"
        f"<td>{esc(row.get('threshold'))}</td>"
        f"<td>{esc(row.get('top_k'))}</td>"
        f"<td>{pct(row.get('Precision'))}</td>"
        f"<td>{pct(row.get('Recall'))}</td>"
        f"<td>{pct(row.get('F1-score'))}</td>"
        f"<td>{pct(row.get('Rank-1'))}</td>"
        "</tr>"
        for row in comparison
    )
    calibration_rows = "".join(
        "<tr>"
        f"<td>{esc(row.get('similarity_threshold'))}</td>"
        f"<td>{pct(row.get('Precision'))}</td>"
        f"<td>{pct(row.get('Recall'))}</td>"
        f"<td>{pct(row.get('F1-score'))}</td>"
        f"<td>{pct(row.get('Rank-1'))}</td>"
        f"<td>{pct(row.get('Rank-5'))}</td>"
        "</tr>"
        for row in calibration
    )
    stats = charts.get("stats") or {}
    stats_rows = "".join(
        "<tr>"
        f"<td>{esc(label)}</td>"
        f"<td>{esc(item.get('count'))}</td>"
        f"<td>{num(item.get('mean'), 4)}</td>"
        f"<td>{num(item.get('std'), 4)}</td>"
        f"<td>{num(item.get('min'), 4)}</td>"
        f"<td>{num(item.get('p25'), 4)}</td>"
        f"<td>{num(item.get('median'), 4)}</td>"
        f"<td>{num(item.get('p75'), 4)}</td>"
        f"<td>{num(item.get('max'), 4)}</td>"
        "</tr>"
        for label, item in (
            ("Similarity", stats.get("similarity") or {}),
            ("Distance", stats.get("distance") or {}),
            ("Processing time", stats.get("processing_time") or {}),
        )
    )
    training_rows = "".join(
        "<tr>"
        f"<td>{esc(dt(run.get('started_at')))}</td>"
        f"<td>{esc(run.get('mode'))}</td>"
        f"<td>{esc(run.get('model_name'))}</td>"
        f"<td>{esc(run.get('max_epoch'))}</td>"
        f"<td>{esc(run.get('batch_size'))}</td>"
        f"<td>{num(run.get('best_loss'), 4)}</td>"
        f"<td>{num(run.get('last_loss'), 4)}</td>"
        f"<td>{esc(run.get('status'))}</td>"
        "</tr>"
        for run in training_runs[:10]
    )
    html_text = f"""<!doctype html>
<html lang="ru">
<head>
  <meta charset="utf-8">
  <title>Отчет о тестировании Re-ID</title>
  <style>
    @page {{ size: A4; margin: 20mm 15mm 20mm 30mm; }}
    body {{ font-family: "Times New Roman", serif; font-size: 14pt; line-height: 1.5; color: #111; }}
    h1 {{ text-align: center; font-size: 18pt; text-transform: uppercase; margin: 24mm 0 12mm; }}
    h2 {{ font-size: 16pt; margin: 12mm 0 4mm; }}
    h3 {{ font-size: 14pt; margin: 8mm 0 3mm; }}
    table {{ width: 100%; border-collapse: collapse; margin: 4mm 0 8mm; font-size: 12pt; }}
    th, td {{ border: 1px solid #111; padding: 2mm; vertical-align: top; }}
    th {{ font-weight: bold; text-align: center; }}
    figure {{ margin: 7mm 0; page-break-inside: avoid; }}
    figcaption {{ text-align: center; font-size: 12pt; margin-bottom: 2mm; }}
    svg {{ width: 100%; height: auto; border: 1px solid #bbb; }}
    .caption {{ text-align: center; font-size: 12pt; margin: 2mm 0 4mm; }}
    .bar-chart {{ display: grid; gap: 2mm; font-family: Arial, sans-serif; font-size: 10pt; }}
    .bar-row {{ display: grid; grid-template-columns: 34mm 1fr 12mm; gap: 2mm; align-items: center; }}
    .bar-row b {{ display: block; height: 5mm; background: #2f6fdd; }}
    .muted {{ color: #555; }}
  </style>
</head>
<body>
  <h1>Отчет о тестировании алгоритма повторной идентификации людей</h1>
  <p class="caption">Сформировано: {esc(dt(time.time()))}</p>
  <h2>1 Общие сведения</h2>
  <table>
    <caption class="caption">Таблица 1 — Параметры запуска тестирования</caption>
    <tr><th>Параметр</th><th>Значение</th></tr>
    <tr><td>Идентификатор запуска</td><td>{esc(run_metadata.get("run_id"))}</td></tr>
    <tr><td>Дата и время запуска</td><td>{esc(dt(run_metadata.get("created_at")))}</td></tr>
    <tr><td>Режим эмбеддингов</td><td>{esc(params.get("embedding_mode"))}</td></tr>
    <tr><td>Модель</td><td>{esc(params.get("model_path") or params.get("model_name"))}</td></tr>
    <tr><td>Метрика расстояния</td><td>{esc(params.get("metric"))}</td></tr>
    <tr><td>Порог similarity</td><td>{esc(params.get("similarity_threshold"))}</td></tr>
    <tr><td>Порог distance</td><td>{esc(params.get("distance_threshold"))}</td></tr>
    <tr><td>top_k</td><td>{esc(params.get("top_k"))}</td></tr>
  </table>

  <h2>2 Результаты оценки качества</h2>
  <table>
    <caption class="caption">Таблица 2 — Основные метрики выбранного запуска</caption>
    <tr><th>TP</th><th>FP</th><th>FN</th><th>Precision</th><th>Recall</th><th>F1-score</th><th>Rank-1</th><th>Rank-5</th><th>Среднее время</th></tr>
    <tr>
      <td>{esc(evaluation.get("TP"))}</td><td>{esc(evaluation.get("FP"))}</td><td>{esc(evaluation.get("FN"))}</td>
      <td>{pct(evaluation.get("Precision"))}</td><td>{pct(evaluation.get("Recall"))}</td><td>{pct(evaluation.get("F1-score"))}</td>
      <td>{pct(evaluation.get("Rank-1"))}</td><td>{pct(evaluation.get("Rank-5"))}</td><td>{num(evaluation.get("avg_processing_time", summary.get("avg_processing_time")), 4)} с</td>
    </tr>
  </table>

  <h2>3 Графический анализ</h2>
  <table>
    <caption class="caption">Таблица 3 — Статистические характеристики распределений</caption>
    <tr><th>Показатель</th><th>N</th><th>Среднее</th><th>Ст. отклонение</th><th>Мин.</th><th>Q1</th><th>Медиана</th><th>Q3</th><th>Макс.</th></tr>
    {stats_rows}
  </table>
  {histogram_svg("Гистограмма значений similarity", charts.get("similarity_histogram") or [])}
  {histogram_svg("Гистограмма значений distance", charts.get("distance_histogram") or [])}
  {histogram_svg("Гистограмма времени обработки", charts.get("processing_time_histogram") or [])}
  {count_svg("Распределение статусов пар", charts.get("status_counts") or {})}
  {count_svg("Распределение сопоставлений по парам камер", charts.get("camera_pairs") or [])}

  <h2>4 Метрики обучения модели</h2>
  <table>
    <caption class="caption">Таблица 4 — Параметры и метрики последних запусков обучения</caption>
    <tr><th>Дата запуска</th><th>Режим</th><th>Модель</th><th>Эпох</th><th>Batch</th><th>Лучший loss</th><th>Последний loss</th><th>Статус</th></tr>
    {training_rows or '<tr><td colspan="8">Обучение не запускалось или метрики отсутствуют</td></tr>'}
  </table>

  <h2>5 Калибровка порога</h2>
  <table>
    <caption class="caption">Таблица 5 — Сравнение качества при разных порогах similarity</caption>
    <tr><th>Порог</th><th>Precision</th><th>Recall</th><th>F1-score</th><th>Rank-1</th><th>Rank-5</th></tr>
    {calibration_rows or '<tr><td colspan="6">Калибровка не выполнялась</td></tr>'}
  </table>

  <h2>6 Сравнение запусков</h2>
  <table>
    <caption class="caption">Таблица 6 — Сводное сравнение запусков</caption>
    <tr><th>Run</th><th>Модель</th><th>Порог</th><th>top_k</th><th>Precision</th><th>Recall</th><th>F1-score</th><th>Rank-1</th></tr>
    {comparison_rows or '<tr><td colspan="8">Нет сохраненных запусков для сравнения</td></tr>'}
  </table>
</body>
</html>
"""
    report_path.write_text(html_text, encoding="utf-8")
    return report_path


def _count_files(path: Path, pattern: str, recursive: bool = False) -> int:
    if not path.exists():
        return 0
    iterator = path.rglob(pattern) if recursive else path.glob(pattern)
    return len([item for item in iterator if item.is_file()])


def _file_info(path: Path) -> dict:
    if not path.exists():
        return {"exists": False, "path": str(path), "size": 0, "modified": None}
    stat = path.stat()
    return {
        "exists": True,
        "path": str(path),
        "size": stat.st_size,
        "modified": int(stat.st_mtime),
    }


def _match_pair_records(matches: list[dict], output_dir: Path, run_metadata: dict | None = None) -> list[dict]:
    records = []
    runs = {item["run_id"]: item for item in _match_pair_runs(output_dir)}
    default_run_meta = run_metadata or {}
    for match in matches:
        path = match.get("match_pair_path")
        if not path:
            continue
        pair_path = Path(path)
        if not pair_path.is_absolute():
            pair_path = ROOT_DIR / pair_path
        if not pair_path.exists():
            continue
        run_id = match.get("pair_run_id") or (pair_path.parent.name if pair_path.parent != output_dir / "match_pairs" else "legacy")
        run_meta = match.get("pair_run") or runs.get(run_id) or default_run_meta
        search_params = match.get("search_params") or run_meta.get("search_params") or {}
        best = match.get("best_match") or {}
        stat = pair_path.stat()
        query_person_id = match.get("query_person_id")
        matched_person_id = best.get("person_id")
        has_ground_truth = query_person_id is not None and matched_person_id is not None
        is_correct = (query_person_id == matched_person_id) if has_ground_truth else None
        records.append(
            {
                "query_camera_id": match.get("query_camera_id"),
                "query_frame_id": match.get("query_frame_id"),
                "query_track_id": match.get("query_track_id"),
                "query_global_id": match.get("query_global_id"),
                "query_person_id": match.get("query_person_id"),
                "matched_camera_id": best.get("camera_id"),
                "matched_frame_id": best.get("frame_id"),
                "matched_track_id": best.get("track_id"),
                "matched_global_id": best.get("global_id"),
                "matched_person_id": best.get("person_id"),
                "distance": best.get("distance"),
                "similarity": best.get("similarity"),
                "is_match": match.get("is_match"),
                "kind": "match" if match.get("is_match") else "candidate",
                "query_frame_url": _frame_image_url(run_meta, match.get("query_frame_id"), match.get("query_camera_id")),
                "matched_frame_url": _frame_image_url(run_meta, best.get("frame_id"), best.get("camera_id")),
                "pair_run_id": run_id,
                "pair_run": run_meta,
                "search_params": search_params,
                "has_ground_truth": has_ground_truth,
                "is_correct": is_correct,
                "gt_status": "true" if is_correct is True else "false" if is_correct is False else "unknown",
                "created_at": int(stat.st_mtime),
                "path": str(path),
                "url": "/api/match-pair?"
                + urllib.parse.urlencode({"path": str(path), "v": str(int(stat.st_mtime))}),
            }
        )
    return sorted(
        records,
        key=lambda item: (
            _frame_sort_value(item.get("query_frame_id")),
            str(item.get("query_camera_id") or ""),
            _safe_numeric(item.get("query_track_id")) or -1,
            _frame_sort_value(item.get("matched_frame_id")),
            str(item.get("matched_camera_id") or ""),
            _safe_numeric(item.get("matched_track_id")) or -1,
            str(item.get("path") or ""),
        ),
    )


def _pair_stats(pair_records: list[dict], matches: list[dict]) -> dict:
    return {
        "saved_pairs": len(pair_records),
        "match_records": len(matches),
        "accepted": sum(1 for item in pair_records if item.get("kind") == "match"),
        "candidates": sum(1 for item in pair_records if item.get("kind") == "candidate"),
        "gt_true": sum(1 for item in pair_records if item.get("gt_status") == "true"),
        "gt_false": sum(1 for item in pair_records if item.get("gt_status") == "false"),
        "gt_unknown": sum(1 for item in pair_records if item.get("gt_status") == "unknown"),
        "with_ground_truth": sum(1 for item in pair_records if item.get("has_ground_truth")),
    }


def _frame_image_url(run_meta: dict, frame_id, camera_id) -> str:
    if frame_id is None or camera_id is None:
        return ""
    camera_index = _camera_index_from_id(camera_id)
    if camera_index is None:
        return ""
    context = run_meta.get("run_context") or {}
    root = run_meta.get("dataset_root") or context.get("dataset_root")
    if not root:
        default_root = ROOT_DIR / "Wildtrack"
        root = str(default_root) if default_root.exists() else ""
    if not root:
        return ""

    frame_text = str(frame_id)
    source = run_meta.get("source") or context.get("source")
    if source == "video" or frame_text.startswith("video_"):
        index = _safe_numeric(frame_text)
        if index is None:
            return ""
        return "/video-image?" + urllib.parse.urlencode(
            {"root": str(root), "camera": str(camera_index), "index": str(index)}
        )
    return "/image?" + urllib.parse.urlencode(
        {"root": str(root), "camera": str(camera_index), "frame_id": frame_text}
    )


def _camera_index_from_id(camera_id) -> int | None:
    text = str(camera_id or "")
    match = re.search(r"(\d+)", text)
    if not match:
        return None
    index = int(match.group(1)) - 1
    return index if index >= 0 else None


def _frame_sort_value(frame_id) -> int:
    value = _safe_numeric(frame_id)
    return value if value is not None else 0


def _safe_numeric(value) -> int | None:
    parts = re.findall(r"\d+", str(value or ""))
    if not parts:
        return None
    return int(parts[-1])


def _match_pair_runs(output_dir: Path) -> list[dict]:
    runs = []
    match_pairs_dir = output_dir / "match_pairs"
    if not match_pairs_dir.exists():
        return runs
    root_meta_path = match_pairs_dir / "metadata.json"
    if root_meta_path.exists():
        meta = _read_json_object(root_meta_path)
        run_id = meta.get("run_id") or output_dir.name
        runs.append(
            {
                **meta,
                "run_id": run_id,
                "path": str(match_pairs_dir),
                "pairs_count": _count_files(match_pairs_dir, "*.jpg"),
            }
        )
    for metadata_path in match_pairs_dir.glob("*/metadata.json"):
        meta = _read_json_object(metadata_path)
        run_id = meta.get("run_id") or metadata_path.parent.name
        jpg_count = _count_files(metadata_path.parent, "*.jpg")
        runs.append(
            {
                **meta,
                "run_id": run_id,
                "path": str(metadata_path.parent),
                "pairs_count": jpg_count,
            }
        )
    legacy_count = len([item for item in match_pairs_dir.glob("*.jpg") if item.is_file()])
    if legacy_count and not root_meta_path.exists():
        runs.append(
            {
                "run_id": "legacy",
                "created_at": 0,
                "reason": "legacy-flat-match-pairs",
                "search_params": {},
                "path": str(match_pairs_dir),
                "pairs_count": legacy_count,
            }
        )
    return sorted(runs, key=lambda item: (int(item.get("created_at") or 0), item.get("run_id") or ""), reverse=True)


def _start_reid_job(kind: str, command: list[str], weights_path: str | None = None) -> dict:
    global _REID_JOB
    current = _read_reid_job_status()
    if current.get("running"):
        raise RuntimeError("Уже выполняется задача обучения или сборки dataset.")
    log_dir = ROOT_DIR / "runs" / "reid_jobs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{kind}_{int(time.time())}.log"
    handle = log_path.open("w", encoding="utf-8")
    env = dict(os.environ)
    env["PYTHONWARNINGS"] = "ignore:Cython evaluation .* is unavailable:UserWarning"
    env["PYTHONUNBUFFERED"] = "1"
    process = subprocess.Popen(
        command,
        cwd=str(ROOT_DIR),
        stdout=handle,
        stderr=subprocess.STDOUT,
        text=True,
        env=env,
    )
    handle.close()
    _REID_JOB = {
        "running": True,
        "kind": kind,
        "status": "running",
        "started_at": int(time.time()),
        "finished_at": None,
        "command": command,
        "log_path": str(log_path),
        "returncode": None,
        "weights_path": weights_path,
        "training_params": _training_params_from_command(command, weights_path),
        "pid": process.pid,
        "process": process,
    }
    _write_training_sidecar(_REID_JOB)
    return _read_reid_job_status()


def _read_reid_job_status() -> dict:
    job = dict(_REID_JOB)
    process = job.pop("process", None)
    if process is not None:
        returncode = process.poll()
        if returncode is not None:
            _REID_JOB["running"] = False
            _REID_JOB["status"] = "finished" if returncode == 0 else "failed"
            _REID_JOB["finished_at"] = _REID_JOB.get("finished_at") or int(time.time())
            _REID_JOB["returncode"] = returncode
            job.update(_REID_JOB)
            job.pop("process", None)
        else:
            job["running"] = True
            job["status"] = "running"
    log_path = job.get("log_path")
    job["log_tail"] = _read_log_tail(Path(log_path), max_lines=80) if log_path else []
    job["dataset_meta"] = _read_reid_dataset_meta(job)
    job["training_metrics"] = _training_metrics_from_log(Path(log_path)) if log_path else {}
    job["training_params"] = job.get("training_params") or _training_params_from_command(job.get("command") or [], job.get("weights_path"))
    job["progress"] = _estimate_reid_job_progress(job)
    if log_path:
        _write_training_sidecar(job)
    return job


def _read_log_tail(path: Path, max_lines: int = 80) -> list[str]:
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return lines[-max_lines:]


def _training_params_from_command(command: list[str], weights_path: str | None = None) -> dict:
    def option(name: str, default=None):
        flag = f"--{name}"
        if flag not in command:
            return default
        index = command.index(flag)
        return command[index + 1] if index + 1 < len(command) else default

    mode = "siamese" if "train-siamese" in command else option("loss", "triplet" if "train-reid" in command else None)
    return {
        "mode": mode,
        "data_root": option("reid_data_dir"),
        "save_dir": option("train_save_dir"),
        "weights_path": weights_path or option("trained_weights"),
        "model_name": option("reid_model_name"),
        "max_epoch": _safe_number(option("max_epoch"), int),
        "batch_size": _safe_number(option("batch_size"), int),
        "lr": _safe_number(option("lr"), float),
        "workers": _safe_number(option("workers"), int),
        "pairs_per_epoch": _safe_number(option("pairs_per_epoch"), int),
        "gpu": "--gpu" in command,
    }


def _safe_number(value, caster):
    try:
        return caster(value)
    except (TypeError, ValueError):
        return None


def _training_metrics_from_log(path: Path) -> dict:
    if not path.exists():
        return {}
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    points = []
    rank_rows = []
    for line in lines:
        epoch_match = re.search(r"Epoch:\s*(\d+)/(\d+)(?:\s+step=(\d+)/(\d+))?.*?loss[=:]\s*([0-9.]+)", line)
        if epoch_match:
            points.append(
                {
                    "epoch": int(epoch_match.group(1)),
                    "max_epoch": int(epoch_match.group(2)),
                    "step": int(epoch_match.group(3) or 0),
                    "max_step": int(epoch_match.group(4) or 0),
                    "loss": float(epoch_match.group(5)),
                }
            )
            continue
        rank_match = re.search(r"Rank-(\d+)\s*:\s*([0-9.]+)%", line)
        if rank_match:
            rank_rows.append({"rank": int(rank_match.group(1)), "value": float(rank_match.group(2)) / 100.0})
    losses = [point["loss"] for point in points]
    return {
        "points": points[-300:],
        "loss_stats": _series_stats(losses),
        "last_loss": losses[-1] if losses else None,
        "best_loss": min(losses) if losses else None,
        "rank_rows": rank_rows[-20:],
    }


def _write_training_sidecar(job: dict) -> None:
    log_path = job.get("log_path")
    if not log_path:
        return
    path = Path(log_path).with_suffix(".json")
    params = job.get("training_params") or _training_params_from_command(job.get("command") or [], job.get("weights_path"))
    metrics = job.get("training_metrics") or _training_metrics_from_log(Path(log_path))
    payload = {
        "kind": job.get("kind"),
        "status": job.get("status"),
        "running": job.get("running"),
        "started_at": job.get("started_at"),
        "finished_at": job.get("finished_at"),
        "returncode": job.get("returncode"),
        "command": job.get("command") or [],
        "log_path": log_path,
        "params": params,
        "metrics": metrics,
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _training_runs() -> list[dict]:
    log_dir = ROOT_DIR / "runs" / "reid_jobs"
    runs = []
    if not log_dir.exists():
        return runs
    seen_logs = set()
    for sidecar in sorted(log_dir.glob("*.json"), key=lambda item: item.stat().st_mtime, reverse=True):
        data = _read_json_object(sidecar)
        log_path = data.get("log_path")
        if log_path:
            seen_logs.add(str(Path(log_path)))
        params = data.get("params") or {}
        metrics = data.get("metrics") or {}
        loss_stats = metrics.get("loss_stats") or {}
        runs.append(
            {
                "kind": data.get("kind"),
                "status": data.get("status"),
                "started_at": data.get("started_at"),
                "finished_at": data.get("finished_at"),
                "returncode": data.get("returncode"),
                "mode": params.get("mode"),
                "model_name": params.get("model_name"),
                "weights_path": params.get("weights_path"),
                "data_root": params.get("data_root"),
                "max_epoch": params.get("max_epoch"),
                "batch_size": params.get("batch_size"),
                "lr": params.get("lr"),
                "pairs_per_epoch": params.get("pairs_per_epoch"),
                "best_loss": metrics.get("best_loss"),
                "last_loss": metrics.get("last_loss"),
                "loss_std": loss_stats.get("std"),
                "loss_mean": loss_stats.get("mean"),
                "points": metrics.get("points") or [],
                "log_path": data.get("log_path"),
            }
        )
    for log_path in sorted(log_dir.glob("*.log"), key=lambda item: item.stat().st_mtime, reverse=True):
        if str(log_path) in seen_logs:
            continue
        metrics = _training_metrics_from_log(log_path)
        loss_stats = metrics.get("loss_stats") or {}
        mode = "siamese" if any("Siamese" in line for line in _read_log_tail(log_path, max_lines=20)) else None
        runs.append(
            {
                "kind": "train" if log_path.name.startswith("train") else "build-dataset",
                "status": "finished",
                "started_at": int(log_path.stat().st_mtime),
                "finished_at": int(log_path.stat().st_mtime),
                "returncode": None,
                "mode": mode,
                "model_name": None,
                "weights_path": None,
                "data_root": None,
                "max_epoch": metrics.get("points", [{}])[-1].get("max_epoch") if metrics.get("points") else None,
                "batch_size": None,
                "lr": None,
                "pairs_per_epoch": None,
                "best_loss": metrics.get("best_loss"),
                "last_loss": metrics.get("last_loss"),
                "loss_std": loss_stats.get("std"),
                "loss_mean": loss_stats.get("mean"),
                "points": metrics.get("points") or [],
                "log_path": str(log_path),
            }
        )
    return runs


def _estimate_reid_job_progress(job: dict) -> dict:
    lines = job.get("log_tail") or []
    text = "\n".join(lines)
    if job.get("kind") == "build-dataset":
        return {"label": "Сбор crop dataset", "percent": 100 if not job.get("running") else 35}
    epoch = None
    max_epoch = None
    for line in lines:
        if "Epoch:" in line and "/" in line:
            parts = line.split("Epoch:", 1)[1].split()[0].split("/")
            if len(parts) == 2:
                try:
                    epoch, max_epoch = int(parts[0]), int(parts[1])
                except ValueError:
                    pass
    if epoch is not None and max_epoch:
        return {"label": f"Epoch {epoch}/{max_epoch}", "percent": int(epoch / max_epoch * 100)}
    if "Start training" in text:
        return {"label": "Идет первый batch / эпоха", "percent": 10}
    if "Loading train" in text:
        return {"label": "Загрузка crop dataset", "percent": 5}
    if not job.get("running") and job.get("returncode") == 0:
        return {"label": "Готово", "percent": 100}
    if not job.get("running") and job.get("returncode") not in {None, 0}:
        return {"label": "Ошибка", "percent": 100}
    return {"label": "Ожидание", "percent": 0}


def _read_reid_dataset_meta(job: dict) -> dict:
    command = job.get("command") or []
    data_dir = _command_arg(command, "--reid_data_dir") or _command_arg(command, "--data_root")
    if not data_dir:
        return {}
    meta_path = (ROOT_DIR / data_dir / "dataset_meta.json").resolve() if not Path(data_dir).is_absolute() else Path(data_dir) / "dataset_meta.json"
    if not meta_path.exists():
        return {}
    try:
        data = json.loads(meta_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _command_arg(command: list[str], name: str) -> str | None:
    try:
        index = command.index(name)
    except ValueError:
        return None
    if index + 1 >= len(command):
        return None
    return command[index + 1]


def _safe_file_token(value) -> str:
    text = str(value or "unknown")
    safe = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in text)
    return safe.strip("_") or "unknown"


def _video_frame_path(root: Path, frame_index: int, camera_index: int) -> Path:
    root_key = str(root).replace("/", "_").replace(":", "_").strip("_")
    return VIDEO_FRAME_DIR / root_key / f"{frame_index:09d}" / f"C{camera_index + 1}.jpg"


def _video_annotations(root: Path, frame_index: int) -> list:
    annotation_id = f"{frame_index:08d}"
    try:
        dataset = _get_dataset(str(root))
        if annotation_id not in dataset.frame_ids:
            return []
        return dataset.get_frame(dataset.frame_ids.index(annotation_id)).annotations
    except Exception:
        return []


def _extract_video_frames(root: Path, frame_index: int) -> Dict[int, Path]:
    import cv2

    image_paths: Dict[int, Path] = {}
    for camera_index, video_path in _video_paths(root).items():
        output_path = _video_frame_path(root, frame_index, camera_index)
        if output_path.exists():
            image_paths[camera_index] = output_path
            continue

        output_path.parent.mkdir(parents=True, exist_ok=True)
        capture = cv2.VideoCapture(str(video_path))
        try:
            if not capture.isOpened():
                raise ValueError(f"Не удалось открыть видео {video_path.name}.")
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ok, frame = capture.read()
            if not ok or frame is None:
                raise ValueError(f"Не удалось прочитать кадр {frame_index} из {video_path.name}.")
            cv2.imwrite(str(output_path), frame)
        finally:
            capture.release()
        image_paths[camera_index] = output_path
    return image_paths
