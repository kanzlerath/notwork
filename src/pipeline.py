from __future__ import annotations

import logging
import time
from pathlib import Path

import cv2

from config import (
    DISTANCE_THRESHOLD,
    EMBEDDING_MODE,
    EVALUATION_ENABLED,
    MATCH_METRIC,
    MATCH_PAIRS_LIMIT,
    REID_MODEL_NAME,
    SAVE_CROPS,
    SAVE_EMBEDDINGS,
    SAVE_MATCH_PAIRS,
    SAVE_VISUALIZATIONS,
    SIMILARITY_THRESHOLD,
    TOP_K,
)
from src.detection.person_detector import AnnotationPersonDetector, PersonDetector, attach_annotation_identity
from src.embedding.embedding_extractor import EmbeddingExtractor
from src.matching.embedding_matcher import EmbeddingMatcher
from src.preprocessing.image_preprocessor import ImagePreprocessor
from src.storage.result_writer import ResultWriter
from src.tracking.object_tracker import ObjectTracker
from src.utils.metrics import summarize_processing
from src.video_input.wildtrack_loader import WildtrackLoader
from src.visualization.visualizer import Visualizer


class ReIdentificationPipeline:
    def __init__(
        self,
        dataset_path: str | Path,
        output_dir: str | Path,
        camera_ids: list[str] | None = None,
        detector_model: str = "yolov8n.pt",
        embedding_model: str | None = None,
        embedding_mode: str = EMBEDDING_MODE,
        reid_model_name: str = REID_MODEL_NAME,
        distance_threshold: float = DISTANCE_THRESHOLD,
        similarity_threshold: float = SIMILARITY_THRESHOLD,
        top_k: int = TOP_K,
        match_metric: str = MATCH_METRIC,
        device: str = "cpu",
        detection_source: str = "annotations",
        save_visualizations: bool = True,
        save_match_pairs: bool = SAVE_MATCH_PAIRS,
        evaluation_enabled: bool = EVALUATION_ENABLED,
    ):
        self.loader = WildtrackLoader(dataset_path, camera_ids)
        self.writer = ResultWriter(output_dir)
        self.preprocessor = ImagePreprocessor()
        self.detector = PersonDetector(detector_model) if detection_source == "yolo" else AnnotationPersonDetector()
        self.tracker = ObjectTracker()
        self.extractor = EmbeddingExtractor(embedding_model, device, embedding_mode, reid_model_name)
        self.matcher = EmbeddingMatcher(
            distance_threshold=distance_threshold,
            similarity_threshold=similarity_threshold,
            top_k=top_k,
            metric=match_metric,
        )
        self.visualizer = Visualizer()
        self.detection_source = detection_source
        self.save_visualizations = save_visualizations
        self.save_match_pairs = save_match_pairs
        self.evaluation_enabled = evaluation_enabled
        self.match_pairs_limit = MATCH_PAIRS_LIMIT
        self.output_dir = Path(output_dir)

    def run(self, frame_start: int = 0, frame_end: int | None = None) -> dict:
        self.writer.clear()
        logging.basicConfig(
            filename=self.output_dir / "logs" / "processing.log",
            level=logging.INFO,
            format="%(asctime)s %(levelname)s %(message)s",
            force=True,
        )
        logging.info("Processing started")
        detections_payload = []
        matches_payload = []
        metrics_rows = []
        gallery = []
        detections_count = 0
        embeddings_count = 0
        saved_match_pairs = 0

        for frame_item in self.loader.iter_frames(frame_start, frame_end):
            start_time = time.perf_counter()
            camera_id = frame_item["camera_id"]
            frame_id = frame_item["frame_id"]
            image = self.preprocessor.preprocess_frame(frame_item["image"])

            if self.detection_source == "yolo":
                detections = self.detector.detect(image)
                detections = attach_annotation_identity(detections, frame_item["annotations"], frame_item["camera_index"])
            else:
                detections = self.detector.detect(image, frame_item["annotations"], frame_item["camera_index"])
            detections_count += len(detections)
            logging.info("Frame %s camera %s detections=%s", frame_id, camera_id, len(detections))

            tracked = self.tracker.update(detections, camera_id, frame_id)
            camera_matches = []
            for obj in tracked:
                crop = self.preprocessor.crop_bbox(image, obj["bbox"])
                if crop is None:
                    continue
                crop = self.preprocessor.preprocess_crop(crop)
                embedding = self.extractor.extract(crop)
                embeddings_count += 1

                if SAVE_CROPS:
                    obj["crop_path"] = str(self.writer.save_crop(camera_id, frame_id, obj["track_id"], crop))
                if SAVE_EMBEDDINGS:
                    obj["embedding_path"] = str(
                        self.writer.save_embedding(camera_id, frame_id, obj["track_id"], embedding)
                    )

                object_id = f"{camera_id}_frame_{frame_id}_track_{obj['track_id']}"
                obj["object_id"] = object_id
                obj["embedding"] = embedding
                obj["global_id"] = f"gid-{obj['person_id']}" if obj.get("person_id") is not None else object_id
                detections_payload.append({key: value for key, value in obj.items() if key != "embedding"})

                match_record = self.matcher.match_gallery(obj, gallery)
                if match_record["best_match"] is not None:
                    matches_payload.append(match_record)
                    camera_matches.append(match_record)
                    if (
                        self.save_match_pairs
                        and saved_match_pairs < self.match_pairs_limit
                    ):
                        pair_path = self._save_match_pair(crop, match_record)
                        if pair_path:
                            match_record["match_pair_path"] = str(pair_path)
                            saved_match_pairs += 1

                gallery.append(
                    {
                        "id": object_id,
                        "camera_id": camera_id,
                        "frame_id": frame_id,
                        "track_id": obj["track_id"],
                        "global_id": obj["global_id"],
                        "person_id": obj.get("person_id"),
                        "position_id": obj.get("position_id"),
                        "crop_path": obj.get("crop_path"),
                        "embedding": embedding,
                    }
                )

            processing_time = time.perf_counter() - start_time
            for match in camera_matches or [{"query_track_id": None, "best_match": None, "is_match": False}]:
                best_match = match.get("best_match") or {}
                metrics_rows.append(
                    {
                        "frame_id": frame_id,
                        "camera_id": camera_id,
                        "track_id": match.get("query_track_id"),
                        "matched_track_id": best_match.get("track_id"),
                        "distance": best_match.get("distance"),
                        "similarity": best_match.get("similarity"),
                        "is_match": match.get("is_match"),
                        "processing_time": processing_time,
                    }
                )

            if SAVE_VISUALIZATIONS and self.save_visualizations:
                rendered = self.visualizer.draw(image, tracked, camera_matches)
                self.visualizer.save(rendered, self.output_dir, camera_id, frame_id)

        self.writer.write_json("detections/detections.json", detections_payload)
        self.writer.write_json("matches/matches.json", matches_payload)
        self.writer.write_metrics_rows(metrics_rows)
        positive_matches = sum(1 for match in matches_payload if match.get("is_match"))
        summary = summarize_processing(metrics_rows, detections_count, embeddings_count, positive_matches)
        self.writer.write_json("metrics/summary.json", summary)
        if self.evaluation_enabled:
            from src.evaluation.evaluator import ReIDEvaluator

            ReIDEvaluator(self.output_dir).evaluate()
        logging.info("Processing finished: %s", summary)
        return summary

    def _save_match_pair(self, query_crop, match_record: dict) -> Path | None:
        best = match_record.get("best_match") or {}
        match_crop_path = best.get("crop_path")
        if not match_crop_path:
            return None
        matched_crop = cv2.imread(str(match_crop_path))
        if matched_crop is None:
            return None
        rendered = self.visualizer.draw_match_pair(query_crop, matched_crop, match_record)
        filename = (
            f"match_{self._safe_file_token(match_record.get('query_frame_id'))}_"
            f"{match_record.get('query_camera_id')}_track{int(match_record.get('query_track_id')):03d}_"
            f"{self._safe_file_token(best.get('frame_id'))}_"
            f"{best.get('camera_id')}_track{int(best.get('track_id')):03d}.jpg"
        )
        return self.writer.save_match_pair(filename, rendered)

    @staticmethod
    def _safe_file_token(value) -> str:
        text = str(value or "unknown")
        safe = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in text)
        return safe.strip("_") or "unknown"
