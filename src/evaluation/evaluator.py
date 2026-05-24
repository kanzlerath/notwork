from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path


class ReIDEvaluator:
    def __init__(self, outputs_dir: str | Path = "outputs"):
        self.outputs_dir = Path(outputs_dir)

    def evaluate(self) -> dict:
        return self.evaluate_with_threshold(None, save=True)

    def evaluate_with_threshold(self, similarity_threshold: float | None = None, save: bool = False) -> dict:
        detections = self._read_json_list(self.outputs_dir / "detections" / "detections.json")
        matches = self._read_json_list(self.outputs_dir / "matches" / "matches.json")
        metrics_rows = self._read_csv_rows(self.outputs_dir / "metrics" / "metrics.csv")
        detection_index = self._build_detection_index(detections)

        tp = fp = fn = 0
        rank1_hits = 0
        rank5_hits = 0
        evaluable_queries = 0
        true_positives = []
        false_positives = []
        false_negatives = []

        for match in matches:
            query_identity = self._identity(match)
            if query_identity is None:
                continue
            possible_positive = self._has_cross_camera_positive(match, detection_index, query_identity)
            if not possible_positive:
                continue
            evaluable_queries += 1

            best = match.get("best_match") or {}
            best_identity = self._identity(best)
            predicted_positive = self._predicted_positive(match, similarity_threshold)
            best_correct = best_identity is not None and best_identity == query_identity

            if predicted_positive and best_correct:
                tp += 1
                true_positives.append(match)
            elif predicted_positive and not best_correct:
                fp += 1
                false_positives.append(match)
            elif not predicted_positive:
                fn += 1
                false_negatives.append(match)

            top_k = match.get("top_k") or []
            if top_k:
                first_identity = self._identity(top_k[0])
                if first_identity == query_identity:
                    rank1_hits += 1
                if any(self._identity(item) == query_identity for item in top_k[:5]):
                    rank5_hits += 1

        precision = self._safe_div(tp, tp + fp)
        recall = self._safe_div(tp, tp + fn)
        f1_score = self._safe_div(2 * precision * recall, precision + recall)
        avg_processing_time = self._avg_processing_time(metrics_rows)
        result = {
            "TP": tp,
            "FP": fp,
            "FN": fn,
            "Precision": precision,
            "Recall": recall,
            "F1-score": f1_score,
            "Rank-1": self._safe_div(rank1_hits, evaluable_queries),
            "Rank-5": self._safe_div(rank5_hits, evaluable_queries),
            "avg_processing_time": avg_processing_time,
            "evaluable_queries": evaluable_queries,
            "matches_count": len(matches),
            "detections_count": len(detections),
            "similarity_threshold": similarity_threshold,
            "note": "mAP is not calculated; ranking protocol is limited to saved top-k candidates.",
        }
        if save:
            self.save(result, true_positives, false_positives, false_negatives)
        return result

    def calibrate(self, thresholds: list[float]) -> list[dict]:
        rows = [self.evaluate_with_threshold(threshold, save=False) for threshold in thresholds]
        metrics_dir = self.outputs_dir / "metrics"
        metrics_dir.mkdir(parents=True, exist_ok=True)
        (metrics_dir / "calibration.json").write_text(
            json.dumps(rows, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        with (metrics_dir / "calibration.csv").open("w", encoding="utf-8", newline="") as handle:
            fieldnames = list(rows[0].keys()) if rows else ["similarity_threshold"]
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                writer.writerow(row)
        return rows

    def save(
        self,
        result: dict,
        true_positives: list[dict] | None = None,
        false_positives: list[dict] | None = None,
        false_negatives: list[dict] | None = None,
    ) -> None:
        metrics_dir = self.outputs_dir / "metrics"
        metrics_dir.mkdir(parents=True, exist_ok=True)
        (metrics_dir / "evaluation.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        with (metrics_dir / "evaluation.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(result.keys()))
            writer.writeheader()
            writer.writerow(result)
        details = {
            "true_positives": true_positives or [],
            "false_positives": false_positives or [],
            "false_negatives": false_negatives or [],
        }
        (metrics_dir / "evaluation_details.json").write_text(
            json.dumps(details, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        self._write_match_pair_groups(true_positives or [], false_positives or [])

    @staticmethod
    def _predicted_positive(match: dict, similarity_threshold: float | None) -> bool:
        if similarity_threshold is None:
            return bool(match.get("is_match"))
        best = match.get("best_match") or {}
        try:
            return float(best.get("similarity") or 0.0) >= similarity_threshold
        except (TypeError, ValueError):
            return False

    @staticmethod
    def _identity(item: dict):
        person_id = item.get("query_person_id", item.get("person_id"))
        if person_id is not None:
            return f"person:{person_id}"
        global_id = item.get("query_global_id", item.get("global_id"))
        if global_id is not None:
            return f"global:{global_id}"
        position_id = item.get("query_position_id", item.get("position_id"))
        if position_id is not None:
            return f"position:{position_id}"
        return None

    @staticmethod
    def _build_detection_index(detections: list[dict]) -> dict[str, set[str]]:
        index: dict[str, set[str]] = {}
        for detection in detections:
            identity = ReIDEvaluator._identity(detection)
            camera_id = detection.get("camera_id")
            if identity is None or camera_id is None:
                continue
            index.setdefault(identity, set()).add(str(camera_id))
        return index

    @staticmethod
    def _has_cross_camera_positive(match: dict, index: dict[str, set[str]], identity: str) -> bool:
        query_camera = match.get("query_camera_id") or match.get("camera_id")
        cameras = index.get(identity, set())
        return any(camera != query_camera for camera in cameras)

    @staticmethod
    def _read_json_list(path: Path) -> list:
        if not path.exists():
            return []
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []

    @staticmethod
    def _read_csv_rows(path: Path) -> list[dict]:
        if not path.exists():
            return []
        with path.open("r", encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle))

    @staticmethod
    def _safe_div(numerator: float, denominator: float) -> float:
        return float(numerator / denominator) if denominator else 0.0

    @staticmethod
    def _avg_processing_time(rows: list[dict]) -> float:
        values = [float(row.get("processing_time") or 0.0) for row in rows]
        return sum(values) / len(values) if values else 0.0

    def _write_match_pair_groups(self, true_positives: list[dict], false_positives: list[dict]) -> None:
        groups = [
            ("true_positive", true_positives[:20]),
            ("false_positive", false_positives[:20]),
        ]
        for name, matches in groups:
            target_dir = self.outputs_dir / "match_pairs" / name
            target_dir.mkdir(parents=True, exist_ok=True)
            for old_file in target_dir.glob("*.jpg"):
                old_file.unlink()
            for match in matches:
                source = match.get("match_pair_path")
                if not source:
                    continue
                source_path = Path(source)
                if not source_path.is_absolute():
                    source_path = self.outputs_dir.parent / source_path
                if source_path.exists():
                    shutil.copy2(source_path, target_dir / source_path.name)
