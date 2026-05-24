from __future__ import annotations


def summarize_processing(rows: list[dict], detections_count: int, embeddings_count: int, matches_count: int) -> dict:
    timings = [float(row.get("processing_time") or 0.0) for row in rows]
    return {
        "frames_or_camera_frames": len({(row.get("frame_id"), row.get("camera_id")) for row in rows}),
        "detections_count": detections_count,
        "embeddings_count": embeddings_count,
        "matches_count": matches_count,
        "avg_processing_time": sum(timings) / len(timings) if timings else 0.0,
        "metrics_note": "Processing statistics only; ground-truth quality metrics are saved by ReIDEvaluator in evaluation.json.",
    }
