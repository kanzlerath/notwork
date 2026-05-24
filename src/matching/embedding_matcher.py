from __future__ import annotations

import numpy as np


class EmbeddingMatcher:
    def __init__(
        self,
        distance_threshold: float = 0.7,
        similarity_threshold: float = 0.8,
        top_k: int = 5,
        metric: str = "cosine",
    ):
        if metric not in {"euclidean", "cosine"}:
            raise ValueError("metric must be `euclidean` or `cosine`")
        self.distance_threshold = distance_threshold
        self.similarity_threshold = similarity_threshold
        self.top_k = max(1, int(top_k))
        self.metric = metric

    def euclidean_distance(self, emb1, emb2) -> float:
        first = np.asarray(emb1, dtype="float32")
        second = np.asarray(emb2, dtype="float32")
        return float(np.linalg.norm(first - second))

    def cosine_similarity(self, emb1, emb2) -> float:
        first = np.asarray(emb1, dtype="float32")
        second = np.asarray(emb2, dtype="float32")
        denom = float(np.linalg.norm(first) * np.linalg.norm(second))
        return float(np.dot(first, second) / denom) if denom else 0.0

    def is_match(self, distance: float, similarity: float) -> bool:
        if self.metric == "cosine":
            return similarity >= self.similarity_threshold
        return distance <= self.distance_threshold

    def sort_key(self, candidate: dict) -> float:
        if self.metric == "cosine":
            return -float(candidate["similarity"])
        return float(candidate["distance"])

    def rank_candidates(
        self,
        query_embedding,
        gallery: list[dict],
        query_camera_id: str | None = None,
        top_k: int | None = None,
    ) -> list[dict]:
        candidates = []
        for item in gallery:
            if query_camera_id is not None and item.get("camera_id") == query_camera_id:
                continue
            distance = self.euclidean_distance(query_embedding, item["embedding"])
            similarity = self.cosine_similarity(query_embedding, item["embedding"])
            candidates.append(
                {
                    "camera_id": item.get("camera_id"),
                    "frame_id": item.get("frame_id"),
                    "track_id": item.get("track_id"),
                    "global_id": item.get("global_id"),
                    "person_id": item.get("person_id"),
                    "position_id": item.get("position_id"),
                    "crop_path": item.get("crop_path"),
                    "distance": distance,
                    "similarity": similarity,
                    "is_match": self.is_match(distance, similarity),
                }
            )
        limit = self.top_k if top_k is None else max(1, int(top_k))
        return sorted(candidates, key=self.sort_key)[:limit]

    def match_gallery(
        self,
        query: dict,
        gallery: list[dict],
        top_k: int | None = None,
    ) -> dict:
        candidates = self.rank_candidates(
            query["embedding"],
            gallery,
            query_camera_id=query.get("camera_id"),
            top_k=top_k,
        )
        best = candidates[0] if candidates else None
        return {
            "query_camera_id": query.get("camera_id"),
            "query_frame_id": query.get("frame_id"),
            "query_track_id": query.get("track_id"),
            "query_global_id": query.get("global_id"),
            "query_person_id": query.get("person_id"),
            "query_position_id": query.get("position_id"),
            "query_crop_path": query.get("crop_path"),
            "best_match": best,
            "top_k": candidates,
            "is_match": bool(best and best.get("is_match")),
        }
