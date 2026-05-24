from __future__ import annotations

from pathlib import Path


DATASET_PATH = Path("Wildtrack")
OUTPUT_DIR = Path("outputs")

CAMERA_IDS = ["C1", "C2", "C3", "C4", "C5", "C6", "C7"]

DETECTION_CONFIDENCE_THRESHOLD = 0.5
EMBEDDING_MODE = "reid"
REID_MODEL_NAME = "osnet_x1_0"
REID_MODEL_WEIGHTS = Path("tmp/torch/checkpoints/osnet_x1_0_market1501.pt")
REID_MODEL_URL = "https://drive.google.com/uc?id=1vduhq5DpN2q1g4fYEZfPI17MJeh9qyrA"
REID_EMBEDDING_DIM = 512

DISTANCE_THRESHOLD = 0.7
SIMILARITY_THRESHOLD = 0.65
MATCH_METRIC = "cosine"
TOP_K = 5

DEVICE = "cpu"

SAVE_CROPS = True
SAVE_EMBEDDINGS = True
SAVE_VISUALIZATIONS = True
SAVE_MATCH_PAIRS = True
MATCH_PAIRS_LIMIT = 200

EVALUATION_ENABLED = True
