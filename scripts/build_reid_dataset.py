from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import cv2

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.preprocessing.image_preprocessor import ImagePreprocessor
from src.video_input.wildtrack_dataset import WildtrackDataset


def build_reid_dataset(
    dataset_path: str | Path,
    output_dir: str | Path,
    train_ratio: float = 0.7,
    frame_step: int = 1,
    min_height: int = 32,
    min_width: int = 16,
    clear: bool = False,
) -> dict:
    dataset = WildtrackDataset(Path(dataset_path))
    output_root = Path(output_dir)
    if clear and output_root.exists():
        shutil.rmtree(output_root)

    train_dir = output_root / "bounding_box_train"
    query_dir = output_root / "query"
    gallery_dir = output_root / "bounding_box_test"
    for directory in (train_dir, query_dir, gallery_dir):
        directory.mkdir(parents=True, exist_ok=True)

    frame_ids = dataset.frame_ids[:: max(1, frame_step)]
    split_index = max(1, min(len(frame_ids) - 1, int(len(frame_ids) * train_ratio)))
    train_frames = set(frame_ids[:split_index])
    test_frames = frame_ids[split_index:]
    preprocessor = ImagePreprocessor()

    stats = {
        "dataset_path": str(Path(dataset_path).resolve()),
        "output_dir": str(output_root.resolve()),
        "train_ratio": train_ratio,
        "frame_step": frame_step,
        "train_frames": len(train_frames),
        "test_frames": len(test_frames),
        "train_images": 0,
        "query_images": 0,
        "gallery_images": 0,
        "skipped_crops": 0,
        "person_ids": set(),
    }

    test_items: list[tuple[Path, str]] = []
    for frame_id in frame_ids:
        frame = dataset.get_frame(dataset.frame_ids.index(frame_id))
        images = {}
        for camera_index, image_path in frame.image_paths.items():
            image = cv2.imread(str(image_path))
            if image is not None:
                images[camera_index] = image

        for annotation in frame.annotations:
            if annotation.person_id is None:
                continue
            stats["person_ids"].add(annotation.person_id)
            for camera_index, box in annotation.camera_boxes.items():
                image = images.get(camera_index)
                if image is None:
                    continue
                crop = preprocessor.crop_bbox(image, [box.xmin, box.ymin, box.xmax, box.ymax])
                if crop is None or crop.shape[0] < min_height or crop.shape[1] < min_width:
                    stats["skipped_crops"] += 1
                    continue
                filename = (
                    f"{annotation.person_id:05d}_c{camera_index + 1}_"
                    f"f{frame_id}_p{annotation.position_id or 0}.jpg"
                )
                if frame_id in train_frames:
                    cv2.imwrite(str(train_dir / filename), crop)
                    stats["train_images"] += 1
                else:
                    test_items.append((gallery_dir / filename, str(query_dir / filename)))
                    cv2.imwrite(str(gallery_dir / filename), crop)
                    stats["gallery_images"] += 1

    query_by_pid_camera: dict[tuple[str, str], Path] = {}
    for gallery_path, query_path_raw in test_items:
        parts = gallery_path.name.split("_")
        key = (parts[0], parts[1])
        if key not in query_by_pid_camera:
            query_by_pid_camera[key] = gallery_path

    for source_path in query_by_pid_camera.values():
        shutil.copy2(source_path, query_dir / source_path.name)
        stats["query_images"] += 1

    stats["person_ids"] = len(stats["person_ids"])
    (output_root / "dataset_meta.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build WILDTRACK Re-ID crop dataset.")
    parser.add_argument("--dataset_path", default="Wildtrack")
    parser.add_argument("--output_dir", default="data/reid_wildtrack")
    parser.add_argument("--train_ratio", type=float, default=0.7)
    parser.add_argument("--frame_step", type=int, default=1)
    parser.add_argument("--min_height", type=int, default=32)
    parser.add_argument("--min_width", type=int, default=16)
    parser.add_argument("--clear", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    stats = build_reid_dataset(
        dataset_path=args.dataset_path,
        output_dir=args.output_dir,
        train_ratio=args.train_ratio,
        frame_step=args.frame_step,
        min_height=args.min_height,
        min_width=args.min_width,
        clear=args.clear,
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
