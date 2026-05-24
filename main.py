import os
from pathlib import Path


ROOT = Path(__file__).resolve().parent
for runtime_dir in (ROOT / "tmp" / "matplotlib", ROOT / "tmp" / "ultralytics", ROOT / "tmp" / "torch"):
    runtime_dir.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "tmp" / "matplotlib"))
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "tmp" / "ultralytics"))
os.environ.setdefault("TORCH_HOME", str(ROOT / "tmp" / "torch"))


def _parse_args():
    import argparse

    parser = argparse.ArgumentParser(
        description="WILDTRACK person re-identification pipeline",
    )
    parser.add_argument(
        "command",
        nargs="?",
        default="web",
        choices=["web", "process", "build-reid-dataset", "train-reid", "train-siamese"],
        help=(
            "`web` starts the viewer, `process` runs inference, "
            "`build-reid-dataset` exports crops, `train-reid` fine-tunes OSNet, "
            "`train-siamese` trains OSNet on crop pairs."
        ),
    )
    parser.add_argument("--dataset_path", default="Wildtrack")
    parser.add_argument("--output_dir", default="outputs")
    parser.add_argument("--camera_ids", default="C1,C2,C3,C4,C5,C6,C7")
    parser.add_argument("--frame_start", type=int, default=0)
    parser.add_argument("--frame_end", type=int, default=0)
    parser.add_argument("--detector_model", default="yolov8n.pt")
    parser.add_argument("--embedding_model", default=None)
    parser.add_argument("--embedding_mode", choices=["reid", "baseline"], default="reid")
    parser.add_argument("--reid_model_name", default="osnet_x1_0")
    parser.add_argument("--distance_threshold", type=float, default=0.7)
    parser.add_argument("--similarity_threshold", type=float, default=0.8)
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--match_metric", choices=["cosine", "euclidean"], default="cosine")
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--detection_source",
        choices=["annotations", "yolo"],
        default="annotations",
        help="Use WILDTRACK boxes for reproducible tests or YOLO for model detection.",
    )
    parser.add_argument("--save_visualizations", action="store_true", default=False)
    parser.add_argument("--no_evaluation", action="store_true", default=False)
    parser.add_argument("--reid_data_dir", default="data/reid_wildtrack")
    parser.add_argument("--train_ratio", type=float, default=0.7)
    parser.add_argument("--frame_step", type=int, default=1)
    parser.add_argument("--clear_reid_data", action="store_true", default=False)
    parser.add_argument("--train_save_dir", default="runs/reid_train")
    parser.add_argument("--trained_weights", default="tmp/torch/checkpoints/osnet_x1_0_wildtrack.pt")
    parser.add_argument("--max_epoch", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.0003)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--gpu", action="store_true", default=False)
    parser.add_argument("--loss", choices=["triplet", "softmax"], default="triplet")
    parser.add_argument("--pairs_per_epoch", type=int, default=4000)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if args.command == "web":
        from app.web import run_server

        run_server()
        return

    if args.command == "build-reid-dataset":
        from scripts.build_reid_dataset import build_reid_dataset

        stats = build_reid_dataset(
            dataset_path=args.dataset_path,
            output_dir=args.reid_data_dir,
            train_ratio=args.train_ratio,
            frame_step=args.frame_step,
            clear=args.clear_reid_data,
        )
        print("Re-ID dataset summary:")
        for key, value in stats.items():
            print(f"{key}: {value}")
        return

    if args.command == "train-reid":
        from scripts.train_reid import train_reid

        weights_path = train_reid(
            data_root=args.reid_data_dir,
            save_dir=args.train_save_dir,
            output_weights=args.trained_weights,
            model_name=args.reid_model_name,
            max_epoch=args.max_epoch,
            batch_size=args.batch_size,
            lr=args.lr,
            workers=args.workers,
            use_gpu=args.gpu,
            loss=args.loss,
        )
        print(f"Trained Re-ID weights: {weights_path}")
        return

    if args.command == "train-siamese":
        from scripts.train_siamese import train_siamese

        weights_path = train_siamese(
            data_root=args.reid_data_dir,
            output_weights=args.trained_weights,
            model_name=args.reid_model_name,
            max_epoch=args.max_epoch,
            batch_size=args.batch_size,
            lr=args.lr,
            pairs_per_epoch=args.pairs_per_epoch,
            use_gpu=args.gpu,
        )
        print(f"Trained Siamese Re-ID weights: {weights_path}")
        return

    from src.pipeline import ReIdentificationPipeline

    camera_ids = [item.strip() for item in args.camera_ids.split(",") if item.strip()]
    pipeline = ReIdentificationPipeline(
        dataset_path=args.dataset_path,
        output_dir=args.output_dir,
        camera_ids=camera_ids,
        detector_model=args.detector_model,
        embedding_model=args.embedding_model,
        embedding_mode=args.embedding_mode,
        reid_model_name=args.reid_model_name,
        distance_threshold=args.distance_threshold,
        similarity_threshold=args.similarity_threshold,
        top_k=args.top_k,
        match_metric=args.match_metric,
        device=args.device,
        detection_source=args.detection_source,
        save_visualizations=args.save_visualizations,
        evaluation_enabled=not args.no_evaluation,
    )
    summary = pipeline.run(frame_start=args.frame_start, frame_end=args.frame_end)
    print("Processing summary:")
    for key, value in summary.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
