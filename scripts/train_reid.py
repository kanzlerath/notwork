from __future__ import annotations

import argparse
import os
import re
import shutil
import sys
import warnings
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
for _runtime_dir in (ROOT_DIR / "tmp" / "matplotlib", ROOT_DIR / "tmp" / "torch"):
    _runtime_dir.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(ROOT_DIR / "tmp" / "matplotlib"))
os.environ.setdefault("TORCH_HOME", str(ROOT_DIR / "tmp" / "torch"))
os.environ.setdefault("PYTHONWARNINGS", "ignore:Cython evaluation .* is unavailable:UserWarning")
warnings.filterwarnings("ignore", message="Cython evaluation .* is unavailable.*")

from torchreid.reid.data import ImageDataset


def _configure_runtime_dirs() -> None:
    root = Path(__file__).resolve().parents[1]
    for runtime_dir in (root / "tmp" / "matplotlib", root / "tmp" / "torch"):
        runtime_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(root / "tmp" / "matplotlib"))
    os.environ.setdefault("TORCH_HOME", str(root / "tmp" / "torch"))


class WildtrackReIDDataset(ImageDataset):
    dataset_dir = ""

    def __init__(self, root: str = "", **kwargs):
        self.root = Path(root).expanduser().resolve()
        self.data_dir = self.root
        if not (self.data_dir / "bounding_box_train").exists():
            self.data_dir = self.root / "reid_wildtrack"

        self.train_dir = self.data_dir / "bounding_box_train"
        self.query_dir = self.data_dir / "query"
        self.gallery_dir = self.data_dir / "bounding_box_test"
        for path in (self.train_dir, self.query_dir, self.gallery_dir):
            if not path.exists():
                raise FileNotFoundError(f"Missing Re-ID dataset directory: {path}")

        train = self._process_dir(self.train_dir, relabel=True)
        query = self._process_dir(self.query_dir, relabel=False)
        gallery = self._process_dir(self.gallery_dir, relabel=False)
        super().__init__(train, query, gallery, **kwargs)

    @staticmethod
    def _process_dir(directory: Path, relabel: bool) -> list[tuple[str, int, int]]:
        image_paths = sorted(directory.glob("*.jpg"))
        pattern = re.compile(r"([-\d]+)_c(\d+)")
        pids = set()
        parsed = []
        for image_path in image_paths:
            match = pattern.search(image_path.name)
            if not match:
                continue
            pid, camid = map(int, match.groups())
            if pid < 0:
                continue
            pids.add(pid)
            parsed.append((image_path, pid, camid - 1))
        pid2label = {pid: label for label, pid in enumerate(sorted(pids))}
        data = []
        for image_path, pid, camid in parsed:
            data.append((str(image_path), pid2label[pid] if relabel else pid, camid))
        return data


def train_reid(
    data_root: str | Path,
    save_dir: str | Path = "runs/reid_train",
    output_weights: str | Path = "tmp/torch/checkpoints/osnet_x1_0_wildtrack.pt",
    model_name: str = "osnet_x1_0",
    max_epoch: int = 30,
    batch_size: int = 32,
    lr: float = 0.0003,
    workers: int = 2,
    use_gpu: bool = False,
    loss: str = "triplet",
) -> Path:
    _configure_runtime_dirs()
    import torch
    import torchreid

    torchreid.data.register_image_dataset("wildtrack_reid", WildtrackReIDDataset)
    data_root = Path(data_root).expanduser().resolve()
    save_dir = Path(save_dir)
    output_weights = Path(output_weights)
    use_gpu = bool(use_gpu and torch.cuda.is_available())

    datamanager = torchreid.data.ImageDataManager(
        root=str(data_root),
        sources="wildtrack_reid",
        targets="wildtrack_reid",
        height=256,
        width=128,
        batch_size_train=batch_size,
        batch_size_test=batch_size,
        workers=workers,
        transforms=["random_flip", "random_erase"],
        train_sampler="RandomIdentitySampler" if loss == "triplet" else "RandomSampler",
        num_instances=4,
        use_gpu=use_gpu,
    )
    model = torchreid.models.build_model(
        name=model_name,
        num_classes=datamanager.num_train_pids,
        loss="triplet" if loss == "triplet" else "softmax",
        pretrained=True,
        use_gpu=use_gpu,
    )
    if use_gpu:
        model = model.cuda()

    optimizer = torchreid.optim.build_optimizer(model, optim="adam", lr=lr)
    scheduler = torchreid.optim.build_lr_scheduler(
        optimizer,
        lr_scheduler="single_step",
        stepsize=max(1, max_epoch // 2),
        gamma=0.1,
        max_epoch=max_epoch,
    )
    engine_cls = torchreid.engine.ImageTripletEngine if loss == "triplet" else torchreid.engine.ImageSoftmaxEngine
    engine = engine_cls(datamanager, model, optimizer, scheduler=scheduler, use_gpu=use_gpu)
    if max_epoch <= 0:
        output_weights.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": model.state_dict()}, output_weights)
        return output_weights

    engine.run(
        save_dir=str(save_dir),
        max_epoch=max_epoch,
        print_freq=1,
        eval_freq=max(1, max_epoch // 5),
        start_eval=max(0, max_epoch // 3),
        normalize_feature=True,
        ranks=[1, 5, 10],
    )

    checkpoints = sorted(save_dir.glob("**/model.pth.tar-*"), key=lambda path: path.stat().st_mtime)
    if not checkpoints:
        raise FileNotFoundError(f"No torchreid checkpoint was written under {save_dir}")
    output_weights.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(checkpoints[-1], output_weights)
    return output_weights


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train OSNet Re-ID model on WILDTRACK crops.")
    parser.add_argument("--data_root", default="data/reid_wildtrack")
    parser.add_argument("--save_dir", default="runs/reid_train")
    parser.add_argument("--output_weights", default="tmp/torch/checkpoints/osnet_x1_0_wildtrack.pt")
    parser.add_argument("--model_name", default="osnet_x1_0")
    parser.add_argument("--max_epoch", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.0003)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--loss", choices=["triplet", "softmax"], default="triplet")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output = train_reid(
        data_root=args.data_root,
        save_dir=args.save_dir,
        output_weights=args.output_weights,
        model_name=args.model_name,
        max_epoch=args.max_epoch,
        batch_size=args.batch_size,
        lr=args.lr,
        workers=args.workers,
        use_gpu=args.gpu,
        loss=args.loss,
    )
    print(f"Saved trained weights: {output}")


if __name__ == "__main__":
    main()
