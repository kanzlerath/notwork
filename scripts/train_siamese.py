from __future__ import annotations

import argparse
import os
import random
import re
import sys
import warnings
from collections import defaultdict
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


class SiamesePairDataset:
    def __init__(self, image_dir: str | Path, pairs_per_epoch: int = 4000):
        from PIL import Image
        from torchvision import transforms

        self.Image = Image
        self.transform = transforms.Compose(
            [
                transforms.Resize((256, 128)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )
        self.pairs_per_epoch = max(1, int(pairs_per_epoch))
        self.by_pid: dict[int, list[Path]] = defaultdict(list)
        pattern = re.compile(r"([-\d]+)_c(\d+)")
        for path in sorted(Path(image_dir).glob("*.jpg")):
            match = pattern.search(path.name)
            if not match:
                continue
            pid = int(match.group(1))
            if pid >= 0:
                self.by_pid[pid].append(path)
        self.positive_pids = [pid for pid, items in self.by_pid.items() if len(items) >= 2]
        self.pids = sorted(self.by_pid)
        if len(self.positive_pids) < 1 or len(self.pids) < 2:
            raise ValueError("Need at least two identities and one identity with two crops for Siamese training.")

    def __len__(self) -> int:
        return self.pairs_per_epoch

    def __getitem__(self, index: int):
        positive = index % 2 == 0
        if positive:
            pid = random.choice(self.positive_pids)
            first_path, second_path = random.sample(self.by_pid[pid], 2)
            target = 1.0
        else:
            first_pid, second_pid = random.sample(self.pids, 2)
            first_path = random.choice(self.by_pid[first_pid])
            second_path = random.choice(self.by_pid[second_pid])
            target = -1.0
        return self._load(first_path), self._load(second_path), target

    def _load(self, path: Path):
        image = self.Image.open(path).convert("RGB")
        return self.transform(image)


def train_siamese(
    data_root: str | Path = "data/reid_wildtrack",
    output_weights: str | Path = "tmp/torch/checkpoints/osnet_x1_0_wildtrack_siamese.pt",
    model_name: str = "osnet_x1_0",
    max_epoch: int = 10,
    batch_size: int = 8,
    lr: float = 0.0001,
    pairs_per_epoch: int = 4000,
    use_gpu: bool = False,
) -> Path:
    import torch
    import torchreid
    from torch.utils.data import DataLoader

    data_root = Path(data_root)
    train_dir = data_root / "bounding_box_train"
    if not train_dir.exists():
        raise FileNotFoundError(f"Missing Siamese train crop directory: {train_dir}")

    dataset = SiamesePairDataset(train_dir, pairs_per_epoch=pairs_per_epoch)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    use_gpu = bool(use_gpu and torch.cuda.is_available())
    device = torch.device("cuda" if use_gpu else "cpu")

    model = torchreid.models.build_model(
        name=model_name,
        num_classes=len(dataset.pids),
        loss="triplet",
        pretrained=True,
        use_gpu=use_gpu,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)
    criterion = torch.nn.CosineEmbeddingLoss(margin=0.3)

    if max_epoch <= 0:
        output_weights = Path(output_weights)
        output_weights.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": model.state_dict()}, output_weights)
        return output_weights

    print(
        f"=> Start training (Siamese): ids={len(dataset.pids)} pairs_per_epoch={len(dataset)} "
        f"batch_size={batch_size} device={device}",
        flush=True,
    )
    for epoch in range(1, max_epoch + 1):
        model.train()
        losses = []
        for step, (first, second, target) in enumerate(loader, start=1):
            first = first.to(device)
            second = second.to(device)
            target = target.to(device).float()
            optimizer.zero_grad()
            first_embedding = _embedding(model, first)
            second_embedding = _embedding(model, second)
            loss = criterion(first_embedding, second_embedding, target)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
            if step == 1 or step % 10 == 0 or step == len(loader):
                avg_loss = sum(losses[-10:]) / max(1, len(losses[-10:]))
                print(f"Epoch: {epoch}/{max_epoch} step={step}/{len(loader)} loss={avg_loss:.4f}", flush=True)

    output_weights = Path(output_weights)
    output_weights.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict()}, output_weights)
    return output_weights


def _embedding(model, batch):
    import torch.nn.functional as F

    output = model(batch)
    if isinstance(output, tuple):
        output = output[-1]
    return F.normalize(output, p=2, dim=1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train explicit Siamese OSNet on WILDTRACK crop pairs.")
    parser.add_argument("--data_root", default="data/reid_wildtrack")
    parser.add_argument("--output_weights", default="tmp/torch/checkpoints/osnet_x1_0_wildtrack_siamese.pt")
    parser.add_argument("--model_name", default="osnet_x1_0")
    parser.add_argument("--max_epoch", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=0.0001)
    parser.add_argument("--pairs_per_epoch", type=int, default=4000)
    parser.add_argument("--gpu", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output = train_siamese(
        data_root=args.data_root,
        output_weights=args.output_weights,
        model_name=args.model_name,
        max_epoch=args.max_epoch,
        batch_size=args.batch_size,
        lr=args.lr,
        pairs_per_epoch=args.pairs_per_epoch,
        use_gpu=args.gpu,
    )
    print(f"Saved Siamese weights: {output}", flush=True)


if __name__ == "__main__":
    main()
