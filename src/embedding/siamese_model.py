from __future__ import annotations

from pathlib import Path

try:
    import torch
    from torch import nn
except Exception:  # pragma: no cover - module remains importable without torch
    torch = None
    nn = None


if nn is not None:

    class SiameseNetwork(nn.Module):
        """Siamese wrapper with one shared backbone for both branches."""

        def __init__(self, backbone: nn.Module):
            super().__init__()
            self.backbone = backbone

        def forward_once(self, x):
            return self.backbone(x)

        def forward(self, x1, x2):
            emb1 = self.forward_once(x1)
            emb2 = self.forward_once(x2)
            return emb1, emb2


    class TorchreidBackbone(nn.Module):
        """OSNet backbone adapter used by the SiameseNetwork shared branch."""

        def __init__(
            self,
            model_name: str = "osnet_x1_0",
            weights_path: str | Path | None = None,
            pretrained: bool = True,
            num_classes: int = 1000,
        ):
            super().__init__()
            try:
                import torchreid
            except Exception as exc:  # pragma: no cover - depends on optional package
                raise RuntimeError(
                    "torchreid is required for embedding_mode='reid'. "
                    "Install requirements.txt or switch to embedding_mode='baseline'."
                ) from exc

            self.model_name = model_name
            checkpoint = None
            if weights_path:
                checkpoint = torch.load(str(weights_path), map_location="cpu")
                state_dict = checkpoint.get("state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
                classifier_weight = state_dict.get("classifier.weight")
                if classifier_weight is not None:
                    num_classes = int(classifier_weight.shape[0])
            self.model = torchreid.models.build_model(
                name=model_name,
                num_classes=num_classes,
                pretrained=pretrained,
            )
            if weights_path:
                state_dict = checkpoint.get("state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
                cleaned = {
                    key.replace("module.", "", 1): value
                    for key, value in state_dict.items()
                }
                self.model.load_state_dict(cleaned, strict=False)

        def forward(self, x):
            return self.model(x)

else:

    class SiameseNetwork:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs):
            raise RuntimeError("PyTorch is required for SiameseNetwork")


    class TorchreidBackbone:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs):
            raise RuntimeError("PyTorch and torchreid are required for TorchreidBackbone")
