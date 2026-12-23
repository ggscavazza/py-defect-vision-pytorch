"""PyTorch CNN defect classifier architecture and ONNX export helper.

This module requires `torch` only when instantiating the neural network or exporting ONNX.
Lightweight preprocessing and deterministic inference live in `defect_pipeline.py` so CI
stays fast even without GPU wheels installed.
"""

from __future__ import annotations

try:
    import torch
    import torch.nn as nn
except ImportError:  # pragma: no cover - optional heavy dependency in CI
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]


DEFECT_CLASSES = ("ok", "scratch", "dent", "crack")


def build_defect_cnn(num_classes: int = len(DEFECT_CLASSES)):
    """Build a compact 2D CNN for surface defect classification (RGB 64x64)."""
    if nn is None:
        raise RuntimeError("PyTorch is not installed. Run: pip install torch")

    return nn.Sequential(
        nn.Conv2d(3, 16, kernel_size=3, padding=1),
        nn.BatchNorm2d(16),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
        nn.Conv2d(16, 32, kernel_size=3, padding=1),
        nn.BatchNorm2d(32),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
        nn.AdaptiveAvgPool2d((1, 1)),
        nn.Flatten(),
        nn.Dropout(p=0.25),
        nn.Linear(32, num_classes),
    )


def export_to_onnx(model, output_path: str = "defect_cnn.onnx") -> str:
    """Export trained CNN to ONNX with dynamic batch axis for edge deployment."""
    if torch is None:
        raise RuntimeError("PyTorch is not installed. Run: pip install torch")

    model.eval()
    dummy = torch.randn(1, 3, 64, 64)
    torch.onnx.export(
        model,
        dummy,
        output_path,
        input_names=["image"],
        output_names=["logits"],
        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
    )
    return output_path
