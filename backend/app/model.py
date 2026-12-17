"""FerretNet architecture (FerretNet-B / Median-3) and safe checkpoint loader.

Architecture adapted from the official implementation:
https://github.com/xigua7105/FerretNet (src/model/ferretnet.py, src/model/lpd.py)

# TODO: If your Colab export differs from this definition, paste the exact
# FerretNet + LPD layer definition here. The class/state_dict names below match
# the provided weights/best_ferretnet.pth (dim=96, depths=[2, 2], 1 logit).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class MaskMedianValues(nn.Module):
    """Local Pixel Dependency: median of the 3x3 neighbourhood with the centre
    pixel zeroed out. Parameter-free, so it is reconstructed at load time."""

    def __init__(self, kernel_size: int, stride: int | None = None, padding: int | None = None):
        super().__init__()
        self.k = kernel_size
        self.s = stride if stride is not None else 1
        self.p = padding if padding is not None else kernel_size // 2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n, c, h, w = x.shape
        center_idx = (self.k * self.k) // 2
        padded = F.pad(x, (self.p, self.p, self.p, self.p), mode="constant", value=0.0)
        unfolded = F.unfold(padded, kernel_size=(self.k, self.k), stride=self.s)
        unfolded = unfolded.view(n, c, self.k * self.k, -1)
        unfolded[:, :, center_idx, :] = 0.0
        vals = unfolded.median(dim=2).values
        h_out = (h + 2 * self.p - self.k) // self.s + 1
        w_out = (w + 2 * self.p - self.k) // self.s + 1
        return vals.view(n, c, h_out, w_out)


class SeparableConv2d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3,
                 stride: int = 1, padding: int = 0):
        super().__init__()
        self.depth_wise = nn.Conv2d(in_channels, in_channels, kernel_size, stride,
                                    padding=padding, groups=in_channels, bias=False)
        self.point_wise = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.point_wise(self.depth_wise(x))


class DilatedConv2d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride, padding=1,
                               groups=in_channels, dilation=1, bias=False)
        self.conv2 = nn.Conv2d(in_channels, out_channels, 3, stride, padding=2,
                               groups=in_channels, dilation=2, bias=False)
        self.conv3 = nn.Conv2d(out_channels, out_channels, 1, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv3(self.conv1(x) + self.conv2(x))


class DSBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int):
        super().__init__()
        self.layers = nn.Sequential(
            DilatedConv2d(in_channels, out_channels, stride),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            SeparableConv2d(out_channels, out_channels, 3, 1, 1),
            nn.BatchNorm2d(out_channels),
        )
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.layers(x) + self.shortcut(x))


class FerretNet(nn.Module):
    def __init__(self, in_channels: int = 3, num_classes: int = 1, dim: int = 96,
                 depths: tuple[int, ...] = (2, 2), window_size: int = 3):
        super().__init__()
        self.dim = dim
        self.cbr1 = nn.Sequential(
            nn.Conv2d(in_channels, dim // 2, 3, 1, 1, bias=False),
            nn.BatchNorm2d(dim // 2),
            nn.ReLU(inplace=True),
        )
        self.cbr2 = nn.Sequential(
            nn.Conv2d(dim // 2, dim, 3, 2, 1, bias=False),
            nn.BatchNorm2d(dim),
            nn.ReLU(inplace=True),
        )
        self.feature = nn.Sequential()
        for depth in depths:
            blocks = nn.Sequential(
                DSBlock(self.dim, self.dim * 2, stride=2),
                *[DSBlock(self.dim * 2, self.dim * 2, stride=1) for _ in range(depth - 1)],
            )
            self.feature.append(blocks)
            self.dim *= 2
        self.feature.append(nn.Conv2d(self.dim, self.dim, 1, 1, bias=False))
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.logit = nn.Sequential(
            nn.Dropout(0.2, inplace=True),
            nn.Linear(self.dim, num_classes),
        )
        self.lpd = MaskMedianValues(window_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x - self.lpd(x)
        x = self.cbr1(x)
        x = self.cbr2(x)
        x = self.feature(x)
        x = self.avg_pool(x)
        x = torch.flatten(x, 1)
        return self.logit(x)


def _extract_state_dict(checkpoint: object) -> dict:
    if not isinstance(checkpoint, dict):
        raise ValueError("Checkpoint is not a state_dict-like dictionary.")
    for key in ("model_state_dict", "state_dict", "model"):
        if key in checkpoint and isinstance(checkpoint[key], dict):
            state = checkpoint[key]
            break
    else:
        state = checkpoint
    return {k.removeprefix("module."): v for k, v in state.items()}


def get_default_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model(weights_path: str, device: torch.device | str | None = None) -> FerretNet:
    """Build FerretNet and load a checkpoint (wrapped or raw, optionally module.-prefixed)."""
    target_device = get_default_device() if device is None else torch.device(device)
    model = FerretNet()
    checkpoint = torch.load(weights_path, map_location="cpu", weights_only=False)
    state = _extract_state_dict(checkpoint)
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as exc:
        # Keep the POC server alive if a user pastes a slightly different class.
        missing, unexpected = model.load_state_dict(state, strict=False)
        print(f"[model] strict load failed ({exc}); loaded non-strict. "
              f"missing={len(missing)} unexpected={len(unexpected)}")
    model.to(target_device)
    model.eval()
    model.requires_grad_(False)
    return model
