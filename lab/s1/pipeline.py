"""Section 1 · the pipeline you optimise.

Contract with the frozen benchmark (lab/s1/bench.py) — keep these names:
    build_model() -> nn.Module
    make_optimizer(model) -> torch.optim.Optimizer
    train_loader() / infer_loader() -> iterable of (x, y)   x: uint8 or float, any layout
    train_one_epoch(model, opt, loader, device) -> list[float]  (per-step losses)
    prepare_for_inference(model, device) -> nn.Module
    infer_step(model, x_on_device) -> logits   (x already moved by the bench)
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
import torchvision

from lab.common import DATA

IMAGE_SIZE = 64
BATCH_SIZE = 64
INFER_BATCH = 256
NUM_WORKERS = 0
MEAN, STD = (0.491, 0.482, 0.447), (0.247, 0.243, 0.262)

_CACHE: dict[tuple[str, int], tuple[torch.Tensor, torch.Tensor]] = {}


def _load_split(split: str) -> tuple[torch.Tensor, torch.Tensor]:
    key = (split, IMAGE_SIZE)
    if key not in _CACHE:
        d = np.load(DATA / "cifar10k.npz")
        raw = d[f"x_{split}"]
        y = torch.from_numpy(d[f"y_{split}"].astype(np.int64))
        x = torch.from_numpy(raw).permute(0, 3, 1, 2).contiguous().float().div_(255.0)
        x = F.interpolate(x, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False)
        mean = torch.tensor(MEAN, dtype=x.dtype).view(1, 3, 1, 1)
        std = torch.tensor(STD, dtype=x.dtype).view(1, 3, 1, 1)
        x.sub_(mean).div_(std)
        _CACHE[key] = (x, y)
    return _CACHE[key]


class ParcelImages(torch.utils.data.Dataset):
    def __init__(self, split: str):
        self.x, self.y = _load_split(split)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]


def build_model() -> torch.nn.Module:
    return torchvision.models.resnet18(num_classes=10)


def make_optimizer(model):
    return torch.optim.SGD(model.parameters(), lr=0.08, momentum=0.9, weight_decay=5e-4)


def train_loader():
    ds = ParcelImages("train")
    sampler = torch.utils.data.BatchSampler(
        torch.utils.data.RandomSampler(ds), batch_size=BATCH_SIZE, drop_last=False
    )
    return torch.utils.data.DataLoader(
        ds, batch_size=None, sampler=sampler, num_workers=NUM_WORKERS, pin_memory=torch.cuda.is_available()
    )


def infer_loader():
    ds = ParcelImages("test")
    sampler = torch.utils.data.BatchSampler(
        torch.utils.data.SequentialSampler(ds), batch_size=INFER_BATCH, drop_last=False
    )
    return torch.utils.data.DataLoader(
        ds, batch_size=None, sampler=sampler, num_workers=NUM_WORKERS, pin_memory=torch.cuda.is_available()
    )


def train_one_epoch(model, opt, loader, device) -> list[float]:
    use_cuda = device.type == "cuda"
    if use_cuda:
        model = model.to(memory_format=torch.channels_last)
    model.train()
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)
    gpu_losses = []
    for x, y in loader:
        if use_cuda:
            x = x.to(device, non_blocking=True, memory_format=torch.channels_last)
            y = y.to(device, non_blocking=True)
        else:
            x, y = x.to(device), y.to(device)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=use_cuda):
            loss = F.cross_entropy(model(x), y)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        gpu_losses.append(loss.detach())
    return torch.stack(gpu_losses).cpu().tolist()


def prepare_for_inference(model, device):
    if device.type == "cuda":
        return model.to(device=device, dtype=torch.float16, memory_format=torch.channels_last).eval()
    return model.to(device).eval()


@torch.no_grad()
def infer_step(model, x):
    if x.is_cuda:
        x = x.to(dtype=torch.float16, memory_format=torch.channels_last)
    return model(x)
