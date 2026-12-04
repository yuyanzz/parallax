import csv
import random
from itertools import groupby
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader


def read_manifest(root, split):
    with (root / f"{split}.csv").open(newline="", encoding="utf-8-sig") as f:
        rows = [
            (r["video"], int(r["frame"]), root / r["image"], root / r["mask"])
            for r in csv.DictReader(f)
        ]
    if not rows or any(not v for v, *_ in rows):
        raise ValueError(f"{split}: empty manifest or video ID")
    rows.sort(key=lambda r: r[:2])
    if len(set(r[:2] for r in rows)) != len(rows):
        raise ValueError(f"{split}: duplicate (video,frame)")
    return rows


def read_frame(row, size, stretch):
    video, index, rgb_path, mask_path = row
    with Image.open(rgb_path) as f:
        rgb = f.convert("RGB")
    with Image.open(mask_path) as f:
        mask = f.convert("L")
    if rgb.size != mask.size:
        raise ValueError(f"Image and mask size differ: {rgb_path}")
    w, h = rgb.size
    rw, rh = (
        (size, size)
        if stretch
        else (max(1, round(size * w / max(w, h))), max(1, round(size * h / max(w, h))))
    )
    left, top = (size - rw) // 2, (size - rh) // 2
    box = (slice(top, top + rh), slice(left, left + rw))
    x = torch.zeros(3, size, size)
    y = torch.zeros(1, size, size)
    valid = torch.zeros_like(y)
    a = (
        np.array(rgb.resize((rw, rh), Image.Resampling.BILINEAR), dtype=np.float32)
        / 255
    )
    a = (a - np.array([0.485, 0.456, 0.406], np.float32)) / np.array(
        [0.229, 0.224, 0.225], np.float32
    )
    x[:, box[0], box[1]] = torch.from_numpy(a).permute(2, 0, 1)
    native = torch.from_numpy(np.array(mask) > 0)
    y[:, box[0], box[1]] = torch.from_numpy(
        np.array(mask.resize((rw, rh), Image.Resampling.NEAREST)) > 0
    )
    valid[:, box[0], box[1]] = 1
    return dict(
        image=x,
        target=y,
        valid=valid,
        native=native,
        box=(left, top, rw, rh),
        video=video,
        frame=index,
    )


class Frames(Dataset):
    def __init__(self, rows, size, stretch):
        self.rows, self.size, self.stretch = rows, size, stretch

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return read_frame(self.rows[i], self.size, self.stretch)


class Clips(Dataset):
    def __init__(self, frames, length):
        self.frames = frames
        self.clips = []
        for _, grp in groupby(enumerate(frames.rows), key=lambda pair: pair[1][0]):
            ids = [i for i, _ in grp]
            self.clips.extend(
                ids[start : start + length] for start in range(0, len(ids), length)
            )

    def __len__(self):
        return len(self.clips)

    def __getitem__(self, i):
        clip = [self.frames[j] for j in self.clips[i]]
        independent = self.frames[random.randrange(len(self.frames))]
        return clip, independent


def loader(root, split, size=448, clip_length=4, stretch=False, workers=0):

    if (
        split not in {"train", "val", "test"}
        or size < 32
        or size % 32
        or clip_length < 1
    ):
        raise ValueError(
            "Expected train/val/test, a positive clip length, and a canvas divisible by 32"
        )
    frames = Frames(read_manifest(Path(root), split), size, stretch)
    dataset = Clips(frames, clip_length) if split == "train" else frames
    return DataLoader(
        dataset, batch_size=None, shuffle=(split == "train"), num_workers=workers
    )
