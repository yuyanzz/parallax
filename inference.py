import argparse
from collections.abc import Mapping
from pathlib import Path
import re

import numpy as np
from PIL import Image
import torch
from torch.nn.functional import interpolate

from parallax import Parallax


SIDE = 448
MEAN = np.asarray((0.485, 0.456, 0.406), dtype=np.float32)
STD = np.asarray((0.229, 0.224, 0.225), dtype=np.float32)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def load_model(checkpoint, device, variant="base_plus"):
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if isinstance(payload, Mapping) and "weights" in payload:
        payload = payload["weights"]
    model = Parallax(variant=variant)
    model.load_state_dict(payload, strict=True)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    return model.eval().to(device)


def preprocess(image, device):
    w, h = image.size
    rw, rh = (max(1, round(d * SIDE / max(w, h))) for d in (w, h))
    left, top = (SIDE - rw) // 2, (SIDE - rh) // 2
    resized = image.convert("RGB").resize((rw, rh), Image.Resampling.BILINEAR)
    array = (np.asarray(resized, dtype=np.float32) / 255.0 - MEAN) / STD
    x = torch.zeros(1, 3, SIDE, SIDE, dtype=torch.float32)
    valid = torch.zeros(1, 1, SIDE, SIDE, dtype=torch.float32)
    x[:, :, top:top + rh, left:left + rw] = torch.from_numpy(array).permute(2, 0, 1)
    valid[:, :, top:top + rh, left:left + rw] = 1
    return x.to(device), valid.to(device), (left, top, rw, rh)


@torch.inference_mode()
def predict_frame(model, image, state=None, *, frame_only=False):
    x, valid, (left, top, rw, rh) = preprocess(image, next(model.parameters()).device)
    if frame_only:
        logits = model.spatial.extract(x, valid)["mask"]
        state = None
    else:
        output = model(x, valid, state)
        logits, state = output["mask"], output["state"]
    canvas = interpolate(logits.float(), (SIDE, SIDE), mode="bilinear", align_corners=False)
    cropped = canvas[..., top:top + rh, left:left + rw]
    probability = interpolate(
        cropped, (image.height, image.width), mode="bilinear", align_corners=False
    )[0, 0].sigmoid()
    return probability, state


def frame_key(path):
    return tuple(
        (0, int(part)) if part.isdigit() else (1, part.casefold())
        for part in re.split(r"([0-9]+)", path.name)
    ), path.name


def main():
    parser = argparse.ArgumentParser(description="Segment one video from its ordered frames.")
    parser.add_argument("--input", required=True, type=Path, help="Directory of PNG or JPEG frames")
    parser.add_argument("--output", required=True, type=Path, help="Directory for PNG masks")
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--backbone", choices=["base_plus", "small"], default="base_plus")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--frame-only", action="store_true", help="Use the same weights without temporal inference")
    args = parser.parse_args()
    if not args.input.is_dir():
        parser.error(f"Not a directory: {args.input}")
    if args.input.resolve() == args.output.resolve():
        parser.error("Input and output must be different directories")
    paths = sorted(
        (path for path in args.input.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS),
        key=frame_key,
    )
    if not paths:
        parser.error("Input directory contains no PNG or JPEG frames")
    if len({path.stem.casefold() for path in paths}) != len(paths):
        parser.error("Frame stems must be unique for PNG output")
    outputs = [args.output / f"{path.stem}.png" for path in paths]
    if any(path.exists() or path.is_symlink() for path in outputs):
        parser.error("Output masks already exist; choose a fresh directory")
    model = load_model(args.checkpoint, torch.device(args.device), variant=args.backbone)
    args.output.mkdir(parents=True, exist_ok=True)
    state = None
    for path, target in zip(paths, outputs):
        with Image.open(path) as image:
            probability, state = predict_frame(model, image, state, frame_only=args.frame_only)
        mask = (probability >= 0.5).to(torch.uint8).mul_(255).cpu().numpy()
        Image.fromarray(mask).save(target)
    print(f"Wrote {len(outputs)} masks to {args.output}")


if __name__ == "__main__":
    main()
