import argparse
from pathlib import Path

import torch
from parallax import Parallax
from parallax.data import loader
from parallax.spatial import resize


def tensors(frame, device):
    return [frame[k].unsqueeze(0).to(device) for k in ("image", "target", "valid")]


@torch.inference_mode()
def evaluate(model, frames, device, *, frame_only=False, all_metrics=False):
    model.eval()
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    if all_metrics:
        from parallax.metrics import evaluate_frame_metrics

    state = previous = None
    index = 0
    totals = [0.0, 0.0, 0.0, 0.0]
    count = 0
    for item in frames:
        x, _, valid = tensors(item, device)
        key = item["video"]
        if key != previous:
            state = None
        if frame_only:
            logits = model.spatial.extract(x, valid)["mask"]
            state = None
        else:
            dt = 1 if state is None else item["frame"] - index
            out = model(x, valid, state, x.new_tensor([dt]))
            logits, state = out["mask"], out["state"]
        previous, index = key, item["frame"]
        left, top, w, h = item["box"]
        crop = resize(logits.float(), x.shape[-2:])[
            ..., top : top + h, left : left + w
        ]
        gt = item["native"].to(device)
        prob = resize(crop, gt.shape[-2:])[0, 0].sigmoid()
        if all_metrics:
            vals = evaluate_frame_metrics(prob.cpu().numpy(), gt.cpu().numpy())
            for i, v in enumerate(vals):
                totals[i] += v
        else:
            pred = prob >= 0.5
            denom = int(pred.sum() + gt.sum())
            totals[0] += 2 * int((pred & gt).sum()) / denom if denom else 1.0
        count += 1
    if all_metrics:
        return dict(
            dice=totals[0] / count,
            s_alpha=totals[1] / count,
            e_phi_mn=totals[2] / count,
            f_beta_w=totals[3] / count,
        )
    return totals[0] / count


def spatial_loss(cur, y, valid):
    from parallax.losses import objective

    return objective(dict(cur, aux=[cur[f"aux{i}"] for i in range(3)]), y, valid)[0]


def train_episode(model, clip, independent, teacher, device):
    from parallax.losses import segmentation, focused_bce
    from parallax.correspondence_loss import real_loss, synthetic_loss

    state = prev_gray = prev_valid = None
    last_index = 0
    terms = []
    for frame in clip:
        x, y, valid = tensors(frame, device)
        cur = model.encode(x, valid)
        dt = 1 if state is None else frame["frame"] - last_index
        out = model.step(cur, state, x.new_tensor([dt]))
        gray = teacher.gray_batch(x)[0]
        support = frame["valid"][0].byte()
        loss = segmentation(out["mask"], y, valid) + spatial_loss(cur, y, valid)
        loss = loss + 0.1 * focused_bce(out["mask"], out["spatial_mask"], y, valid)
        if state is not None:
            shape = cur["valid8"].shape[-2:]
            job = teacher.submit(gray, prev_gray, support, prev_valid, shape)
            align, _ = real_loss(out["sampling"], [job], shape, device, 0.65)
            loss = loss + 0.1 * align
        terms.append(loss)
        state, last_index, prev_gray, prev_valid = (
            out["state"],
            frame["frame"],
            gray,
            support,
        )
    ix, iy, iv = tensors(independent, device)
    sx, _, sv = tensors(clip[0], device)
    return (
        torch.stack(terms).mean()
        + spatial_loss(model.encode(ix, iv), iy, iv)
        + 0.05 * synthetic_loss(model, sx, sv)
    )


def main():
    parser = argparse.ArgumentParser(
        description="Train or evaluate a streaming segmentation model."
    )
    parser.add_argument("mode", choices=["train", "val", "test"])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path, default=Path("best.pt"))
    parser.add_argument(
        "--spatial-init",
        type=Path,
        help="Spatial submodule state dict for a new training run",
    )
    parser.add_argument(
        "--encoder-init",
        type=Path,
        help="Official SAM 2.1 checkpoint; load image trunk only",
    )
    parser.add_argument(
        "--backbone", choices=["base_plus", "small"], default="base_plus"
    )
    parser.add_argument("--size", type=int, default=448)
    parser.add_argument(
        "--stretch",
        action="store_true",
        help="Resize directly to square instead of letterboxing",
    )
    parser.add_argument("--clip-length", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument(
        "--frame-only",
        action="store_true",
        help="Evaluate spatial pathway only without temporal memory",
    )
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()

    def split(name):
        return loader(
            args.data, name, args.size, args.clip_length, args.stretch, args.workers
        )

    if args.mode == "train" and (
        args.checkpoint or (args.spatial_init and args.encoder_init) or args.epochs < 1
    ):
        parser.error(
            "Training accepts at most one initialization and requires positive epochs"
        )
    if args.mode != "train" and (
        not args.checkpoint or args.spatial_init or args.encoder_init
    ):
        parser.error("val/test requires --checkpoint and no initialization")
    device = torch.device(args.device)
    model = Parallax(args.backbone)
    if args.mode != "train":
        weights = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(weights.get("weights", weights), strict=True)
        if args.mode == "test":
            res = evaluate(
                model.to(device),
                split(args.mode),
                device,
                frame_only=args.frame_only,
                all_metrics=True,
            )
            print(
                f"test | S_alpha: {100 * res['s_alpha']:.2f}% | "
                f"E_phi^mn: {100 * res['e_phi_mn']:.2f}% | "
                f"F_beta^w: {100 * res['f_beta_w']:.2f}% | "
                f"Dice: {100 * res['dice']:.2f}%"
            )
        else:
            score = evaluate(
                model.to(device), split(args.mode), device, frame_only=args.frame_only
            )
            print(f"val Dice: {100 * score:.2f}%")
        return
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.spatial_init:
        model.spatial.load_state_dict(
            torch.load(args.spatial_init, map_location="cpu", weights_only=True),
            strict=True,
        )
    elif args.encoder_init:
        ck = torch.load(args.encoder_init, map_location="cpu", weights_only=True)
        prefix = "image_encoder.trunk."
        model.spatial.encoder.net.load_state_dict(
            {
                k[len(prefix) :]: v
                for k, v in ck["model"].items()
                if k.startswith(prefix)
            },
            strict=True,
        )
    model.to(device)
    enc, spatial, temporal = [], [], []
    for name, param in model.named_parameters():
        (
            enc
            if name.startswith("spatial.encoder.")
            else spatial
            if name.startswith("spatial.")
            else temporal
        ).append(param)
    opt = torch.optim.AdamW(
        [
            dict(params=enc, lr=5e-6, weight_decay=0.01),
            dict(params=spatial, lr=1e-4, weight_decay=0.01),
            dict(params=temporal, lr=1e-4, weight_decay=1e-4),
        ]
    )
    from parallax.motion import DISMotion

    train, val = split("train"), split("val")
    teacher = DISMotion(
        dict(motion_size=320, motion_workers=1, motion_fb_sigma_input_pixels=2)
    )
    best = -1.0
    try:
        for epoch in range(1, args.epochs + 1):
            model.train()
            for clip, independent in train:
                opt.zero_grad(set_to_none=True)
                train_episode(model, clip, independent, teacher, device).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            score = evaluate(model, val, device)
            print(f"epoch {epoch}: val Dice {score * 100:.2f}%")
            if score > best:
                best = score
                args.output.parent.mkdir(parents=True, exist_ok=True)
                torch.save(model.state_dict(), args.output)
    finally:
        teacher.close()


if __name__ == "__main__":
    main()
