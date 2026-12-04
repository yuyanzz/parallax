import torch
import torch.nn.functional as F
from .spatial import resize
import math


def segmentation(logits, target, valid):
    logits = resize(logits.float(), target.shape[-2:])
    boundary = (F.avg_pool2d(target, 15, 1, 7) - target).abs()
    weight = (1 + 2 * boundary) * valid
    bce = (
        F.binary_cross_entropy_with_logits(logits, target, reduction="none") * weight
    ).sum((1, 2, 3)) / weight.sum((1, 2, 3)).clamp_min(1)
    p, t = logits.sigmoid() * valid, target * valid
    dice = 1 - (2 * (p * t).sum((1, 2, 3)) + 1) / (
        p.sum((1, 2, 3)) + t.sum((1, 2, 3)) + 1
    )
    return (bce + dice).mean()


def objective(out, target, valid):
    final = segmentation(out["mask"], target, valid)
    base = segmentation(out["base"], target, valid)
    aux = torch.stack([segmentation(z, target, valid) for z in out["aux"]]).mean()
    bg_logits = out["background"].float()

    bg_target = 1 - F.interpolate(target, bg_logits.shape[-2:], mode="area")
    bg_valid = F.interpolate(valid, bg_logits.shape[-2:], mode="area")
    bg = (
        F.binary_cross_entropy_with_logits(bg_logits, bg_target, reduction="none")
        * bg_valid
    ).sum() / bg_valid.sum().clamp_min(1)
    loss = final + 0.5 * base + 0.5 * aux + 0.1 * bg
    return loss, {
        "loss": loss.detach(),
        "segmentation": final.detach(),
        "base": base.detach(),
        "aux": aux.detach(),
        "reference_supervision": bg.detach(),
        "correction_magnitude": out["correction"].detach().float().abs().mean(),
    }


@torch.no_grad()
def focus_pixels(
    spatial_logits, target, valid, points=2048, fractions=(0.30, 0.25, 0.25)
):

    if (
        points < 1
        or len(fractions) != 3
        or any(x < 0 for x in fractions)
        or sum(fractions) >= 1
    ):
        raise ValueError(
            "Positive point budget and nonnegative fractions summing below one required"
        )
    if target.shape != valid.shape or target.ndim != 4 or target.shape[1] != 1:
        raise ValueError("Expected matching Bx1xHxW training target/valid tensors")
    logits = F.interpolate(
        spatial_logits.detach().float(),
        target.shape[-2:],
        mode="bilinear",
        align_corners=False,
    )
    truth = target.detach().float() >= 0.5
    available = valid.detach().float() > 0.5
    flat_valid = available.flatten(1)
    selected = torch.zeros_like(flat_valid)
    probability = logits.sigmoid()
    error = ((probability >= 0.5) != truth).flatten(1) & flat_valid
    smooth = F.avg_pool2d(truth.float(), 5, 1, 2)
    boundary = ((smooth > 0) & (smooth < 1)).flatten(1) & flat_valid
    uncertainty = (4 * probability * (1 - probability)).flatten(1)
    total = min(points, flat_valid.shape[1])

    def choose(allowed, score, limit):
        nonlocal selected
        if limit <= 0:
            return
        candidates = allowed & flat_valid & ~selected
        ranked = score.masked_fill(~candidates, float("-inf"))
        k = min(limit, ranked.shape[1])
        scores, index = ranked.topk(k, dim=1)
        chosen = torch.zeros_like(selected)
        chosen.scatter_(1, index, torch.isfinite(scores))
        selected |= chosen

    choose(error, torch.rand_like(uncertainty), math.floor(total * fractions[0]))
    choose(boundary, torch.rand_like(uncertainty), math.floor(total * fractions[1]))
    choose(
        flat_valid,
        uncertainty + torch.rand_like(uncertainty) * 1e-7,
        math.floor(total * fractions[2]),
    )

    remaining = total - selected.sum(1)
    scores, index = (
        torch.rand_like(uncertainty)
        .masked_fill(~flat_valid | selected, float("-inf"))
        .topk(total, dim=1)
    )
    keep = torch.isfinite(scores) & (
        torch.arange(total, device=target.device)[None] < remaining[:, None]
    )
    extra = torch.zeros_like(selected)
    extra.scatter_(1, index, keep)
    selected |= extra
    return selected.reshape_as(target)


def focused_bce(logits, spatial, target, valid):
    selected = focus_pixels(spatial, target, valid, 1024)
    pixel = F.binary_cross_entropy_with_logits(
        resize(logits.float(), target.shape[-2:]), target, reduction="none"
    )
    return (
        (pixel * selected).flatten(1).sum(1) / selected.flatten(1).sum(1).clamp_min(1)
    ).mean()
