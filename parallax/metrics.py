"""Frame-level segmentation and saliency metrics used in Parallax evaluation.

Implements structure measure (S_alpha), mean enhanced-alignment measure (E_phi^mn),
and weighted F-measure (F_beta^w) on native-resolution FP32 sigmoid probabilities.
"""

import numpy as np
from scipy.ndimage import convolve1d, distance_transform_edt

EPS = np.finfo(np.float64).eps
_GAUSS = np.exp(-np.arange(-3, 4, dtype=np.float64) ** 2 / 50.0)
_GAUSS /= _GAUSS.sum()


def _object_score(values):
    if values.size == 0:
        return 0.0
    mean = float(values.mean())
    std = float(values.std(ddof=1)) if values.size > 1 else 0.0
    return 2.0 * mean / (mean * mean + 1.0 + std + EPS)


def _region_ssim(pred, gt):
    if pred.size == 0:
        return 0.0
    x, y = pred.mean(), gt.mean()
    if pred.size == 1:
        return float(x == y)
    num = 4.0 * x * y * np.sum((pred - x) * (gt - y)) / (pred.size - 1)
    den = (x * x + y * y) * (np.sum((pred - x) ** 2) + np.sum((gt - y) ** 2)) / (pred.size - 1)
    return num / (den + EPS) if num != 0 else float(den == 0)


def s_measure(prob, gt):
    """Compute structure measure S_alpha (alpha = 0.5)."""
    y = gt.mean()
    if y == 0:
        return float(1.0 - prob.mean())
    if y == 1:
        return float(prob.mean())
    obj = y * _object_score(prob[gt]) + (1.0 - y) * _object_score(1.0 - prob[~gt])
    cy, cx = np.argwhere(gt).mean(axis=0).round().astype(int) + 1
    h, w = gt.shape
    pieces = (
        (slice(0, cy), slice(0, cx)),
        (slice(0, cy), slice(cx, w)),
        (slice(cy, h), slice(0, cx)),
        (slice(cy, h), slice(cx, w)),
    )
    region = sum(prob[z].size * _region_ssim(prob[z], gt[z]) for z in pieces) / gt.size
    return float(max(0.0, 0.5 * obj + 0.5 * region))


def mean_e_measure(prob, gt):
    """Compute mean enhanced-alignment measure E_phi^mn across 256 thresholds."""
    bins = np.minimum(255, np.floor(prob * 255.0).astype(np.int64))
    tp = np.bincount(bins[gt], minlength=256)[::-1].cumsum().astype(np.float64)
    fp = np.bincount(bins[~gt], minlength=256)[::-1].cumsum().astype(np.float64)
    total, fg = gt.size, int(gt.sum())
    pos = tp + fp
    if fg == 0:
        curve = (total - pos) / (total - 1.0 + EPS)
    elif fg == total:
        curve = pos / (total - 1.0 + EPS)
    else:
        fn, tn = fg - tp, total - pos - (fg - tp)
        pm, gm = pos / total, fg / total
        curve = np.zeros(256, dtype=np.float64)
        for count, a, b in (
            (tp, 1.0 - pm, 1.0 - gm),
            (fp, 1.0 - pm, -gm),
            (fn, -pm, 1.0 - gm),
            (tn, -pm, -gm),
        ):
            align = 2.0 * a * b / (a * a + b * b + EPS)
            curve += count * (align + 1.0) ** 2 / 4.0
        curve = curve / (total - 1.0 + EPS)
    return float(curve.mean())


def weighted_f_measure(prob, gt):
    """Compute weighted F-measure F_beta^w (beta = 1)."""
    if not gt.any():
        return 0.0
    dist, nearest = distance_transform_edt(~gt, return_indices=True)
    importance = np.where(gt, 1.0, 2.0 - np.exp(np.log(0.5) / 5.0 * dist))
    error = np.abs(prob - gt)
    propagated = error.copy()
    propagated[~gt] = error[nearest[0][~gt], nearest[1][~gt]]
    smooth = convolve1d(
        convolve1d(propagated, _GAUSS, axis=0, mode="constant"),
        _GAUSS,
        axis=1,
        mode="constant",
    )
    weighted = np.where(gt & (smooth < error), smooth, error) * importance
    tp = gt.sum() - weighted[gt].sum()
    precision = tp / (tp + weighted[~gt].sum() + EPS)
    recall = 1.0 - weighted[gt].mean()
    return float(2.0 * precision * recall / (precision + recall + EPS))


def evaluate_frame_metrics(prob, gt):
    """Return (dice, s_alpha, e_phi_mn, f_beta_w) for one frame."""
    p = np.asarray(prob, dtype=np.float64)
    g = np.asarray(gt, dtype=bool)
    pred = p >= 0.5
    denom = int(pred.sum() + g.sum())
    dice = 2.0 * int((pred & g).sum()) / denom if denom else 1.0
    return (
        float(dice),
        s_measure(p, g),
        mean_e_measure(p, g),
        weighted_f_measure(p, g),
    )
