import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def grid(h, w, dev):
    row = torch.arange(h * w, device=dev)
    return (row % w)[None], (row // w)[None]


def footprint(x, y, h, w):
    a, b = x.floor().long(), y.floor().long()
    dx, dy = x - a, y - b
    indices = []
    weights = []
    for ox, oy, weight in (
        (0, 0, (1 - dx) * (1 - dy)),
        (1, 0, dx * (1 - dy)),
        (0, 1, (1 - dx) * dy),
        (1, 1, dx * dy),
    ):
        i, j = a + ox, b + oy
        indices.append(j.clamp(0, h - 1) * w + i.clamp(0, w - 1))
        weights.append(weight * ((i >= 0) & (i < w) & (j >= 0) & (j < h)))
    return torch.stack(indices, -1), torch.stack(weights, -1)


class Address(nn.Module):
    def __init__(self, c=96, d=24):
        super().__init__()
        self.shallow = nn.Conv2d(c, d, 1, bias=False)
        self.semantic = nn.Conv2d(c, d, 1, bias=False)
        self.log_temp = nn.Parameter(torch.tensor(math.log(26.0)))
        self.null = nn.Sequential(nn.Linear(3, 12), nn.GELU(), nn.Linear(12, 1))
        nn.init.zeros_(self.null[-1].weight)
        nn.init.zeros_(self.null[-1].bias)

    def describe(self, raw):
        f, s = raw.float().chunk(2, 1)
        fine = self.shallow(s + 0.5 * (s - F.avg_pool2d(s, 3, 1, 1)))
        coarse = F.avg_pool2d(self.semantic(f), 4)
        return [
            F.normalize(z.flatten(2).transpose(1, 2), dim=-1) for z in (coarse, fine)
        ]

    def direction(self, q, s, qv, sv, shape, reject):
        h, w = shape
        hc, wc = h // 4, w // 4
        b, n = qv.shape
        x, y = grid(h, w, qv.device)
        cx, cy = grid(hc, wc, qv.device)
        parent = (y // 4 * wc + x // 4).flatten()
        source_coarse = (
            F.max_pool2d(sv.float().reshape(b, 1, h, w), 4).flatten(1).bool()
        )
        temp = self.log_temp.exp().clamp(5, 64)
        logits = torch.bmm(q[0], s[0].transpose(1, 2)) * temp
        logits = logits - ((cx.T - cx).square() + (cy.T - cy).square())[None] * 0.14
        logits = logits.masked_fill(~source_coarse[:, None], -1e4)
        mode = logits.detach().argmax(-1)[:, parent]
        centerx = x + 4 * (mode % wc - x // 4)
        centery = y + 4 * (mode // wc - y // 4)
        offset = torch.arange(-3, 4, device=qv.device)
        oy, ox = torch.meshgrid(offset, offset, indexing="ij")
        xx = centerx[..., None] + ox.flatten()
        yy = centery[..., None] + oy.flatten()
        idx = yy.clamp(0, h - 1) * w + xx.clamp(0, w - 1)
        bi = torch.arange(b, device=qv.device)[:, None, None]
        legal = (xx >= 0) & (xx < w) & (yy >= 0) & (yy < h) & sv[bi, idx]

        def score(qf, sf):
            return (qf[:, :, None] * sf[bi, idx]).sum(-1)

        cos = (
            checkpoint(score, q[1], s[1], use_reentrant=False)
            if torch.is_grad_enabled()
            else score(q[1], s[1])
        )
        sim = cos.masked_fill(~legal, -2.0)
        peaks = sim.topk(2, -1).values
        null = 0.65 * temp + self.null(
            torch.stack(
                (peaks[..., 0], peaks[..., 0] - peaks[..., 1], legal.float().mean(-1)),
                -1,
            )
        ).squeeze(-1)
        fine = (cos * temp - 0.10 * (ox.square() + oy.square()).flatten()).masked_fill(
            ~legal, -1e4
        )
        top, choice = fine.topk(4, -1)
        src = idx.gather(-1, choice)
        accepted = torch.softmax(torch.cat((top, null[..., None]), -1), -1)[
            ..., :4
        ].sum(-1)
        weight = top.softmax(-1) * legal.gather(-1, choice) * qv[..., None]
        if reject:
            weight = weight * accepted[..., None]
        return (
            (src, weight),
            weight.sum(-1).reshape(b, 1, h, w),
            dict(
                coarse=logits,
                fine=fine,
                index=idx,
                null=null,
                parent=parent,
                source_valid=sv,
                query_valid=qv,
            ),
        )

    def forward(self, raw, prev, valid, pvalid, both=False):
        q, s = self.describe(raw), self.describe(prev)
        v, p = valid.flatten(1).bool(), pvalid.flatten(1).bool()
        B, conf, back = self.direction(q, s, v, p, raw.shape[-2:], True)
        if not both:
            return B, None, conf, ()
        U, _, forth = self.direction(s, q, p, v, raw.shape[-2:], False)
        return B, U, conf, (back, forth)


def distribution_loss(pack, flow, reliable, shape, known_null=None):
    h, w = shape
    b, _, _, _ = flow.shape
    x, y = grid(h, w, flow.device)
    target, prob = footprint(x + flow[:, 0].flatten(1), y + flow[:, 1].flatten(1), h, w)
    prob = (
        prob
        * pack["source_valid"][
            torch.arange(b, device=flow.device)[:, None, None], target
        ]
    )
    good = reliable.flatten(1).bool() & pack["query_valid"] & (prob.sum(-1) > 0.999)
    coarse = pack["coarse"].log_softmax(-1)
    ci = (target // w // 4) * (w // 4) + (target % w // 4)
    bi = torch.arange(b, device=flow.device)[:, None, None]
    cc = -(coarse[bi, pack["parent"][None, :, None], ci] * prob).sum(-1)

    fine = torch.cat((pack["fine"], pack["null"][..., None]), -1).log_softmax(-1)
    wanted = (
        (pack["index"][..., None] == target[:, :, None, :]) * prob[:, :, None, :]
    ).sum(-1)

    wanted = wanted * (pack["fine"] > -9999)
    local_ok = good & (wanted.sum(-1) > 0.999)
    mean = lambda val, mask: (val * mask).sum() / mask.sum().clamp_min(1)
    loss = mean(cc, good) + mean(-(fine[..., :-1] * wanted).sum(-1), local_ok)
    if known_null is not None:
        loss = loss + mean(
            -fine[..., -1], known_null.flatten(1).bool() & pack["query_valid"]
        )
    return loss, dict(
        reliable=good.float().mean().detach(),
        covered=(local_ok.float().sum() / good.sum().clamp_min(1)).detach(),
    )
