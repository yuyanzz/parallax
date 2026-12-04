import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from .alignment import Address
from .spatial import Spatial


def pull(state, ids, weights):

    b, n = state.shape[:2]
    off = torch.arange(b, device=ids.device).view(b, 1, 1) * n
    table = state.reshape(b * n, -1).contiguous()
    return F.embedding_bag(
        (off + ids).reshape(b * n, -1),
        table,
        mode="sum",
        per_sample_weights=weights.reshape(b * n, -1),
    ).reshape_as(state)


def reject_reference(x, n):
    return x - (x * n).sum(-1, keepdim=True) * n


def contrast_direction(x):

    return x * torch.rsqrt(x.square().sum(-1, keepdim=True) + 0.0625)


def protected_delta(aligned, q, k, v, alpha, erase, write, n):

    prior = aligned * alpha.unsqueeze(-1)
    q = contrast_direction(reject_reference(q, n))
    k = contrast_direction(reject_reference(k, n))
    read = (prior * q.unsqueeze(-1)).sum(-2)
    old = (prior * reject_reference(k * erase, n).unsqueeze(-1)).sum(-2)
    return read, prior + k.unsqueeze(-1) * (write * v - old).unsqueeze(-2)


class Parallax(nn.Module):
    def __init__(self, variant="base_plus"):
        super().__init__()
        self.spatial = Spatial(variant)
        c = 96
        self.h, self.k, self.v = 4, 8, 24
        h, k, v = self.h, self.k, self.v
        assert h * v == c and h == 4
        self.address = Address(c)

        self.qkv = nn.Linear(32, h * (2 * k + v), bias=False)
        self.gates = nn.Linear(c, h * (k + 2 * v))
        self.decay = nn.Linear(c, h * k)
        scales = torch.tensor([8.0, 16.0, 32.0, 64.0]).repeat_interleave(k)
        nn.init.zeros_(self.decay.weight)
        with torch.no_grad():
            self.decay.bias.copy_(torch.log(torch.expm1(math.log(2) / scales)))

            self.gates.bias.view(h, k + 2 * v)[:, k + v :].fill_(1.0)
        self.output_projection = nn.Conv2d(c, c, 1, bias=False)
        nn.init.zeros_(self.output_projection.weight)

    def train(self, mode=True):
        super().train(mode)
        for layer in self.spatial.modules():
            if isinstance(layer, nn.modules.batchnorm._BatchNorm):
                layer.eval()
        return self

    def encode(self, image, valid):
        cur = self.spatial.extract(image, valid)
        size = cur["value"].shape[-2:]
        cur["valid8"] = (F.interpolate(valid.float(), size, mode="area") > 0.99).float()
        cur["address"] = torch.cat((cur["value"], F.avg_pool2d(cur["skip4"], 2)), 1)
        return cur

    def initial(self, cur):
        b, c, h, w = cur["value"].shape
        return dict(
            matrix=cur["value"].new_zeros(
                (b, h * w, self.h, self.k, self.v), dtype=torch.float32
            ),
            previous_address=torch.zeros_like(cur["address"]),
            previous_valid8=torch.zeros_like(cur["valid8"]),
            frames=torch.zeros(b, device=cur["value"].device, dtype=torch.long),
        )

    def _memory(self, prev, ids, weights, x, dt, valid, background, difference):
        b, n, c = x.shape
        moved = pull(prev, ids, weights)
        h, k, v = self.h, self.k, self.v
        q, key, val = self.qkv(difference).reshape(b, n, h, -1).split([k, k, v], -1)

        wk = self.qkv.weight.view(h, 2 * k + v, 32)[:, k : 2 * k, :].reshape(h * k, 32)
        bg_key = F.linear(background, wk).reshape(b, n, h, k)
        norm = bg_key.norm(dim=-1, keepdim=True)
        nref = torch.where(
            norm > 1e-8, bg_key / norm.clamp_min(1e-8), torch.zeros_like(bg_key)
        )
        erase, write, output = self.gates(x).reshape(b, n, h, -1).split([k, v, v], -1)
        alpha = torch.exp(
            -F.softplus(self.decay(x).reshape(b, n, h, k)) * dt.reshape(b, 1, 1, 1)
        )
        read, nxt = protected_delta(
            moved, q, key, val, alpha, erase.sigmoid(), write.sigmoid(), nref
        )

        reliability = weights.sum(-1, keepdim=True)
        hist = (
            read
            * torch.rsqrt(read.square().mean(-1, keepdim=True) + 1e-4)
            * F.silu(output)
        ).reshape(b, n, c) * reliability
        nxt = nxt * valid.reshape(b, n, 1, 1, 1)
        return hist, nxt

    def step(self, current, state=None, delta_t=None):
        base = current["mask"].float()
        cold = state is None
        if cold:
            state = self.initial(current)
        b, c, h, w = current["value"].shape
        if state["matrix"].shape != (b, h * w, self.h, self.k, self.v):
            raise ValueError("Grid change requires reset")
        valid = current["valid8"]
        active = valid.flatten(1).any(-1)
        if delta_t is None:
            dt = torch.ones(b, device=base.device)
        else:
            dt = delta_t.to(base.device, dtype=torch.float32)
        if dt.shape != (b,):
            raise ValueError("Expected one dt per video")
        with torch.autocast(base.device.type, enabled=False):
            x = current["value"].float().flatten(2).transpose(1, 2)
            training_labels = self.training and torch.is_grad_enabled()
            if cold and not training_labels:
                ids = torch.zeros((b, h * w, 1), device=x.device, dtype=torch.long)
                weights = torch.zeros_like(ids, dtype=x.dtype)
                packs = ()
            else:
                taps, _, _, packs = self.address(
                    current["address"].detach(),
                    state["previous_address"].detach(),
                    valid,
                    state["previous_valid8"],
                    both=training_labels,
                )
                ids, weights = taps
            args = (
                state["matrix"],
                ids,
                weights,
                x,
                dt,
                valid,
                current["ref_bg"].flatten(2).transpose(1, 2),
                current["ref_diff"].flatten(2).transpose(1, 2),
            )
            grad = self.training and torch.is_grad_enabled()
            hist, updated = (
                checkpoint(self._memory, *args, use_reentrant=False)
                if grad
                else self._memory(*args)
            )
            following = dict(
                matrix=torch.where(
                    active.view(b, 1, 1, 1, 1), updated, state["matrix"]
                ),
                previous_address=torch.where(
                    active.view(b, 1, 1, 1),
                    current["address"].detach(),
                    state["previous_address"],
                ),
                previous_valid8=torch.where(
                    active.view(b, 1, 1, 1), valid, state["previous_valid8"]
                ),
                frames=state["frames"] + active.long(),
            )
            corr = self.output_projection(hist.transpose(1, 2).reshape(b, c, h, w))
        mask = base
        if not cold:
            args = (current["value"].float() + corr, current["skip4"], current["valid"])
            candidate = (
                checkpoint(self.spatial.decode_value, *args, use_reentrant=False)
                if grad
                else self.spatial.decode_value(*args)
            )

            mask = torch.where(
                (state["frames"] > 0).view(b, 1, 1, 1) & active.view(b, 1, 1, 1),
                candidate.float(),
                base,
            )
        return dict(mask=mask, spatial_mask=base, state=following, sampling=packs)

    def forward(self, image, valid=None, state=None, delta_t=None):

        if valid is None:
            valid = torch.ones_like(image[:, :1])
        return self.step(self.encode(image, valid), state, delta_t)
