import torch
from torch import nn
from torch.nn import functional as F
from .hiera.backbone import Hiera


def resize(x, shape):
    return F.interpolate(x, size=shape, mode="bilinear", align_corners=False)


def conv(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.GroupNorm(8, cout), nn.GELU()
    )


VARIANTS = {
    "small": dict(
        embed_dim=96,
        num_heads=1,
        stages=(1, 2, 11, 2),
        global_att_blocks=(7, 10, 13),
        window_pos_embed_bkg_spatial_size=(7, 7),
    ),
    "base_plus": dict(
        embed_dim=112,
        num_heads=2,
        stages=(2, 3, 16, 3),
        global_att_blocks=(12, 16, 20),
        window_pos_embed_bkg_spatial_size=(14, 14),
    ),
}


class HieraEncoder(nn.Module):
    def __init__(self, variant):
        super().__init__()
        self.net = Hiera(
            drop_path_rate=0.1, return_interm_layers=True, **VARIANTS[variant]
        )
        self.feature_channels = tuple(reversed(self.net.channel_list))

    def forward(self, image):
        return self.net(image)


class OneView(nn.Module):
    def __init__(self, channels, conv):
        super().__init__()
        self.mix = conv(2 * channels, channels)

    def forward(self, views):
        if len(views) != 1:
            raise ValueError("Expected a single encoder view")
        return self.mix(torch.cat((views[0], views[0]), dim=1))


class GlobalReference(nn.Module):
    def __init__(self, c, conv):
        super().__init__()
        self.key = nn.Sequential(nn.Conv2d(c, 32, 1, bias=False), nn.GroupNorm(8, 32))
        self.background = nn.Conv2d(c, 1, 1)
        self.refine = nn.Sequential(
            conv(c + 32 + 1 + 1, c), conv(c, c), nn.Conv2d(c, 1, 1)
        )
        nn.init.zeros_(self.refine[-1].weight)
        nn.init.zeros_(self.refine[-1].bias)

    @staticmethod
    def statistics(key, bg_logit, valid):
        from torch.nn import functional as F

        v = F.interpolate(valid.float(), key.shape[-2:], mode="area")
        with torch.autocast(device_type=key.device.type, enabled=False):
            k = key.float()
            support = bg_logit.float().sigmoid() * v
            packed = torch.cat((support, k * support, k.square() * support, v), 1)
            item = packed.sum((-2, -1), keepdim=True)
            mass = item[:, :1].clamp_min(0)
            mean = item[:, 1:33] / mass.clamp_min(1e-4)
            variance = (
                item[:, 33:65] / mass.clamp_min(1e-4) - mean.square()
            ).clamp_min(0.05)
            confidence = mass / (mass + 0.05 * item[:, 65:66].clamp_min(0) + 1e-4)
            difference = ((k - mean) * variance.rsqrt()).clamp(-5, 5) * confidence
        return dict(
            mean=mean, variance=variance, confidence=confidence, difference=difference
        )


class Spatial(nn.Module):
    def __init__(self, variant):
        super().__init__()
        self.encoder = HieraEncoder(variant)
        channels = 96
        self.project = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(width, channels, 1, bias=False),
                    nn.GroupNorm(8, channels),
                    nn.GELU(),
                )
                for width in self.encoder.feature_channels
            ]
        )
        self.scale_fusion = nn.ModuleList([OneView(channels, conv) for _ in range(4)])
        self.deep = conv(channels, channels)
        self.decoder = nn.ModuleList([conv(2 * channels, channels) for _ in range(3)])
        self.heads = nn.ModuleList([nn.Conv2d(channels, 1, 1) for _ in range(4)])
        self.reference = GlobalReference(channels, conv)

    def extract(self, image, valid):
        projected = [p(f) for p, f in zip(self.project, self.encoder(image))]
        features = [
            fusion([level]) for fusion, level in zip(self.scale_fusion, projected)
        ]
        z = self.deep(features[3])
        auxiliary = [self.heads[3](z)]
        for index in (2, 1):
            z = self.decoder[index](
                torch.cat((resize(z, features[index].shape[-2:]), features[index]), 1)
            )
            auxiliary.append(self.heads[index](z))
        return dict(
            value=z,
            skip4=features[0],
            valid=valid,
            **self.decode_detail(z, features[0], valid, expose=True),
            **{f"aux{i}": x for i, x in enumerate(auxiliary)},
        )

    def decode_value(self, value, skip4, valid):
        return self.decode_detail(value, skip4, valid)["mask"]

    def decode_detail(self, value, skip4, valid, expose=False):
        decoded = self.decoder[0](
            torch.cat((resize(value, skip4.shape[-2:]), skip4), 1)
        )
        coarse = self.heads[0](decoded)
        small = resize(coarse, value.shape[-2:])
        ref = self.reference
        key, background = ref.key(value), ref.background(value)
        stats = ref.statistics(key, background, valid)
        support = stats["confidence"].expand(-1, -1, *value.shape[-2:])
        relative = torch.cat((stats["difference"], support), 1).to(value.dtype)
        correction = ref.refine(
            torch.cat((value, relative, small.sigmoid().to(value.dtype)), 1)
        )
        extra = {}
        if expose:
            reference = stats["mean"] * stats["variance"].rsqrt()
            extra = dict(
                ref_bg=reference.expand(-1, -1, *value.shape[-2:]),
                ref_diff=stats["difference"],
            )
        return dict(
            mask=coarse + resize(correction, coarse.shape[-2:]),
            base=coarse,
            background=background,
            correction=correction,
            **extra,
        )
