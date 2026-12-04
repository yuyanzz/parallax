import torch
from torch.nn import functional as F
from .alignment import grid, distribution_loss


def confidence_reverse(pair, shape, device):
    h, w = shape
    f = pair.forward[None].to(device)
    b = pair.backward[None].to(device)
    x, y = grid(h, w, device)
    gx = (x.reshape(1, h, w) + f[:, 0] + 0.5) * 2 / w - 1
    gy = (y.reshape(1, h, w) + f[:, 1] + 0.5) * 2 / h - 1
    g = torch.stack((gx, gy), -1)
    back = F.grid_sample(b, g, align_corners=False)
    conf = F.grid_sample(pair.confidence[None].to(device), g, align_corners=False)
    return conf * ((f + back).norm(dim=1, keepdim=True) < 0.5)


def real_loss(packs, jobs, shape, device, threshold):
    b = len(jobs)
    h, w = shape
    flows = torch.zeros(2, b, 2, h, w, device=device)
    conf = torch.zeros(2, b, 1, h, w, device=device)
    for i, job in enumerate(jobs):
        if job is None:
            continue
        label = job.result()
        flows[0, i] = label.backward.to(device)
        flows[1, i] = label.forward.to(device)
        conf[0, i] = label.confidence.to(device)
        conf[1, i] = confidence_reverse(label, shape, device)[0]
    out = [
        distribution_loss(pk, fl, cf > threshold, shape)
        for pk, fl, cf in zip(packs, flows, conf)
    ]
    return 0.5 * (out[0][0] + out[1][0]), {
        k: 0.5 * (out[0][1][k] + out[1][1][k]) for k in out[0][1]
    }


def synthetic_loss(model, img, valid):

    b, _, h, w = img.shape
    theta = torch.eye(2, 3, device=img.device).repeat(b, 1, 1)
    theta[:, :, :2] += 0.16 * (torch.rand_like(theta[:, :, :2]) - 0.5)
    theta[:, :, 2] = 0.24 * (torch.rand_like(theta[:, :, 2]) - 0.5)
    g = F.affine_grid(theta, img.shape, align_corners=False)
    dest = F.grid_sample(img, g, align_corners=False)
    hidden = torch.zeros_like(valid)
    for i in range(b):
        top = int(torch.randint(h // 6, 2 * h // 3, ()))
        left = int(torch.randint(w // 6, 2 * w // 3, ()))
        hidden[i, :, top : top + h // 5, left : left + w // 5] = 1
    dest = torch.where(hidden.bool(), 0.18 * torch.randn_like(dest), dest)
    with torch.no_grad():
        orig = model.encode(img, valid)

        new = model.encode(dest, valid)
    v = new["valid8"]
    hh, ww = v.shape[-2:]
    sample = F.affine_grid(theta, v.shape, align_corners=False)
    x, y = grid(hh, ww, img.device)
    flow = torch.stack(
        (
            (sample[..., 0] + 1) * ww / 2 - 0.5 - x.reshape(1, hh, ww),
            (sample[..., 1] + 1) * hh / 2 - 0.5 - y.reshape(1, hh, ww),
        ),
        1,
    )
    support = F.grid_sample(orig["valid8"], sample, align_corners=False)
    occ = F.avg_pool2d(hidden, 8)
    known_null = (occ > 0.99) | (support < 0.01)
    q = model.address.describe(new["address"])
    s = model.address.describe(orig["address"])
    _, _, pack = model.address.direction(
        q, s, v.flatten(1).bool(), orig["valid8"].flatten(1).bool(), (hh, ww), True
    )
    ans, _ = distribution_loss(
        pack, flow, (occ == 0) & (support > 0.999), (hh, ww), known_null
    )
    return ans
