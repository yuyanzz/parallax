from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class Pair:
    backward: torch.Tensor
    forward: torch.Tensor
    confidence: torch.Tensor


class DISMotion:
    def __init__(self, cfg):
        import cv2

        self.cv2, self.cfg = cv2, cfg
        cv2.setNumThreads(1)
        cv2.ocl.setUseOpenCL(False)
        self.pool = ThreadPoolExecutor(max_workers=cfg["motion_workers"])

    def algorithm(self):
        c = self.cv2
        a = c.DISOpticalFlow_create(c.DISOPTICAL_FLOW_PRESET_MEDIUM)
        a.setFinestScale(1)
        a.setPatchSize(8)
        a.setPatchStride(3)
        a.setGradientDescentIterations(25)
        a.setVariationalRefinementIterations(5)
        a.setUseMeanNormalization(True)
        a.setUseSpatialPropagation(True)
        return a

    def gray_batch(self, image):
        x = image.detach().cpu().float()
        mean = x.new_tensor((0.485, 0.456, 0.406))[None, :, None, None]
        std = x.new_tensor((0.229, 0.224, 0.225))[None, :, None, None]
        rgb = (
            ((x * std + mean).clamp(0, 1) * 255)
            .round()
            .byte()
            .permute(0, 2, 3, 1)
            .numpy()
        )
        return torch.from_numpy(
            np.stack(
                [
                    self.cv2.cvtColor(np.ascontiguousarray(a), self.cv2.COLOR_RGB2GRAY)
                    for a in rgb
                ]
            )
        )

    def submit(self, current, previous, current_valid, previous_valid, shape):
        values = [
            np.ascontiguousarray(a.detach().cpu().numpy())
            for a in (current, previous, current_valid, previous_valid)
        ]
        return self.pool.submit(self._pair, *values, shape)

    def _pair(self, current, previous, current_valid, previous_valid, shape):
        c = self.cv2
        ih, iw = current.shape
        oh, ow = shape
        if current.dtype != np.uint8 or current.shape != previous.shape:
            raise ValueError("Equal-sized uint8 grayscale images required")
        if np.array_equal(current, previous):
            support = c.resize(
                (current_valid * previous_valid).astype(np.float32),
                (ow, oh),
                interpolation=c.INTER_AREA,
            )
            return Pair(
                torch.zeros(2, oh, ow),
                torch.zeros(2, oh, ow),
                torch.from_numpy((support > 0.99).astype(np.float32))[None],
            )
        scale = min(1.0, self.cfg["motion_size"] / max(ih, iw))
        h, w = max(16, round(ih * scale)), max(16, round(iw * scale))
        q, p = [
            c.resize(a, (w, h), interpolation=c.INTER_AREA) for a in (current, previous)
        ]
        backward = self.algorithm().calc(q, p, None)
        forward = self.algorithm().calc(p, q, None)
        yy, xx = np.mgrid[:h, :w].astype(np.float32)
        x, y = xx + backward[..., 0], yy + backward[..., 1]
        cycle = backward + c.remap(
            forward, x, y, c.INTER_LINEAR, borderMode=c.BORDER_CONSTANT
        )
        error2 = (cycle[..., 0] * iw / w) ** 2 + (cycle[..., 1] * ih / h) ** 2
        confidence = np.exp(
            -error2 / (2 * self.cfg["motion_fb_sigma_input_pixels"] ** 2)
        ).astype(np.float32)
        qv, pv = [
            c.resize(a.astype(np.float32), (w, h), interpolation=c.INTER_AREA)
            for a in (current_valid, previous_valid)
        ]
        support = (qv > 0.99) & (
            c.remap(pv, x, y, c.INTER_LINEAR, borderMode=c.BORDER_CONSTANT) > 0.99
        )
        support &= (x >= 0) & (x <= w - 1) & (y >= 0) & (y <= h - 1)
        confidence *= support

        def field(a):
            value = c.resize(a, (ow, oh), interpolation=c.INTER_LINEAR) * np.array(
                (ow / w, oh / h), np.float32
            )
            return torch.from_numpy(value.copy()).permute(2, 0, 1)

        confidence = c.resize(confidence, (ow, oh), interpolation=c.INTER_LINEAR).clip(
            0, 1
        )
        return Pair(
            field(backward), field(forward), torch.from_numpy(confidence.copy())[None]
        )

    def close(self):
        self.pool.shutdown(wait=True)
