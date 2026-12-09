"""Standalone RawDirect, preserving the trained checkpoint's parameter names."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .backbone import unishape


def descriptor(x):
    x = x - x.mean(-1, keepdim=True)
    p = torch.fft.rfft(x).abs().square()[..., 1:]
    rel = p / p.sum(-1, keepdim=True).clamp_min(1e-20)
    v = (rel + 1e-8).log()
    return (v - v.mean(-1, keepdim=True)) / 5.


class Frontend(nn.Module):
    """The existing ordinary-convolution + dense-frequency frontend."""
    def __init__(self):
        super().__init__()
        self.name = "conv_full"
        self.time = nn.Sequential(
            nn.AvgPool1d(1, 1), nn.Conv1d(1, 48, 63, padding="same"),
            nn.BatchNorm1d(48), nn.ReLU(),
            nn.Conv1d(48, 1, 63, padding="same"), nn.BatchNorm1d(1),
            nn.ReLU(), nn.MaxPool1d(1, 1), nn.Sigmoid(),
        )
        for m in self.time:
            if isinstance(m, nn.Conv1d):
                fan = m.in_channels * 63
                nn.init.normal_(m.weight, std=4 / math.sqrt(fan))
                nn.init.uniform_(m.bias, -1 / math.sqrt(fan), 1 / math.sqrt(fan))
        self.freq = nn.Linear(2048, 2048)
        mask = torch.zeros(2048)
        mask[0] = mask[1024] = 1
        mask[1:1024] = 2
        self.register_buffer("mask", mask)


class RawDirect(nn.Module):
    """E(z) + A(p), with p using the processed spectrum only.

    Input: DC-removed, source-scaled float32 [batch, 1, 2048].
    Labels are supplied only during training; evaluation returns two logits.
    """
    def __init__(self, seed=20260930, pretrained=False, amp=True):
        super().__init__()
        self.method = "NoRawSpectrum"
        self.amp = amp
        self.disable_correction = False
        self._delta = None
        torch.manual_seed(seed)
        self.core = unishape(pretrained=pretrained)
        torch.manual_seed(seed + 1701)
        self.bd = Frontend()
        torch.manual_seed(seed + 3101)
        adapter = nn.ModuleDict({
            "conv": nn.Conv1d(1, 128, 5, padding=2),
            "norm": nn.LayerNorm(128),
            "out": nn.Linear(128, 128, bias=False),
        })
        nn.init.zeros_(adapter["out"].weight)
        torch.manual_seed(seed + 4101)
        self.project = nn.Linear(1024, 43, bias=False)
        self.out = nn.Linear(43, 2048, bias=False)
        nn.init.zeros_(self.out.weight)
        self.adapter = adapter
        self.core.unit_scale_list[4].register_forward_hook(self.add_correction)

    @staticmethod
    def normalized(x):
        return x / x.square().mean(-1, keepdim=True).sqrt().clamp_min(1e-6)

    def add_correction(self, module, args, output):
        if self.disable_correction:
            return output
        if self._delta is None or output.shape != self._delta.shape:
            raise RuntimeError("Correction token shape mismatch")
        return output + self._delta.to(output.dtype)

    def correction_signal(self, x):
        z = self.normalized(x.float())
        t = self.bd.time(z)
        v = torch.fft.fft(t - t.mean(-1, keepdim=True)).abs()
        v = v + self.out(torch.tanh(self.project(descriptor(t))))
        return torch.fft.ifft(self.bd.freq(v) * self.bd.mask).abs()

    def forward(self, x, labels=None):
        if x.ndim != 3 or x.shape[1:] != (1, 2048):
            raise ValueError("Expected [batch, 1, 2048] input")
        if not self.training and labels is not None:
            raise ValueError("Evaluation must not receive labels or update prototypes")
        z = self.normalized(x.float())
        if not self.disable_correction:
            p = self.correction_signal(x)
            h = F.gelu(self.adapter["norm"](self.adapter["conv"](p).transpose(1, 2)))
            self._delta = self.adapter["out"](h.unfold(1, 4, 4).mean(-1))
        try:
            with torch.autocast(
                device_type=x.device.type, dtype=torch.bfloat16,
                enabled=self.amp and x.is_cuda,
            ):
                return self.core(z, labels)
        finally:
            self._delta = None
