import importlib.util

from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

OUT = Path(__file__).resolve().parent
EMA = OUT.parents[1] / "ema_reference/train_ema.py"
spec = importlib.util.spec_from_file_location("direct_soh", EMA)
direct = importlib.util.module_from_spec(spec)
spec.loader.exec_module(direct)

NEW_VARIANTS = ("no_dcc", "no_dtam", "fixed_fusion", "mlp_head")


class SingleAblation(direct.DirectSOHDIRNet):
    def __init__(self, config):
        super().__init__(config)
        self.variant = config["variant"]
        if self.variant == "no_dcc":
            del self.detail_project, self.convolutions
        elif self.variant == "no_dtam":
            del self.trend_project, self.trend_norm, self.attention, self.memory
        elif self.variant == "fixed_fusion":
            del self.gate
        elif self.variant == "mlp_head":
            with torch.random.fork_rng(devices=[]):
                self.kan = nn.Sequential(nn.Linear(config["width"], config["kan_hidden"]), nn.GELU())
        else:
            raise ValueError(self.variant)

    def forward(self, trend, detail):
        t, d = None, None
        if self.variant != "no_dtam":
            hi = trend[:, :, :-1]
            trend_input = torch.cat((hi - hi[:, -1:, :], trend[:, :, -1:]), dim=-1)
            t = F.gelu(self.trend_project(trend_input))
            t = self.trend_norm(t + self.attention(t))
            t = (t + self.memory(t))[:, -1]
        if self.variant != "no_dcc":
            d = self.convolutions(F.gelu(self.detail_project(detail)))[:, -1]
        if t is None:
            t = torch.zeros_like(d)
        if d is None:
            d = torch.zeros_like(t)
        gate = 0.5 if self.variant == "fixed_fusion" else self.gate(torch.cat((t, d), dim=-1)).sigmoid()
        return self.output(self.kan(gate * t + (1 - gate) * d))
