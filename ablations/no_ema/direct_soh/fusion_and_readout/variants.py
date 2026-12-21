import importlib.util

from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

OUT = Path(__file__).resolve().parent
EMA = OUT.parents[3] / "ema_reference/train_ema.py"
spec = importlib.util.spec_from_file_location("direct_soh", EMA)
direct = importlib.util.module_from_spec(spec)
spec.loader.exec_module(direct)

VARIANTS = {
    9: ("fixed", "kan", "No EMA + fixed fusion"),
    10: ("afgm", "mlp", "No EMA + MLP"),
    21: ("fixed", "mlp", "No EMA + fixed fusion + MLP"),
}


class DirectDualBranchVariant(direct.DirectSOHDIRNet):
    def __init__(self, config):
        super().__init__(config)
        if config["fusion"] == "fixed":
            self.gate = None
        self.mlp = None
        if config["head"] == "mlp":
            with torch.random.fork_rng(devices=[]):
                self.mlp = nn.Sequential(nn.Linear(config["width"], config["kan_hidden"]), nn.GELU())
            del self.kan

    def forward(self, trend, detail):
        hi = trend[:, :, :-1]
        trend_input = torch.cat((hi - hi[:, -1:, :], trend[:, :, -1:]), dim=-1)
        t = F.gelu(self.trend_project(trend_input))
        t = self.trend_norm(t + self.attention(t))
        t = (t + self.memory(t))[:, -1]
        d = self.convolutions(F.gelu(self.detail_project(detail)))[:, -1]
        gate = 0.5 if self.gate is None else self.gate(torch.cat((t, d), dim=-1)).sigmoid()
        fused = gate * t + (1 - gate) * d
        head = self.kan if self.mlp is None else self.mlp
        return self.output(head(fused))
