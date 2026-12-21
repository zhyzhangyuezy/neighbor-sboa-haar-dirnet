import importlib.util

from pathlib import Path

import torch
from torch.nn import functional as F

OUT = Path(__file__).resolve().parent
BASE = OUT.parents[2] / "ema_reference"

spec = importlib.util.spec_from_file_location("direct_soh", BASE / "train_ema.py")
direct = importlib.util.module_from_spec(spec)
spec.loader.exec_module(direct)


class TrendOnlyDIRNet(direct.DirectSOHDIRNet):
    def __init__(self, config):
        # Give retained layers the same initialization as the paired full model.
        super().__init__(config)
        del self.detail_project, self.convolutions, self.gate

    def forward(self, trend, _detail):
        hi = trend[:, :, :-1]
        trend_input = torch.cat((hi - hi[:, -1:, :], trend[:, :, -1:]), dim=-1)
        state = F.gelu(self.trend_project(trend_input))
        state = self.trend_norm(state + self.attention(state))
        state = (state + self.memory(state))[:, -1]
        return self.output(self.kan(state))
