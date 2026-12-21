import importlib.util

from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
MAIN = PROJECT / "ema_reference"

spec = importlib.util.spec_from_file_location("soh_training", MAIN / "train_ema.py")
direct = importlib.util.module_from_spec(spec)
spec.loader.exec_module(direct)
trainer, search = direct.trainer, direct.search
DirectSOHDIRNet = direct.DirectSOHDIRNet
CONTROLS = ("DCC", "No fluctuation branch")


class CausalConvBlock(nn.Module):
    def __init__(self, width, kernel, dropout, *, gated=False, depthwise=False):
        super().__init__()
        self.pad = kernel - 1
        self.gated = gated
        self.conv = nn.Conv1d(width, width * (2 if gated else 1), kernel,
                              groups=width if depthwise else 1)
        self.mix = nn.Conv1d(width, width, 1) if depthwise else nn.Identity()
        self.norm = nn.LayerNorm(width)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        h = self.conv(F.pad(x.transpose(1, 2), (self.pad, 0)))
        h = F.glu(h, dim=1) if self.gated else self.mix(h)
        return x + self.dropout(F.gelu(self.norm(h.transpose(1, 2))))


class RecurrentEncoder(nn.Module):
    def __init__(self, recurrent, width, depth, dropout):
        super().__init__()
        self.recurrent = recurrent(width, width, depth, batch_first=True,
                                   dropout=dropout if depth > 1 else 0.0)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        states, _ = self.recurrent(x)
        return x + self.dropout(states)


class FluctuationDIRNet(DirectSOHDIRNet):
    def __init__(self, config):
        super().__init__(config)
        self.encoder = config["encoder"]
        if self.encoder == CONTROLS[1]:
            del self.detail_project, self.convolutions
            return
        if self.encoder == CONTROLS[0]:
            return
        width, depth, dropout = (config[k] for k in ("width", "depth", "dropout"))
        # The original initialization and the training RNG stay paired across encoders.
        with torch.random.fork_rng(devices=[]):
            recurrent = {"GRU": nn.GRU, "LSTM": nn.LSTM}.get(self.encoder)
            if recurrent:
                self.convolutions = RecurrentEncoder(recurrent, width, depth, dropout)
            else:
                self.convolutions = nn.Sequential(*(
                    CausalConvBlock(width, config["kernel"], dropout,
                                    gated=self.encoder == "Gated causal CNN",
                                    depthwise=self.encoder == "Depthwise causal CNN")
                    for _ in range(depth)
                ))

    def forward(self, trend, detail):
        if self.encoder == CONTROLS[0]:
            return super().forward(trend, detail)
        hi = trend[:, :, :-1]
        trend_input = torch.cat((hi - hi[:, -1:, :], trend[:, :, -1:]), dim=-1)
        t = F.gelu(self.trend_project(trend_input))
        t = self.trend_norm(t + self.attention(t))
        t = (t + self.memory(t))[:, -1]
        if self.encoder == CONTROLS[1]:
            d = torch.zeros_like(t)
        else:
            states = self.convolutions(F.gelu(self.detail_project(detail)))
            d = states.mean(dim=1) if self.encoder == "Pooled temporal CNN" else states[:, -1]
        gate = self.gate(torch.cat((t, d), dim=-1)).sigmoid()
        return self.output(self.kan(gate * t + (1 - gate) * d))
