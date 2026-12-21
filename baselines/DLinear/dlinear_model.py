import torch
from torch import nn
from torch.nn import functional as F

from prepare_dirnet_data import RAW_HI

FEATURES = (*RAW_HI, "SOH")


class DLinear(nn.Module):
    def __init__(self, lookback, kernel):
        super().__init__()
        self.kernel = kernel
        self.trend = nn.Linear(lookback, 1, dtype=torch.float64)
        self.residual = nn.Linear(lookback, 1, dtype=torch.float64)
        self.readout = nn.Linear(len(FEATURES), 1, dtype=torch.float64)
        for branch in (self.trend, self.residual):
            nn.init.constant_(branch.weight, 1 / lookback)
            nn.init.zeros_(branch.bias)

    def project(self, trend, residual):
        channels = self.trend(trend) + self.residual(residual)
        return self.readout(channels.squeeze(-1)).squeeze(-1)

    def forward(self, x):
        return self.project(*decompose(x, self.kernel))


def decompose(x, kernel):
    # Each DLinear moving average is computed within one observed window.
    x = x.transpose(1, 2).contiguous()
    pad = (kernel - 1) // 2
    trend = F.avg_pool1d(F.pad(x, (pad, pad), mode="replicate"), kernel, stride=1)
    return trend, x - trend
