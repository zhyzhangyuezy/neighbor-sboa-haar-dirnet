"""A compact DIR-Net adaptation, with documented changes for battery forecasting."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class FactorRoPEAttention(nn.Module):
    """Two multiplicative low-rank factors for Q/K/V; dense causal score matrix."""

    def __init__(self, width, heads, rank, dropout):
        super().__init__()
        self.heads, self.rank = heads, rank
        self.factors = nn.ModuleList(nn.Linear(width, 2 * heads * rank) for _ in range(3))
        self.output = nn.Linear(heads * rank, width)
        self.dropout = dropout

    def rotate(self, x):
        positions = torch.arange(x.shape[-2], device=x.device, dtype=x.dtype)
        frequency = 10000 ** (-torch.arange(0, self.rank, 2, device=x.device,
                                           dtype=x.dtype) / self.rank)
        phase = positions[:, None] * frequency[None]
        even, odd = x[..., ::2], x[..., 1::2]
        return torch.stack((even * phase.cos() - odd * phase.sin(),
                            even * phase.sin() + odd * phase.cos()), dim=-1).flatten(-2)

    def forward(self, x):
        factors = []
        for index, projection in enumerate(self.factors):
            a, b = projection(x).reshape(
                x.shape[0], x.shape[1], self.heads, 2 * self.rank
            ).transpose(1, 2).chunk(2, dim=-1)
            factors.append(a * (self.rotate(b) if index < 2 else b))
        q, k, v = factors
        h = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                           dropout_p=self.dropout if self.training else 0)
        return self.output(h.transpose(1, 2).flatten(2))


class StabilizedAttentionMemory(nn.Module):
    """Vector-valued exponential-gated memory; parallel normalized causal recurrence.

    This is an adaptation of the paper's matrix MLSTM, not an exact reproduction.
    log_i[j] + sum(log_f[j+1:t]) is normalized with a row-wise log stabilizer.
    """

    def __init__(self, width):
        super().__init__()
        self.gates = nn.Linear(width, 2)
        self.output_gate = nn.Linear(width, width)
        self.project = nn.Linear(width, width)

    def forward(self, x):
        log_i, forget = self.gates(x).unbind(-1)
        cumulative = F.logsigmoid(forget).cumsum(dim=1)
        weights = log_i[:, None, :] + cumulative[:, :, None] - cumulative[:, None, :]
        causal_mask = torch.ones(x.shape[1], x.shape[1], device=x.device, dtype=torch.bool).triu(1)
        # softmax performs max subtraction, equivalently stabilizing the exp gates.
        weights = weights.masked_fill(causal_mask, -torch.inf).softmax(dim=-1)
        memory = weights @ self.project(x)
        return memory * self.output_gate(x).sigmoid()


class CausalBlock(nn.Module):
    def __init__(self, width, kernel, dilation, dropout):
        super().__init__()
        self.pad = (kernel - 1) * dilation
        self.conv = nn.Conv1d(width, width, kernel, dilation=dilation)
        self.norm = nn.LayerNorm(width)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        h = self.conv(F.pad(x.transpose(1, 2), (self.pad, 0))).transpose(1, 2)
        return x + self.dropout(F.gelu(self.norm(h)))


class SplineKAN(nn.Module):
    """SiLU base functions plus learnable cubic B-spline edge functions."""

    def __init__(self, n_input, n_output, grid=6, degree=3):
        super().__init__()
        self.degree = degree
        self.base = nn.Linear(n_input, n_output)
        self.coefficients = nn.Parameter(torch.empty(n_output, n_input, grid + degree))
        self.register_buffer("knots", torch.arange(-degree, grid + degree + 1) * (2 / grid) - 1)
        nn.init.normal_(self.coefficients, std=0.02 / math.sqrt(n_input))

    def forward(self, x):
        z = x.tanh()[..., None]
        t = self.knots
        bases = ((z >= t[:-1]) & (z < t[1:])).to(x.dtype)
        for degree in range(1, self.degree + 1):
            count = len(t) - degree - 1
            bases = ((z - t[:count]) / (t[degree:degree + count] - t[:count]) * bases[..., :count]
                     + (t[degree + 1:degree + count + 1] - z)
                     / (t[degree + 1:degree + count + 1] - t[1:count + 1]) * bases[..., 1:count + 1])
        spline = F.linear(bases.flatten(-2), self.coefficients.flatten(1))
        return self.base(F.silu(x)) + spline


class BatteryDIRNet(nn.Module):
    """trend -> factor-RoPE + memory; detail -> DCC; AFGM -> spline KAN.

    The output is last observed SOH plus a learned correction. Optional linear
    history skip uses only lagged SOH differences in the input window.
    """

    def __init__(self, channels, lookback, width=16, rank=4, heads=2, dropout=0.05,
                 depth=2, kernel=3, kan_hidden=8, ar_skip=True):
        super().__init__()
        self.lookback, self.ar_skip = lookback, ar_skip
        self.trend_project = nn.Linear(channels, width)
        self.trend_norm = nn.LayerNorm(width)
        self.attention = FactorRoPEAttention(width, heads, rank, dropout)
        self.memory = StabilizedAttentionMemory(width)
        self.detail_project = nn.Linear(channels, width)
        self.convolutions = nn.Sequential(*[
            CausalBlock(width, kernel, 2 ** i, dropout) for i in range(depth)
        ])
        self.gate = nn.Linear(2 * width, width)
        self.kan = SplineKAN(width, kan_hidden)
        self.output = nn.Linear(kan_hidden, 1)
        self.short_history = nn.Linear(lookback - 1, 1, bias=False) if ar_skip else None
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)
        if ar_skip:
            nn.init.zeros_(self.short_history.weight)

    def forward(self, trend, detail):
        # Center within known history to handle aging beyond the training SOH range.
        centered = trend - trend[:, -1:, :]
        t = F.gelu(self.trend_project(centered))
        t = self.trend_norm(t + self.attention(t))
        t = (t + self.memory(t))[:, -1]
        d = self.convolutions(F.gelu(self.detail_project(detail)))[:, -1]
        gate = self.gate(torch.cat((t, d), dim=-1)).sigmoid()
        fused = gate * t + (1 - gate) * d
        correction = 0.1 * self.output(self.kan(fused))
        history = trend[:, :, -1] + detail[:, :, -1]
        if self.short_history is not None:
            correction = correction + self.short_history(history.diff(dim=1))
        return history[:, -1:] + correction
