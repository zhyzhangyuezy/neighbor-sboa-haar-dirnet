import torch
from torch import nn

import fluctuation_encoders as experiment

CANDIDATES = ("Latest measurement", "Local linear", "Robust local linear", "Smoothed local level")
TREND_ONLY_SUFFIX = " (without residual)"


class LocalForecastDIRNet(experiment.FluctuationDIRNet):
    def __init__(self, config):
        name = config["encoder"]
        self.local_method = name.removesuffix(TREND_ONLY_SUFFIX)
        self.uses_local = self.local_method in CANDIDATES
        self.use_residual = self.uses_local and name == self.local_method
        super().__init__(dict(config, encoder=experiment.CONTROLS[1]) if self.uses_local else config)
        if self.uses_local:
            self.local_logit = nn.Parameter(torch.zeros(()))

    def forward(self, trend, detail):
        base = super().forward(trend, detail)
        if not self.uses_local:
            return base
        history = trend[:, :, -1]
        if self.use_residual:
            history = history + detail[:, :, -1]
        local = history[:, -1:]
        if self.local_method == "Local linear":
            local = local + 0.5 * (history[:, -1:] - history[:, -2:-1])
        elif self.local_method == "Robust local linear":
            change = history.diff(dim=1).median(dim=1, keepdim=True).values
            local = local + 0.5 * change
        elif self.local_method == "Smoothed local level":
            local = 0.75 * local + 0.25 * history[:, -2:-1]
        return torch.lerp(base, local, self.local_logit.sigmoid())
