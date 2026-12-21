import importlib.util

from pathlib import Path

from torch.nn import functional as F

OUT = Path(__file__).resolve().parent
BASE = OUT.parents[2] / "ema_reference"

spec = importlib.util.spec_from_file_location("direct_soh", BASE / "train_ema.py")
direct = importlib.util.module_from_spec(spec)
spec.loader.exec_module(direct)


class FluctuationOnlyDIRNet(direct.DirectSOHDIRNet):
    def __init__(self, config):
        # Preserve the initial values of the shared layers at a paired seed.
        super().__init__(config)
        del self.trend_project, self.trend_norm, self.attention, self.memory, self.gate

    def forward(self, _trend, detail):
        state = self.convolutions(F.gelu(self.detail_project(detail)))[:, -1]
        return self.output(self.kan(state))
