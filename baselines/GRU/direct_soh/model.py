import importlib.util
from pathlib import Path

import sys

from torch import nn

source = Path(__file__).resolve().parents[2] / "BiLSTM/direct_soh/input_scaling.py"
spec = importlib.util.spec_from_file_location("gru_input_scaling", source)
search = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = search
spec.loader.exec_module(search)


class DirectGRU(nn.Module):
    def __init__(self, config):
        super().__init__()
        hidden = config["hidden"]
        self.hi_scale = config["hi_scale"]
        self.gru = nn.GRU(11, hidden, num_layers=config["layers"],
                          dropout=config["dropout"], batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, window, _unused):
        states, _ = self.gru(search.scale_hi(window, self.hi_scale))
        return self.head(states[:, -1])
