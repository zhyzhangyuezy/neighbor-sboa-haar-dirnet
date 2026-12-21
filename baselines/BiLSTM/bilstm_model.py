from pathlib import Path
import sys

import torch
from torch import nn

OUT = Path(__file__).resolve().parent

sys.path.insert(0, str(OUT.parent / "LSTM" / "matched_settings" / "models"))
from lstm_baseline import FEATURES


class BiLSTM(nn.Module):
    def __init__(self, config):
        super().__init__()
        hidden = config["hidden"]
        self.lstm = nn.LSTM(len(FEATURES), hidden, num_layers=config["layers"],
                            dropout=config["dropout"], batch_first=True, bidirectional=True)
        self.head = nn.Linear(2 * hidden, 1)

    def forward(self, x):
        _, (states, _) = self.lstm(x)
        # The top layer's two terminal states each summarize the whole window.
        return self.head(torch.cat((states[-2], states[-1]), dim=-1)).squeeze(-1)
