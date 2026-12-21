import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

from torch import nn

OUT = Path(__file__).resolve().parent

REFERENCE_SOURCE = OUT.parent / "timexer_model.py"

PATCHES = 2

SCALING_SOURCE = OUT.parents[1] / "BiLSTM/direct_soh/input_scaling.py"
search_spec = importlib.util.spec_from_file_location("timexer_input_scaling", SCALING_SOURCE)
search = importlib.util.module_from_spec(search_spec)
sys.modules[search_spec.name] = search
search_spec.loader.exec_module(search)

reference_spec = importlib.util.spec_from_file_location("timexer_reference", REFERENCE_SOURCE)
reference = importlib.util.module_from_spec(reference_spec)
reference_spec.loader.exec_module(reference)


class DirectTimeXer(nn.Module):
    def __init__(self, config):
        super().__init__()
        length = config["lookback"]
        assert length % PATCHES == 0
        settings = dict(reference.TIMEXER_COMMON, seq_len=length, patch_len=length // PATCHES,
                        d_model=config["hidden"], d_ff=2 * config["hidden"],
                        e_layers=config["layers"], dropout=config["dropout"])
        self.backbone = reference.OfficialTimeXer(SimpleNamespace(**settings))
        self.hi_scale = config["hi_scale"]

    def forward(self, window, _unused):
        inputs = search.scale_hi(window, self.hi_scale)
        return self.backbone(inputs, None, None, None)[:, 0, :]
