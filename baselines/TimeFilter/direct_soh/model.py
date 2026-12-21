import importlib.util

from pathlib import Path
import sys
from types import SimpleNamespace

from torch import nn

OUT = Path(__file__).resolve().parent

REFERENCE_SOURCE = OUT.parent / "timefilter_model.py"

PATCHES = 2

SCALING_SOURCE = OUT.parents[1] / "BiLSTM/direct_soh/input_scaling.py"
search_spec = importlib.util.spec_from_file_location("timefilter_input_scaling", SCALING_SOURCE)
search = importlib.util.module_from_spec(search_spec)
sys.modules[search_spec.name] = search
search_spec.loader.exec_module(search)

reference_spec = importlib.util.spec_from_file_location("timefilter_reference", REFERENCE_SOURCE)
reference = importlib.util.module_from_spec(reference_spec)
reference_spec.loader.exec_module(reference)


class PreserveSOHLevel(nn.Module):
    def forward(self, x, _mode):
        return x


class DirectTimeFilter(nn.Module):
    def __init__(self, config):
        super().__init__()
        length = config["lookback"]
        assert length % PATCHES == 0
        settings = dict(reference.TIMEFILTER_COMMON, seq_len=length, patch_len=length // PATCHES,
                        d_model=config["hidden"], d_ff=2 * config["hidden"],
                        e_layers=config["layers"], dropout=config["dropout"])
        self.backbone = reference.OfficialTimeFilter(SimpleNamespace(**settings))
        self.backbone.norm = PreserveSOHLevel()
        self.hi_scale = config["hi_scale"]
        self.register_buffer("masks", reference.relation_masks(settings["enc_in"], PATCHES), persistent=False)

    def forecast(self, window):
        inputs = search.scale_hi(window, self.hi_scale)
        output, routing_loss = self.backbone(inputs, self.masks, is_training=self.training)
        return output[:, :, -1], routing_loss

    def forward(self, window, _unused):
        return self.forecast(window)[0]
