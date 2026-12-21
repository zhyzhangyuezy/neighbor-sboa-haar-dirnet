import importlib.util
from pathlib import Path
import sys

OUT = Path(__file__).resolve().parent

MODEL_SOURCE = OUT.parent / "dlinear_model.py"

SCALING_SOURCE = OUT.parents[1] / "BiLSTM/direct_soh/input_scaling.py"
search_spec = importlib.util.spec_from_file_location("dlinear_input_scaling", SCALING_SOURCE)
search = importlib.util.module_from_spec(search_spec)
sys.modules[search_spec.name] = search
search_spec.loader.exec_module(search)

model_spec = importlib.util.spec_from_file_location("dlinear_reference", MODEL_SOURCE)
reference = importlib.util.module_from_spec(model_spec)
model_spec.loader.exec_module(reference)


class DirectDLinear(reference.DLinear):
    def __init__(self, config):
        super().__init__(config["lookback"], config["kernel"])
        self.float()
        self.hi_scale = config["hi_scale"]

    def forward(self, window, _unused):
        inputs = search.scale_hi(window, self.hi_scale)
        return super().forward(inputs).unsqueeze(-1)
