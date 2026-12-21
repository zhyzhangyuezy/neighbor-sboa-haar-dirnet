import importlib.util
from pathlib import Path
import sys

OUT = Path(__file__).resolve().parent
KERNEL = 5
CONVOLUTIONS_PER_STAGE = 2

MODEL_SOURCE = OUT.parent / "models" / "cnn_baseline.py"

SCALING_SOURCE = OUT.parents[1] / "BiLSTM/direct_soh/input_scaling.py"
search_spec = importlib.util.spec_from_file_location("cnn_input_scaling", SCALING_SOURCE)
search = importlib.util.module_from_spec(search_spec)
sys.modules[search_spec.name] = search
search_spec.loader.exec_module(search)

model_spec = importlib.util.spec_from_file_location("plain_cnn", MODEL_SOURCE)
reference = importlib.util.module_from_spec(model_spec)
model_spec.loader.exec_module(reference)


def cnn_config(config):
    return dict(config, kernel=KERNEL, cnn_layers=CONVOLUTIONS_PER_STAGE * config["layers"])


class DirectCNN(reference.PlainCNN):
    def __init__(self, config):
        super().__init__(cnn_config(config))
        self.hi_scale = config["hi_scale"]

    def forward(self, window, _unused):
        inputs = search.scale_hi(window, self.hi_scale)
        return super().forward(inputs).unsqueeze(-1)
