import importlib.util

from pathlib import Path

OUT = Path(__file__).resolve().parent

TRANSFORMER_SOURCE = OUT.parent / "models/transformer_baseline.py"

spec = importlib.util.spec_from_file_location("transformer_reference", TRANSFORMER_SOURCE)
transformer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(transformer)


class DirectTransformer(transformer.StandardTransformer):
    def forward(self, window, _unused):
        return super().forward(window).unsqueeze(-1)
