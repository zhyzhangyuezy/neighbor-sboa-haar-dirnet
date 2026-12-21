import importlib.util

from pathlib import Path

OUT = Path(__file__).resolve().parent

LSTM_SOURCE = OUT.parent / "matched_settings/models/lstm_baseline.py"

spec = importlib.util.spec_from_file_location("lstm_reference", LSTM_SOURCE)
lstm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lstm)


class DirectLSTM(lstm.StandardLSTM):
    """Use the LSTM and linear head to predict the next absolute SOH."""

    def forward(self, window, _unused):
        return super().forward(window).unsqueeze(-1)
