import importlib.util

import json

from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
MAIN = OUT.parents[2] / "ema_reference"
RESULTS = MAIN.parent / "results/ema_reference"
BILSTM_SOURCE = OUT.parent / "bilstm_model.py"

spec = importlib.util.spec_from_file_location("direct_soh", MAIN / "train_ema.py")
direct = importlib.util.module_from_spec(spec)
spec.loader.exec_module(direct)
trainer = direct.trainer
spec = importlib.util.spec_from_file_location("bilstm_reference", BILSTM_SOURCE)
bilstm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bilstm)


class DirectBiLSTM(bilstm.BiLSTM):
    def forward(self, window, _unused):
        return super().forward(window).unsqueeze(-1)


def raw_window(window, **_):
    # The shared training interface accepts two inputs. BiLSTM reads only the first.
    return window, np.zeros_like(window)


def load_reference():
    proto_path, seal_path = RESULTS / "protocol.json", RESULTS / "selection.json"
    base, seal = [json.loads(path.read_text(encoding="utf-8")) for path in (proto_path, seal_path)]
    data_hash = trainer.digest(direct.SOURCE)
    assert data_hash == base["data_sha256"]
    assert trainer.digest(proto_path) == seal["protocol_sha256"] and not seal["test_used_for_selection"]
    assert trainer.digest(MAIN / "train_ema.py") == base["source_sha256"]
    references = {r["battery"]: r["selected"] for r in seal["results"]}
    return base, references, trainer.digest(seal_path)
