from pathlib import Path
import sys

OUT = Path(__file__).resolve().parent

UPSTREAM = OUT / "upstream"
if not (UPSTREAM / "models/TimeXer.py").is_file():
    raise SystemExit("Install TimeXer with python scripts/fetch_upstream.py TimeXer")
sys.path.insert(0, str(UPSTREAM))
from models.TimeXer import Model as OfficialTimeXer
sys.path.insert(0, str(OUT.parent / "LSTM" / "matched_settings" / "models"))
from lstm_baseline import FEATURES

TIMEXER_COMMON = dict(
    task_name="short_term_forecast", features="MS", pred_len=1, enc_in=len(FEATURES),
    use_norm=0, embed="timeF", freq="h", dropout=0.1, n_heads=2, e_layers=2, factor=1,
    activation="gelu",
)
