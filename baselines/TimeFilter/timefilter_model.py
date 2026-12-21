from pathlib import Path
import sys

import torch

OUT = Path(__file__).resolve().parent

UPSTREAM = OUT / "upstream"
if not (UPSTREAM / "models/TimeFilter.py").is_file():
    raise SystemExit("Install TimeFilter with python scripts/fetch_upstream.py TimeFilter")
sys.path.insert(0, str(UPSTREAM))
from models.TimeFilter import Model as OfficialTimeFilter

sys.path.insert(0, str(OUT.parent / "LSTM" / "matched_settings" / "models"))
from lstm_baseline import FEATURES

TIMEFILTER_COMMON = dict(
    task_name="short_term_forecast", pred_len=1, enc_in=len(FEATURES), c_out=len(FEATURES),
    pos=1, dropout=0.1, n_heads=2, e_layers=2, alpha=0.1, top_p=0.5,
)


def relation_masks(channels, patches):
    indices = torch.arange(channels * patches)
    same_position = indices[:, None] % patches == indices[None, :] % patches
    same_channel = indices[:, None] // patches == indices[None, :] // patches
    off_diagonal = indices[:, None] != indices[None, :]
    return torch.stack((same_position & off_diagonal,
                        same_channel & off_diagonal,
                        ~same_position & ~same_channel), dim=1).float()
