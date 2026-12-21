import csv

from collections import defaultdict
from pathlib import Path
import re

import numpy as np
import pywt

SPLITS = ("train", "validation", "test")
RAW_HI = tuple(f"HI{i}" for i in range(1, 11))


def read_batteries(csv_path, hi_columns):
    groups = defaultdict(list)
    with Path(csv_path).open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        required = {"battery", "cycle", "split", "SOH", *hi_columns}
        missing = required - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"Missing CSV columns: {', '.join(sorted(missing))}")
        for line, row in enumerate(reader, 2):
            try:
                name = row["battery"].strip()
                if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
                    raise ValueError(f"Invalid battery ID {name!r}")
                cycle = int(row["cycle"])
                split = SPLITS.index(row["split"].strip().lower())
                values = [float(row[key]) for key in (*hi_columns, "SOH")]
                if not np.isfinite(values).all():
                    raise ValueError("Features and SOH must be finite")
            except (AttributeError, TypeError, ValueError) as err:
                raise ValueError(f"CSV line {line}: {err}") from err
            groups[name].append((cycle, split, values))
    if not groups:
        raise ValueError("The CSV has no battery records")
    for name, rows in groups.items():
        rows.sort(key=lambda row: row[0])
        cycles = np.array([row[0] for row in rows], dtype=np.int64)
        splits = np.array([row[1] for row in rows], dtype=np.int8)
        if (np.diff(cycles) <= 0).any():
            raise ValueError(f"{name} has duplicate cycles")
        if set(splits) != {0, 1, 2} or (np.diff(splits) < 0).any():
            raise ValueError(f"{name} must have chronological train, validation and test splits")
        yield name, cycles, splits, np.array([row[2] for row in rows], dtype=np.float64)


def decompose(x, *, method, wavelet="db4", level=2, alpha=0.39):
    """Return equal-length trend and residual; time is axis 1 of [N, L, D]."""
    if x.ndim != 3 or x.shape[1] < 1:
        raise ValueError("Expected an input of shape [N, L, D] with L >= 1")
    if method == "ema":
        if not 0 < alpha < 1:
            raise ValueError("EMA alpha must be in (0, 1)")
        trend = np.empty_like(x)
        trend[:, 0, :] = x[:, 0, :]
        for i in range(1, x.shape[1]):
            trend[:, i, :] = alpha * x[:, i, :] + (1 - alpha) * trend[:, i - 1, :]
    elif method == "wavelet":
        wavelet = pywt.Wavelet(wavelet)
        max_level = pywt.dwt_max_level(x.shape[1], wavelet.dec_len)
        if not 1 <= level <= max_level:
            raise ValueError(f"Window length {x.shape[1]} and wavelet {wavelet.name} support levels 1 through {max_level}. "
                             "Increase the window length, lower the level or use Haar")
        if not len(x):
            return x.copy(), x.copy()
        # Symmetric extension operates only on the time axis within each window.
        coeffs = pywt.wavedec(x, wavelet, mode="symmetric", level=level, axis=1)
        approx = [coeffs[0], *(np.zeros_like(c) for c in coeffs[1:])]
        trend = pywt.waverec(approx, wavelet, mode="symmetric", axis=1)[:, :x.shape[1], :]
    else:
        raise ValueError(f"Unknown decomposition method: {method}")
    return trend, x - trend


def prepare_battery(cycles, splits, values, *, lookback=32, horizon=1, history_soh=True,
                    gap_policy="observed", method="wavelet", wavelet="db4", level=2, alpha=0.39):
    """Use one battery at a time; values contains HI columns followed by raw SOH."""
    if lookback < 1 or horizon < 1:
        raise ValueError("Lookback and horizon must be positive integers")
    train = values[splits == 0]
    lo = train.min(axis=0)
    span = train.max(axis=0) - lo
    scale = np.where(span == 0, 1.0, span)
    scaled = (values - lo) / scale
    n_input = values.shape[1] - int(not history_soh)

    # Target starts at t+1 for a window ending at t.
    target_start = np.arange(lookback, len(cycles) - horizon + 1)
    input_idx = target_start[:, None] + np.arange(-lookback, 0)
    label_idx = target_start[:, None] + np.arange(horizon)
    label_split = splits[label_idx]
    keep = (label_split == label_split[:, :1]).all(axis=1)
    if gap_policy == "consecutive":
        # Strictly increasing cycles: span equals number of steps iff there are no gaps.
        keep &= cycles[label_idx[:, -1]] - cycles[input_idx[:, 0]] == lookback + horizon - 1
    elif gap_policy != "observed":
        raise ValueError(f"Unknown cycle gap policy: {gap_policy}")

    datasets = {}
    counts = {}
    for split_id, split_name in enumerate(SPLITS):
        mask = keep & (label_split[:, 0] == split_id)
        xi, yi = input_idx[mask], label_idx[mask]
        x = scaled[xi, :n_input]
        trend, detail = decompose(x, method=method, wavelet=wavelet, level=level, alpha=alpha)
        datasets[split_name] = {
            "x": x.astype(np.float32),
            "trend": trend.astype(np.float32),
            "detail": detail.astype(np.float32),
            "y": scaled[yi, -1, None].astype(np.float32),
            "y_soh": values[yi, -1, None],
            "input_cycles": cycles[xi],
            "origin_cycle": cycles[xi[:, -1]],
            "target_cycles": cycles[yi],
        }
        period = cycles[splits == split_id]
        counts[split_name] = {
            "rows": int(len(period)),
            "first_cycle": int(period[0]),
            "last_cycle": int(period[-1]),
            "windows": int(len(xi)),
        }

    meta = {
        "splits": counts,
        "missing_cycle_count": int(cycles[-1] - cycles[0] + 1 - len(cycles)),
        "input_scaler": {"min": lo[:n_input].tolist(), "scale": scale[:n_input].tolist()},
        "soh_scaler": {"min": float(lo[-1]), "scale": float(scale[-1])},
    }
    return datasets, meta
