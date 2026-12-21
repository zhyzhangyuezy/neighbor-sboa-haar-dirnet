import copy
import csv
import hashlib
import json
import math
from pathlib import Path
import random

import numpy as np
import torch
from torch.nn import functional as F

from dirnet_soh_model import BatteryDIRNet
from prepare_dirnet_data import prepare_battery


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def metrics(actual, prediction):
    e = np.asarray(prediction).reshape(-1) - np.asarray(actual).reshape(-1)
    y = np.asarray(actual).reshape(-1)
    total = float(np.sum((y - y.mean()) ** 2))
    return {
        "RMSE": float(np.sqrt(np.mean(e ** 2))),
        "MAE": float(np.mean(np.abs(e))),
        "RMSE_pp": float(100 * np.sqrt(np.mean(e ** 2))),
        "MAE_pp": float(100 * np.mean(np.abs(e))),
        "MAPE_percent": float(100 * np.mean(np.abs(e) / np.maximum(np.abs(y), 1e-8))),
        "R2": float(1 - np.sum(e ** 2) / total) if total else None,
        "n": len(y),
    }


def model_for(config, channels=11):
    keys = ("lookback", "width", "rank", "heads", "dropout", "depth", "kernel", "kan_hidden", "ar_skip")
    return BatteryDIRNet(channels=channels, **{key: config[key] for key in keys})


def build_data(raw, config, *, test_allowed=False):
    cycles, splits, values = raw
    if not test_allowed:
        # Test feature/label values cannot influence search, even indirectly.
        values = values.copy()
        values[splits == 2] = values[splits == 0][-1]
    data, meta = prepare_battery(
        cycles, splits, values, lookback=config["lookback"], method=config["method"],
        wavelet=config["wavelet"], level=config["level"], alpha=config["alpha"],
    )
    if not test_allowed:
        del data["test"]
    return data, meta


def tensors(data):
    return {split: {key: torch.from_numpy(arr[key]) for key in ("trend", "detail", "y")}
            for split, arr in data.items()}


@torch.no_grad()
def predict(model, split):
    model.eval()
    chunks = []
    for start in range(0, len(split["y"]), 256):
        end = start + 256
        chunks.append(model(split["trend"][start:end], split["detail"][start:end]).numpy())
    return np.concatenate(chunks).reshape(-1)


def fit(raw, config, seed, epochs, patience):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    data, meta = build_data(raw, config)
    tensor_data = tensors(data)
    train = tensor_data["train"]
    y = train["y"].reshape(-1, 1)
    model = model_for(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"],
                                  weight_decay=config["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=8, factor=0.5)
    best_score = math.inf
    best_state, best_epoch, stale = None, 0, 0
    history = []
    scale = meta["soh_scaler"]["scale"]
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(y))
        total_loss = 0.0
        for start in range(0, len(y), config["batch_size"]):
            indices = order[start:start + config["batch_size"]]
            optimizer.zero_grad(set_to_none=True)
            output = model(train["trend"][indices], train["detail"][indices])
            loss = F.mse_loss(output, y[indices])
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item() * len(indices)
        val_pred = predict(model, tensor_data["validation"])
        val_y = tensor_data["validation"]["y"].numpy().reshape(-1)
        score = float(np.sqrt(np.mean((val_pred - val_y) ** 2))) * scale
        scheduler.step(score)
        history.append(dict(epoch=epoch, train_RMSE=math.sqrt(total_loss / len(y)) * scale,
                            validation_RMSE=score, lr=optimizer.param_groups[0]["lr"]))
        if score < best_score - 1e-8:
            best_score, best_epoch, stale = score, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            stale += 1
        if stale >= patience:
            break
    model.load_state_dict(best_state)
    val_prediction = predict(model, tensor_data["validation"]) * scale + meta["soh_scaler"]["min"]
    return {
        "model_state": best_state, "config": config, "seed": seed, "best_epoch": best_epoch,
        "validation_RMSE": best_score, "scaler": meta,
        "parameter_count": sum(p.numel() for p in model.parameters()),
    }, history, val_prediction
