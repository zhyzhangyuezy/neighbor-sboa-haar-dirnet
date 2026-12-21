"""Train the Neighbor-SBOA EMA DIR-Net with an absolute SOH readout."""

import argparse
import asyncio
from concurrent.futures import ProcessPoolExecutor
import copy
import importlib.util
import json
import math
import multiprocessing
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
SOURCE = PROJECT / "data/calce_soh.csv"
SEARCH_SOURCE = PROJECT / "neighbor_sboa" / "search.py"
spec = importlib.util.spec_from_file_location("neighbor_search", SEARCH_SOURCE)
search = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = search
spec.loader.exec_module(search)
trainer = search.original
from dirnet_soh_model import BatteryDIRNet


SPACE = {
    "lookback": [2, 4, 6, 8, 12, 16],
    "width": [8, 16, 24],
    "depth": [1, 2],
    "kan_hidden": [4, 8, 16],
    "batch_size": [32, 64, 128],
    "augmentation_fraction": [0.0, 0.60, 0.85, 0.95],
    "alpha": [0.12, 0.95],
    "dropout": [0.0, 0.08],
    "lr": [0.0005, 0.006],
    "weight_decay": [0.000001, 0.001],
}
BASE = dict(lookback=6, width=16, depth=1, kan_hidden=8, batch_size=64,
            augmentation_fraction=0.85, alpha=0.5, dropout=0.02, lr=0.002, weight_decay=0.00002,
            method="ema", rank=4, heads=2, kernel=3, ar_skip=False)
POPULATION, GENERATIONS, EPOCHS, PATIENCE = 8, 3, 120, 24
REPLICATE = 51473
LOWEST_AUGMENTATION_SCALE = 0.13


class DirectSOHDIRNet(BatteryDIRNet):
    """Map the EMA branch representations directly to next-observation SOH."""

    def __init__(self, config):
        keys = ("lookback", "width", "rank", "heads", "dropout", "depth", "kernel", "kan_hidden")
        super().__init__(channels=11, ar_skip=False, **{key: config[key] for key in keys})
        torch.nn.init.constant_(self.output.bias, 0.5)

    def forward(self, trend, detail):
        hi = trend[:, :, :-1]
        trend_input = torch.cat((hi - hi[:, -1:, :], trend[:, :, -1:]), dim=-1)
        t = F.gelu(self.trend_project(trend_input))
        t = self.trend_norm(t + self.attention(t))
        t = (t + self.memory(t))[:, -1]
        d = self.convolutions(F.gelu(self.detail_project(detail)))[:, -1]
        gate = self.gate(torch.cat((t, d), dim=-1)).sigmoid()
        fused = gate * t + (1 - gate) * d
        return self.output(self.kan(fused))


def make_data(raw, config, *, test_allowed=False):
    cycles, splits, values = raw
    train = values[splits == 0]
    train_hi = train[:, :-1]
    minimum = train_hi.min(axis=0)
    span = np.ptp(train_hi, axis=0)
    scale = np.where(span > 0, span, 1.0)
    features = values.copy()
    features[:, :-1] = (features[:, :-1] - minimum) / scale
    scaler = dict(minimum=minimum.tolist(), scale=scale.tolist())
    if config.get("normalize_soh"):
        train_min = float(train[:, -1].min())
        train_max = float(train[:, -1].max())
        # Use the bounds of the allowed scaling factors on the training block.
        soh_min = min(train_min, LOWEST_AUGMENTATION_SCALE * train_min)
        soh_max = max(train_max, LOWEST_AUGMENTATION_SCALE * train_max)
        soh_scale = soh_max - soh_min or 1.0
        scaler["soh"] = dict(minimum=soh_min, scale=soh_scale)
        features[:, -1] = (features[:, -1] - soh_min) / soh_scale
    data = {}
    lookback = config["lookback"]
    for split_id, name in enumerate(("train", "validation", "test") if test_allowed else ("train", "validation")):
        targets = np.flatnonzero(splits == split_id)
        targets = targets[targets >= lookback]
        idx = targets[:, None] + np.arange(-lookback, 0)
        assert np.all(cycles[idx] < cycles[targets, None])
        trend, detail = trainer.decompose(features[idx], method="ema", alpha=config["alpha"])
        data[name] = dict(trend=trend.astype(np.float32), detail=detail.astype(np.float32),
                          y=features[targets, -1].astype(np.float32),
                          actual=values[targets, -1], origin=cycles[idx[:, -1]], target=cycles[targets])
    return data, scaler


def train_batch(x, z, y, fraction, soh_scaler=None):
    if fraction == 0:
        return x, z, y
    factor = torch.empty(len(y), 1).uniform_(LOWEST_AUGMENTATION_SCALE, 1.0)
    selected = torch.rand(len(y), 1) < fraction
    factor.masked_fill_(~selected, 1.0)
    # For a normalized value u, scaling the raw value before normalization yields
    # factor * u + (factor - 1) * minimum / scale. The offset cancels in the EMA residual.
    x[:, :, -1] *= factor
    z[:, :, -1] *= factor
    y = y * factor
    if soh_scaler is not None:
        offset = (factor - 1) * (soh_scaler["minimum"] / soh_scaler["scale"])
        x[:, :, -1] += offset
        y += offset
    return x, z, y


def predict_soh(model, split, scaler):
    prediction = trainer.predict(model, split)
    if (soh_scaler := scaler.get("soh")) is not None:
        prediction = prediction.astype(np.float64) * soh_scaler["scale"] + soh_scaler["minimum"]
    return prediction


def fit_direct(raw, config, seed, epochs, patience):
    torch.manual_seed(seed)
    data, scaler = make_data(raw, config)
    soh_scaler = scaler.get("soh")
    loss_scale = soh_scaler["scale"] if soh_scaler is not None else 1.0
    tensors = trainer.tensors(data)
    train = tensors["train"]
    target = train["y"].reshape(-1, 1)
    validation = data["validation"]["actual"]
    model = DirectSOHDIRNet(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=8, factor=0.5)
    best_score, best_epoch, history = math.inf, 0, []
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        for batch in torch.randperm(len(target)).split(config["batch_size"]):
            x, z, y = train_batch(train["trend"][batch], train["detail"][batch], target[batch],
                                  config["augmentation_fraction"], soh_scaler)
            optimizer.zero_grad(set_to_none=True)
            loss = F.mse_loss(model(x, z), y)
            if not torch.isfinite(loss):
                raise ValueError("Non-finite direct SOH training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            loss_sum += loss.item() * len(batch)
        prediction = predict_soh(model, tensors["validation"], scaler)
        score = trainer.metrics(validation, prediction)["RMSE"]
        scheduler.step(score)
        history.append(dict(epoch=epoch, fit_RMSE=math.sqrt(loss_sum / len(target)) * loss_scale,
                            validation_RMSE=score, lr=optimizer.param_groups[0]["lr"]))
        if score < best_score:
            best_score, best_epoch, best_prediction = score, epoch, prediction
            best_state = copy.deepcopy(model.state_dict())
        if epoch - best_epoch >= patience:
            break
    checkpoint = dict(model_state=best_state, config=config, seed=seed, best_epoch=best_epoch,
                      validation_RMSE=best_score, scaler=scaler,
                      parameter_count=sum(p.numel() for p in model.parameters()))
    return checkpoint, history, best_prediction


async def run_search(raw, workers, protocol_hash, base):
    with ProcessPoolExecutor(max_workers=workers, initializer=search.init_worker,
                             mp_context=multiprocessing.get_context("fork")) as pool:
        fits = search.Fits(pool, raw)
        return await asyncio.gather(*(
            search.search(fits, battery, REPLICATE, search.NEIGHBOR, base, protocol_hash)
            for battery in sorted(raw)
        ))


def select_single_model(out, search_record):
    folder = out / "search" / search_record["battery"] / str(REPLICATE) / search.NEIGHBOR
    fits = search.read_json(folder / "fit_records.json")
    shortlist = {search.key(option["config"]) for option in search_record["shortlist"]}
    groups = {key: [fit for fit in fits if search.key(fit["config"]) == key] for key in sorted(shortlist)}
    assert all(sorted(fit["seed"] for fit in group) == list(search.TRAIN_SEEDS) for group in groups.values())
    ranked = min(groups.values(), key=lambda group: np.mean([fit["validation_rmse"] for fit in group]))
    best = min(ranked, key=lambda fit: (fit["validation_rmse"], fit["seed"]))
    selected = dict(best, sha256=trainer.digest(out / best["path"]),
                    mean_validation_rmse=float(np.mean([fit["validation_rmse"] for fit in ranked])))
    return dict(battery=search_record["battery"], distinct_fits=search_record["distinct_fits"],
                refinement_fits=search_record["refinement_fits"], selected=selected)


def evaluate(out, records, data_hash):
    assert trainer.digest(SOURCE) == data_hash
    choices = {row["battery"]: row["selected"] for row in records}
    scores, points, configs = [], [], []
    for battery, cycles, splits, values in trainer.read_batteries(SOURCE, trainer.RAW_HI):
        selected = choices[battery]
        cfg = selected["config"]
        data, scaler = make_data((cycles, splits, values), cfg, test_allowed=True)
        tensors = trainer.tensors(data)
        path = out / selected["path"]
        assert trainer.digest(path) == selected["sha256"]
        stored = torch.load(path, weights_only=True, map_location="cpu")["checkpoint"]
        assert stored["config"] == cfg and stored["scaler"] == scaler
        model = DirectSOHDIRNet(cfg)
        model.load_state_dict(stored["model_state"])
        assert model.short_history is None
        configs.append(dict(battery=battery, seed=selected["seed"], best_epoch=stored["best_epoch"],
                            validation_RMSE_pp=100 * selected["validation_rmse"], **cfg))
        for name, split_id in (("validation", 1), ("test", 2)):
            subset = data[name]
            assert np.all(subset["origin"] < subset["target"])
            np.testing.assert_array_equal(subset["target"], cycles[splits == split_id])
            actual = subset["actual"]
            predicted = predict_soh(model, tensors[name], stored["scaler"])
            metrics = trainer.metrics(actual, predicted)
            if name == "validation":
                np.testing.assert_allclose(metrics["RMSE"], selected["validation_rmse"], atol=2e-7, rtol=0)
            scores.append(dict(battery=battery, split=name, **metrics))
            points.extend(dict(battery=battery, split=name, origin_cycle=int(o), target_cycle=int(t),
                               measured_soh=float(y), predicted_soh=float(p))
                          for o, t, y, p in zip(subset["origin"], subset["target"], actual, predicted, strict=True))
        print(f"{battery} validation={scores[-2]['RMSE_pp']:.4f} test={scores[-1]['RMSE_pp']:.4f} pp "
              f"seed={selected['seed']} L={cfg['lookback']} aug={cfg['augmentation_fraction']}", flush=True)
    trainer.write_csv(out / "metrics.csv", scores)
    trainer.write_csv(out / "predictions.csv", points)
    trainer.write_csv(out / "selected_parameters.csv", configs)
    plot(out, points, choices)


def plot(out, points, choices):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(10, 6.2), layout="constrained")
    for label, ax, battery in zip("abcd", axes.flat, choices, strict=True):
        rows = [row for row in points if row["battery"] == battery and row["split"] == "test"]
        cycles = [row["target_cycle"] for row in rows]
        ax.plot(cycles, [100 * row["measured_soh"] for row in rows], color="#292929", lw=1.4,
                label="Measured SOH")
        ax.plot(cycles, [100 * row["predicted_soh"] for row in rows], color="#126a9a", lw=1.35,
                ls="--", label="Neighbor-SBOA–EMA–DIR-Net (direct)")
        ax.set(title=f"({label}) {battery}", xlabel="Target cycle", ylabel="SOH (%)")
        ax.grid(axis="y", alpha=0.22)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=2, frameon=False)
    fig.savefig(out / "soh_forecasts.png", dpi=250)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=PROJECT / "runs/ema_search")
    parser.add_argument("--workers", type=int, default=min(4, len(os.sched_getaffinity(0))))
    args = parser.parse_args()
    if not 1 <= args.workers <= len(os.sched_getaffinity(0)):
        parser.error("--workers must be within the available CPU count")
    out = args.output_dir.resolve()
    if out.is_relative_to(PROJECT / "results"):
        parser.error("Choose an output directory outside the bundled results directory.")
    out.mkdir(parents=True, exist_ok=True)
    search.ROOT = out
    space = dict(SPACE, augmentation_fraction=[fraction for fraction in SPACE["augmentation_fraction"] if fraction > 0])
    base = dict(BASE, normalize_soh=True)
    trainer.SPACE = space
    trainer.DISCRETE = list(SPACE)[:6]
    trainer.fit = fit_direct
    search.POPULATION, search.GENERATIONS = POPULATION, GENERATIONS
    search.BUDGET = POPULATION * (1 + 2 * GENERATIONS)
    search.EPOCHS, search.PATIENCE = EPOCHS, PATIENCE
    data_hash = trainer.digest(SOURCE)
    protocol = dict(model="Neighbor-SBOA–EMA–DIR-Net", features=[*trainer.RAW_HI, "historical SOH"],
                    target="Next observed absolute SOH, expressed as a ratio.", epochs=EPOCHS, patience=PATIENCE,
                    data_sha256=data_hash, source_sha256=trainer.digest(Path(__file__)),
                    neighbor_sha256=trainer.digest(SEARCH_SOURCE),
                    backbone_sha256=trainer.digest(PROJECT / "sboa/models/dirnet_soh_model.py"),
                    population=POPULATION, generations=GENERATIONS, budget=search.BUDGET,
                    search_seed=REPLICATE, train_seeds=list(search.TRAIN_SEEDS), torch=str(torch.__version__),
                    numpy=np.__version__, device="cpu", space=space, base=base,
                    selection="Rank shortlisted configurations by mean validation RMSE over three training seeds, "
                              "then select one checkpoint using validation RMSE.",
                    augmentation="Training only: scale the history and label SOH together by a factor "
                                 f"uniformly drawn from [{LOWEST_AUGMENTATION_SCALE}, 1.0] for the selected fraction.",
                    soh_normalization="Per-cell min-max after scaling, with bounds derived from the training block "
                                      "and the full range of augmentation factors. The same unclipped transformation "
                                      "applies to history and targets in all splits. Validation and test use measured "
                                      "SOH and predictions are transformed back to capacity ratios for metrics.",
                    test_policy="Mask test feature and label values before fitting and validation. "
                                "Load unmasked test data after all choices are sealed.")
    path = out / "protocol.json"
    if path.exists() and search.read_json(path) != protocol:
        parser.error("Existing result directory has a different protocol. Use a new --output-dir.")
    search.atomic_json(path, protocol)
    masked = {}
    for battery, cycles, splits, values in trainer.read_batteries(SOURCE, trainer.RAW_HI):
        values[splits == 2] = values[splits == 0][-1]
        masked[battery] = cycles, splits, values
        (out / "checkpoints" / battery).mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    protocol_hash = trainer.digest(path)
    records = [select_single_model(out, row)
               for row in asyncio.run(run_search(masked, args.workers, protocol_hash, base))]
    search.atomic_json(out / "selection.json", dict(results=records, protocol_sha256=protocol_hash,
                       test_used_for_selection=False, search_seconds=time.perf_counter() - start))
    search.init_worker()
    evaluate(out, records, data_hash)


if __name__ == "__main__":
    main()
