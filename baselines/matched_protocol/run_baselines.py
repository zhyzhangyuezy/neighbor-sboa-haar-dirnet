"""Match the nine baseline protocols to the sealed direct SOH main model."""

import argparse
import asyncio
from concurrent.futures import ProcessPoolExecutor
import csv
import importlib.util
import json
import multiprocessing
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch


ROOT = Path(__file__).resolve().parent
CMP = ROOT.parent
PROJECT = CMP.parent
SELECTIONS = PROJECT / "results/baselines"
SOURCES = {
    "Ridge": Path(__file__).resolve(),
    **{model: CMP / model / "direct_soh/model.py"
       for model in ("Transformer", "BiLSTM", "GRU", "LSTM", "CNN", "DLinear", "TimeXer", "TimeFilter")},
}


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


baseline = load("paired_bilstm", SOURCES["BiLSTM"])
direct = baseline.direct
trainer, search = direct.trainer, direct.search
COMMON_AXES = ("lookback", "batch_size", "augmentation_fraction", "dropout", "lr", "weight_decay")
DISCRETE_AXES = {"lookback", "batch_size", "augmentation_fraction", "hidden", "layers", "kernel", "norm_first"}
CELLS = search.BATTERIES
BUDGET = direct.POPULATION * (1 + 2 * direct.GENERATIONS)


def identity_hi(window, _scale):
    return window


def adapter(name):
    if name == "Ridge":
        return RidgePredictor
    module = baseline if name == "BiLSTM" else load("paired_adapter", SOURCES[name])
    if name in ("GRU", "CNN", "DLinear", "TimeXer", "TimeFilter"):
        # Keep the model's architecture while applying the shared input scaling.
        module.search.scale_hi = identity_hi
    return getattr(module, "Direct" + name)


def search_settings(name, main_protocol):
    shared, defaults = main_protocol["space"], main_protocol["base"]
    if name == "Ridge":
        return {"lookback": shared["lookback"], "augmentation_fraction": shared["augmentation_fraction"],
                "weight_decay": [1e-6, 1e4]}, {
                    "lookback": defaults["lookback"],
                    "augmentation_fraction": defaults["augmentation_fraction"], "weight_decay": .01}
    space = {key: shared[key] for key in COMMON_AXES}
    base = {key: defaults[key] for key in COMMON_AXES}
    if name == "DLinear":
        space.pop("dropout")
        base.pop("dropout")
        space["kernel"], base["kernel"] = [3, 5, 7], 3
    else:
        space["hidden"], base["hidden"] = shared["width"], defaults["width"]
        space["layers"], base["layers"] = shared["depth"], defaults["depth"]
        if name == "Transformer":
            space["norm_first"], base["norm_first"] = [False, True], True
    return space, base


def neural_model(factory, name):
    def create(cfg):
        params = dict(cfg, hi_scale=1.0)
        if name == "Transformer":
            params.update(heads=4, ff_dim=2 * cfg["hidden"])
        if name in ("BiLSTM", "GRU", "LSTM") and cfg["layers"] == 1:
            params["dropout"] = 0.0
        model = factory(params)
        if name in ("BiLSTM", "GRU", "LSTM") and cfg["layers"] == 1:
            # PyTorch recurrent dropout requires multiple recurrent layers.
            model.readout_dropout = torch.nn.Dropout(cfg["dropout"])
            head = model.output if name == "LSTM" else model.head
            head.register_forward_pre_hook(lambda _head, inputs: (model.readout_dropout(inputs[0]),))
        return model
    return create


class RidgePredictor(torch.nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.register_buffer("coefficients", torch.zeros(cfg["lookback"] * 11, dtype=torch.float64))
        self.register_buffer("intercept", torch.zeros((), dtype=torch.float64))

    def forward(self, window, _unused):
        return window.flatten(1).double() @ self.coefficients + self.intercept


def fit_ridge(raw, cfg, seed, _epochs, _patience):
    torch.manual_seed(seed)
    data, scaler = direct.make_data(raw, cfg)
    blocks = trainer.tensors(data)
    train = blocks["train"]
    x, _, y = direct.train_batch(train["trend"], train["detail"], train["y"].reshape(-1, 1),
                                 cfg["augmentation_fraction"], scaler["soh"])
    a, b = x.flatten(1).double().numpy(), y.flatten().double().numpy()
    x_mean, y_mean = a.mean(axis=0), b.mean()
    u, singular, vt = np.linalg.svd(a - x_mean, full_matrices=False)
    coefficient = vt.T @ (singular / (singular**2 + cfg["weight_decay"]) * (u.T @ (b - y_mean)))
    model = RidgePredictor(cfg)
    model.coefficients.copy_(torch.from_numpy(coefficient))
    model.intercept.fill_(float(y_mean - x_mean @ coefficient))
    prediction = direct.predict_soh(model, blocks["validation"], scaler)
    score = trainer.metrics(data["validation"]["actual"], prediction)["RMSE"]
    history = [dict(epoch=1, fit_RMSE=float(np.sqrt(np.mean((model(x, None).numpy() - b)**2)))
                    * scaler["soh"]["scale"],
                    validation_RMSE=score)]
    return dict(model_state=model.state_dict(), config=cfg, seed=seed, best_epoch=1,
                validation_RMSE=score, scaler=scaler, parameter_count=len(coefficient) + 1), history, prediction


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def prepare(name, main_protocol, seal_hash, output):
    space, base = search_settings(name, main_protocol)
    source_path = SOURCES[name]
    protocol = {key: main_protocol[key] for key in
                ("data_sha256", "features", "target", "epochs", "patience", "augmentation", "soh_normalization",
                 "population", "generations", "budget", "search_seed", "train_seeds", "device")}
    protocol.update(model=name, space=space, base=dict(base, normalize_soh=True, alpha=None, method="none"),
                    search_algorithm="Neighbor-SBOA, identical hunting, escape and duplicate replacement code",
                    selection="Measured validation RMSE only. Base plus top three non-base at seed 17, "
                              "refit with seeds 29 and 43. Select by mean RMSE, then retain the best checkpoint.",
                    input_scaling="Training-only HI min-max, no feature clipping, extra centering, scaling or masking",
                    fit="Single closed-form solve with one training augmentation draw per window" if name == "Ridge"
                        else "Shared MSE-only AdamW trainer, scheduler and early stopping",
                    test_policy="Only train/validation prefix passed to workers. All 36 selections sealed before testing.",
                    refinement_fits=8, main_seal_sha256=seal_hash, torch=str(torch.__version__), numpy=np.__version__,
                    source_sha256=trainer.digest(Path(__file__)), adapter_sha256=trainer.digest(source_path))
    path = output / "protocol.json"
    if path.exists():
        saved = search.read_json(path)
        assert saved == protocol, path
    else:
        search.atomic_json(path, protocol)
    return protocol, trainer.digest(path)


async def search_cells(prefix, roots, workers, protocol, digest):
    with ProcessPoolExecutor(max_workers=workers, initializer=search.init_worker,
                             mp_context=multiprocessing.get_context("fork")) as pool:
        fits = search.Fits(pool, prefix)

        async def search_cell(battery):
            cfg = protocol["base"].copy()
            row = await search.search(fits, battery, direct.REPLICATE, search.NEIGHBOR, cfg, digest)
            assert row["distinct_fits"] == BUDGET and row["refinement_fits"] == 8
            result = direct.select_single_model(roots, row)
            selected = result["selected"]
            cached = torch.load(roots / selected["path"], weights_only=True, map_location="cpu")
            path = roots / "checkpoints" / f"{battery}.pt"
            temp = path.with_suffix(".tmp")
            torch.save(cached["checkpoint"], temp)
            temp.replace(path)
            trainer.write_csv(path.with_suffix(".csv"), cached["history"])
            selected.update(path=str(path.relative_to(roots)), sha256=trainer.digest(path))
            print(f"{protocol['model']} {battery}: validation RMSE "
                  f"{100 * result['selected']['validation_rmse']:.4f}%", flush=True)
            return result

        return await asyncio.gather(*(search_cell(b) for b in CELLS))


def records_for_evaluation(output, protocol_hash):
    seal = search.read_json(output / "selection.json")
    assert seal["protocol_sha256"] == protocol_hash and not seal["test_used_for_selection"]
    entries = seal["results"]
    assert [row["battery"] for row in entries] == list(CELLS)
    assert all(row["distinct_fits"] == BUDGET and row["refinement_fits"] == 8 for row in entries)
    return {row["battery"]: row["selected"] for row in entries}


def run(args):
    name = args.model
    if args.phase == "evaluate":
        from evaluate_baselines import evaluate

        evaluate(name, args.output_dir, baseline_root=SELECTIONS)
        return
    main_protocol, _, seal_hash = baseline.load_reference()
    output = (args.output_dir or PROJECT / "runs/baseline_search").resolve() / name
    output.mkdir(parents=True, exist_ok=True)
    protocol, digest = prepare(name, main_protocol, seal_hash, output)
    factory = adapter(name)
    # Baseline adapters may reimport this search module under the same name.
    sys.modules[search.__name__] = search
    if name != "Ridge":
        factory = neural_model(factory, name)
    search.ROOT = output
    trainer.SPACE = protocol["space"]
    trainer.DISCRETE = [key for key in trainer.SPACE if key in DISCRETE_AXES]
    search.POPULATION, search.GENERATIONS, search.BUDGET = direct.POPULATION, direct.GENERATIONS, BUDGET
    search.EPOCHS, search.PATIENCE = protocol["epochs"], protocol["patience"]
    search.TRAIN_SEEDS = tuple(protocol["train_seeds"])
    trainer.fit = fit_ridge if name == "Ridge" else direct.fit_direct
    prefix = {}
    for battery, cycles, splits, values in trainer.read_batteries(direct.SOURCE, trainer.RAW_HI):
        keep = splits < 2
        prefix[battery] = cycles[keep], splits[keep], values[keep]
        (output / "checkpoints" / battery).mkdir(parents=True, exist_ok=True)
    with (patch.object(trainer, "decompose", baseline.raw_window),
          patch.object(direct, "DirectSOHDIRNet", factory)):
        results = asyncio.run(search_cells(prefix, output, args.workers, protocol, digest))
    search.atomic_json(output / "selection.json",
                       dict(results=results, protocol_sha256=digest, test_used_for_selection=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=SOURCES)
    parser.add_argument("--phase", choices=("search", "evaluate"), default="search")
    parser.add_argument("--output-dir", type=Path, help="Parent directory for fresh search results or evaluation outputs.")
    parser.add_argument("--workers", type=int, default=min(8, len(os.sched_getaffinity(0))))
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
