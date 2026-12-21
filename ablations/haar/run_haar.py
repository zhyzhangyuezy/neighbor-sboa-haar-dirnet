"""Evaluate or retrain Haar DIR-Net and its architectural ablations."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import importlib.util
import multiprocessing
import os
from pathlib import Path
from shutil import copyfile
from unittest.mock import patch

import numpy as np
import torch

import wavelet_comparison as wavelet


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PROJECT = ROOT.parent
direct, trainer, search = wavelet.direct, wavelet.trainer, wavelet.search
BASE_MODEL = direct.DirectSOHDIRNet
BASE_BATCH = direct.train_batch
NO_DCC = PROJECT / "results/haar_dcc_pair"
PUBLISHED = PROJECT / "results/haar_ablation"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


single = load("single_ablation", "components/variants.py")
dual = load("dual_ablation", "no_ema/direct_soh/fusion_and_readout/variants.py")
trend = load("trend_ablation", "trend_only/direct_soh/model.py")
detail = load("detail_ablation", "detail_only/direct_soh/model.py")


def raw_both(window, **_):
    return window, window


def raw_trend(window, **_):
    return window, np.zeros_like(window)


def raw_detail(window, **_):
    return np.zeros_like(window), window


def raw_both_batch(x, z, y, fraction, scaler):
    x, z, y = BASE_BATCH(x, z, y, fraction, scaler)
    z[:, :, -1] = x[:, :, -1]
    return x, z, y


def raw_detail_batch(x, z, y, fraction, scaler):
    z, x, y = BASE_BATCH(z, x, y, fraction, scaler)
    return x, z, y


HAAR = partial(wavelet.haar, level=1)
VARIANTS = {
    "full": (BASE_MODEL, {}, HAAR, BASE_BATCH),
    "no_wavelet": (BASE_MODEL, {}, raw_both, raw_both_batch),
    "no_dcc": (wavelet.WaveletDIRNet, {}, HAAR, BASE_BATCH),
    **{name: (single.SingleAblation, {}, HAAR, BASE_BATCH)
       for name in single.NEW_VARIANTS if name != "no_dcc"},
    "trend_only": (trend.TrendOnlyDIRNet, {}, HAAR, BASE_BATCH),
    "detail_only": (detail.FluctuationOnlyDIRNet, {}, HAAR, BASE_BATCH),
    "raw_dtam": (trend.TrendOnlyDIRNet, {}, raw_trend, BASE_BATCH),
    "raw_dcc": (detail.FluctuationOnlyDIRNet, {}, raw_detail, raw_detail_batch),
    **{f"raw_{fusion}_{head}": (dual.DirectDualBranchVariant, {"fusion": fusion, "head": head},
                              raw_both, raw_both_batch)
       for fusion, head, _ in dual.VARIANTS.values()},
}


def fit(out, variant, cell, seed, raw, config, epochs, patience):
    model, extra, decompose, batch = VARIANTS[variant]
    settings = dict(config, variant=variant, **extra)
    if decompose is not HAAR:
        del settings["haar_level"]
        settings["method"] = "none"
    with (patch.object(direct, "DirectSOHDIRNet", model),
          patch.object(trainer, "decompose", decompose),
          patch.object(direct, "train_batch", batch)):
        checkpoint, history, _ = direct.fit_direct(raw, settings, seed, epochs, patience)
    path = out / "checkpoints" / variant / f"{cell}_{seed}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, path)
    trainer.write_csv(path.with_suffix(".csv"), history)
    return record(out, variant, cell, seed, path)


def record(out, variant, cell, seed, path):
    return dict(variant=variant, battery=cell, seed=seed, checkpoint=str(path.relative_to(out)),
                checkpoint_sha256=trainer.digest(path))


def existing(out, directory, row, variant):
    source = directory / row["checkpoint"]
    assert trainer.digest(source) == row["checkpoint_sha256"]
    path = out / "checkpoints" / variant / source.name
    path.parent.mkdir(parents=True, exist_ok=True)
    copyfile(source, path)
    return record(out, variant, row["battery"], row["seed"], path)


def evaluate(source, out):
    protocol_path = source / "protocol.json"
    protocol = search.read_json(protocol_path)
    seal = search.read_json(source / "selection.json")
    assert trainer.digest(protocol_path) == seal["protocol_sha256"]
    assert trainer.digest(direct.SOURCE) == protocol["data_sha256"]
    assert not seal["test_used_for_checkpoint_selection"]
    raw = {row[0]: row[1:] for row in trainer.read_batteries(direct.SOURCE, trainer.RAW_HI)}
    scores, points, gates = [], [], []
    for row in seal["checkpoints"]:
        variant, cell, seed = (row[key] for key in ("variant", "battery", "seed"))
        path = source / row["checkpoint"]
        assert trainer.digest(path) == row["checkpoint_sha256"]
        ck = torch.load(path, weights_only=True, map_location="cpu")
        assert ck["seed"] == seed
        model_class, _, decompose, _ = VARIANTS[variant]
        with patch.object(trainer, "decompose", decompose):
            data, scaler = direct.make_data(raw[cell], ck["config"], test_allowed=True)
        assert scaler == ck["scaler"]
        model = model_class(ck["config"])
        model.load_state_dict(ck["model_state"])
        blocks = trainer.tensors(data)
        cycles, splits, _ = raw[cell]
        for split, split_id in (("validation", 1), ("test", 2)):
            part = data[split]
            idx = np.flatnonzero(splits == split_id)
            np.testing.assert_array_equal(part["target"], cycles[idx])
            np.testing.assert_array_equal(part["origin"], cycles[idx-1])
            values = []
            if variant == "full":
                hook = model.gate.register_forward_hook(lambda _m, _i, o: values.append(o.sigmoid().mean(1).numpy()))
            prediction = direct.predict_soh(model, blocks[split], scaler)
            if variant == "full":
                hook.remove()
                gates.extend(dict(battery=cell, seed=seed, split=split, target_cycle=int(c), gate=float(g))
                             for c,g in zip(part["target"],np.concatenate(values),strict=True))
            assert np.isfinite(prediction).all()
            score = trainer.metrics(part["actual"], prediction)
            if split == "validation":
                np.testing.assert_allclose(score["RMSE"],ck["validation_RMSE"],rtol=0,atol=2e-7)
            scores.append(dict(variant=variant,battery=cell,seed=seed,split=split,**score))
            points.extend(dict(variant=variant,battery=cell,seed=seed,split=split,origin_cycle=int(o),target_cycle=int(t),
                               measured_soh=float(y),predicted_soh=float(p))
                          for o,t,y,p in zip(part["origin"],part["target"],part["actual"],prediction,strict=True))
    out.mkdir(parents=True, exist_ok=True)
    trainer.write_csv(out / "metrics.csv", scores)
    trainer.write_csv(out / "predictions.csv", points)
    trainer.write_csv(out / "gate_values.csv", gates)
    summary = []
    for variant in VARIANTS:
        test = [r for r in scores if r["variant"] == variant and r["split"] == "test"]
        assert sum(r["n"] for r in test) == 752 * len(protocol["seeds"])
        per_cell = {cell: float(np.mean([r["RMSE_pp"] for r in test if r["battery"] == cell])) for cell in raw}
        summary.append(dict(variant=variant,**per_cell,mean_RMSE_pp=float(np.mean(list(per_cell.values())))))
    trainer.write_csv(out / "test_rmse.csv",summary)
    print([(row["variant"],row["mean_RMSE_pp"]) for row in summary],flush=True)


def retrain(out, workers, refit_controls):
    config_file = NO_DCC / "protocol.json"
    prior = search.read_json(config_file)
    selection = search.read_json(NO_DCC / "validation_selection.json")
    assert trainer.digest(config_file) == selection["protocol_sha256"]
    assert trainer.digest(direct.SOURCE) == prior["data_sha256"]
    assert prior["haar_level"] == 1
    out.mkdir(parents=True,exist_ok=False)
    protocol_path = out / "protocol.json"
    search.atomic_json(protocol_path,dict(
        model="Neighbor-SBOA–Haar–DIR-Net", haar_level=1, seeds=prior["seeds"],
        data_sha256=prior["data_sha256"], prior_protocol_sha256=selection["protocol_sha256"],
        source_sha256=trainer.digest(__file__), variants=list(VARIANTS),
        epochs=prior["epochs"], patience=prior["patience"], held_out_test=True,
    ))
    configs, saved = {}, []
    kinds = {selection["selected"]:"full",selection["ablated"]:"no_dcc"}
    for row in selection["test_checkpoints"]:
        cell, seed = row["battery"],row["seed"]
        variant = kinds[row["encoder"]]
        if not refit_controls:
            saved.append(existing(out, NO_DCC, row, variant))
        path = NO_DCC / row["checkpoint"]
        assert trainer.digest(path) == row["checkpoint_sha256"]
        ck = torch.load(path, weights_only=True, map_location="cpu")
        assert ck["seed"] == seed and ck["config"]["haar_level"] == 1
        configs[variant, cell, seed] = ck["config"]
    prefix = {cell: (cycles[splits<2],splits[splits<2],values[splits<2])
              for cell,cycles,splits,values in trainer.read_batteries(direct.SOURCE,trainer.RAW_HI)}
    assert set(configs) == {(variant, cell, seed) for variant in kinds.values()
                            for cell in prefix for seed in prior["seeds"]}
    with ProcessPoolExecutor(max_workers=workers,initializer=search.init_worker,
                             mp_context=multiprocessing.get_context("fork")) as pool:
        jobs = [pool.submit(fit, out, variant, cell, seed, prefix[cell], cfg, prior["epochs"], prior["patience"])
                for variant in VARIANTS
                if refit_controls or variant not in ("full", "no_dcc")
                for (control, cell, seed), cfg in configs.items()
                if control == ("no_dcc" if variant == "no_dcc" else "full")]
        records = saved + [job.result() for job in jobs]
    search.atomic_json(out/"selection.json",dict(
        protocol_sha256=trainer.digest(protocol_path),checkpoints=records,test_used_for_checkpoint_selection=False))
    search.init_worker()
    evaluate(out, out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("evaluate", "retrain"), default="evaluate")
    parser.add_argument("--workers", type=int, default=min(4, len(os.sched_getaffinity(0))))
    parser.add_argument("--checkpoint-dir", type=Path, default=PUBLISHED,
                        help="Directory containing protocol.json, selection.json and checkpoints for evaluation.")
    parser.add_argument("--output-dir", type=Path, help="Destination for evaluation or retraining outputs.")
    parser.add_argument("--refit-controls", action="store_true",
                        help="Also retrain the full model and the no-DCC control.")
    args = parser.parse_args()
    out = (args.output_dir or PROJECT / "runs" / f"haar_{args.phase}").resolve()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if out.is_relative_to(PROJECT / "results"):
        parser.error("Choose an output directory outside the bundled results directory.")
    if args.phase == "retrain":
        retrain(out, args.workers, args.refit_controls)
    else:
        search.init_worker()
        evaluate(args.checkpoint_dir.resolve(), out)


if __name__ == "__main__":
    main()
