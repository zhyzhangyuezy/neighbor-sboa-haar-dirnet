import argparse
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

import run_baselines as run


def evaluate(name, output_dir=None, *, baseline_root=run.SELECTIONS):
    trainer, direct, search = run.trainer, run.direct, run.search
    paths = {model: baseline_root / model for model in run.SOURCES}
    all_selections = {}
    for model, folder in paths.items():
        all_selections[model] = run.records_for_evaluation(folder, trainer.digest(folder / "protocol.json"))
    main_protocol, _, seal_hash = run.baseline.load_reference()
    output = paths[name]
    protocol, _ = run.prepare(name, main_protocol, seal_hash, output)
    reference = {(r["battery"], r["split"], int(r["target_cycle"])): r
                 for r in run.read_rows(run.baseline.RESULTS / "predictions.csv")}
    search.init_worker()
    factory = run.adapter(name)
    sys.modules[search.__name__] = search
    if name != "Ridge":
        factory = run.neural_model(factory, name)
    points, metrics = [], []
    for battery, cycles, splits, values in trainer.read_batteries(direct.SOURCE, trainer.RAW_HI):
        selected = all_selections[name][battery]
        path = output / selected["path"]
        assert trainer.digest(path) == selected["sha256"]
        ck = torch.load(path, weights_only=True, map_location="cpu")
        cfg = ck["config"]
        assert cfg == selected["config"]
        assert cfg["normalize_soh"] and cfg["lookback"] in protocol["space"]["lookback"]
        with patch.object(trainer, "decompose", run.baseline.raw_window):
            data, scaler = direct.make_data((cycles, splits, values), cfg, test_allowed=True)
        assert scaler == ck["scaler"]
        model = factory(cfg)
        model.load_state_dict(ck["model_state"])
        inputs = trainer.tensors(data)
        for split, split_id in (("validation", 1), ("test", 2)):
            part = data[split]
            idx = np.flatnonzero(splits == split_id)
            np.testing.assert_array_equal(part["target"], cycles[idx])
            np.testing.assert_array_equal(part["origin"], cycles[idx - 1])
            aligned = [reference.pop((battery, split, int(c))) for c in part["target"]]
            np.testing.assert_array_equal(part["actual"], [float(row["measured_soh"]) for row in aligned])
            np.testing.assert_array_equal(part["origin"], [int(row["origin_cycle"]) for row in aligned])
            estimates = direct.predict_soh(model, inputs[split], scaler)
            assert np.isfinite(estimates).all()
            scores = trainer.metrics(part["actual"], estimates)
            if split == "validation":
                np.testing.assert_allclose(scores["RMSE"], ck["validation_RMSE"], atol=2e-7, rtol=0)
            metrics.append(dict(battery=battery, split=split, model=name, **scores))
            points.extend(dict(battery=battery, split=split, origin_cycle=int(o), target_cycle=int(c),
                               measured_soh=float(y), predicted_soh=float(p))
                          for o, c, y, p in zip(part["origin"], part["target"], part["actual"], estimates, strict=True))
    assert not reference
    assert sum(row["split"] == "test" for row in points) == 752
    destination = (output_dir or run.PROJECT / "runs/baseline_evaluation") / name
    destination.mkdir(parents=True, exist_ok=True)
    trainer.write_csv(destination / "metrics.csv", metrics)
    trainer.write_csv(destination / "predictions.csv", points)
    print(name, "test targets 752", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=run.SOURCES)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--baseline-root", type=Path, default=run.SELECTIONS)
    args = parser.parse_args()
    evaluate(args.model, args.output_dir, baseline_root=args.baseline_root)
