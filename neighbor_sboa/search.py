"""Run validation-only SBOA searches with a fixed evaluation budget."""

import asyncio
import hashlib
import importlib.util
import json
from pathlib import Path
import time

import numpy as np
import torch


ROOT = Path(__file__).resolve().parent
SBOA = ROOT.parent / "sboa"
path = SBOA / "search.py"
spec = importlib.util.spec_from_file_location("original_sboa", path)
original = importlib.util.module_from_spec(spec)
spec.loader.exec_module(original)

BASELINE, RANDOM, NEIGHBOR = "SBOA", "Random-SBOA", "Neighbor-SBOA"
METHODS = (BASELINE, RANDOM, NEIGHBOR)
BATTERIES = original.BATTERIES
SEEDS = (20261118, 20261125, 20261202, 20261209, 20261216)
TRAIN_SEEDS = original.SEEDS
POPULATION, GENERATIONS = original.POPULATION, original.UPDATES
BUDGET = (1 + 2 * GENERATIONS) * POPULATION
EPOCHS, PATIENCE = 120, 22


def key(config):
    config = {name: 0.0 if type(value) is float and value == 0 else value for name, value in config.items()}
    return json.dumps(config, sort_keys=True, separators=(",", ":"))


def atomic_json(path, obj):
    temp = path.with_suffix(".tmp")
    original.write_json(temp, obj)
    temp.replace(path)


def random_candidate(base, seen, rng):
    while True:
        point = rng.random(len(original.SPACE))
        cfg = original.decode(point, base)
        if key(cfg) not in seen:
            return point, cfg


def adjacent(point, config, seen, rng):
    candidates = []
    for dim, name in enumerate(original.DISCRETE):
        values = original.SPACE[name]
        current = values.index(config[name])
        for shifted in (current - 1, current + 1):
            if 0 <= shifted < len(values):
                candidate = dict(config, **{name: values[shifted]})
                if key(candidate) not in seen:
                    candidates.append((dim, (shifted + .5) / len(values), candidate))
    if not candidates:
        return None
    dim, coordinate, candidate = candidates[int(rng.integers(len(candidates)))]
    updated = point.copy()
    updated[dim] = coordinate
    return updated, candidate


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def init_worker():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)


def fit_one(raw, cfg, seed, path):
    if path.exists():
        stored = torch.load(path, weights_only=True, map_location="cpu")
    else:
        start, cpu_start = time.perf_counter(), time.process_time()
        checkpoint, history, prediction = original.fit(raw, cfg, seed, EPOCHS, PATIENCE)
        stored = dict(checkpoint=checkpoint, history=history,
                      validation=torch.from_numpy(prediction),
                      fit_cpu_seconds=time.process_time() - cpu_start, fit_wall_seconds=time.perf_counter() - start)
        temp = path.with_suffix(".tmp")
        torch.save(stored, temp)
        temp.replace(path)
    checkpoint = stored["checkpoint"]
    assert checkpoint["seed"] == seed and key(checkpoint["config"]) == key(cfg)
    return dict(config=cfg, seed=seed, path=str(path.relative_to(ROOT)),
                best_epoch=checkpoint["best_epoch"], epochs=len(stored["history"]),
                validation_rmse=checkpoint["validation_RMSE"], prediction=stored["validation"].numpy(),
                fit_cpu_seconds=stored["fit_cpu_seconds"], fit_wall_seconds=stored["fit_wall_seconds"])


class Fits:
    def __init__(self, pool, raw):
        self.pool = pool
        self.raw = raw
        self.requests = {}

    def submit(self, battery, cfg, seed):
        token = f"{key(cfg)}:{seed}"
        request = (battery, token)
        if request not in self.requests:
            stem = hashlib.sha256(token.encode()).hexdigest()[:24]
            path = ROOT / "checkpoints" / battery / f"{stem}.pt"
            loop = asyncio.get_running_loop()
            self.requests[request] = loop.run_in_executor(self.pool, fit_one, self.raw[battery], cfg, seed, path)
        return self.requests[request]


def search_seed(battery, replicate):
    return replicate + BATTERIES.index(battery)


async def search(fits, battery, replicate, method, base, protocol_hash):
    folder = ROOT / "search" / battery / str(replicate) / method
    folder.mkdir(parents=True, exist_ok=True)
    completed = folder / "selection.json"
    if completed.exists():
        previous = read_json(completed)
        assert previous["protocol_sha256"] == protocol_hash
        return previous
    seed = search_seed(battery, replicate)
    rng = np.random.default_rng(seed)
    substitute_rng = np.random.default_rng(np.random.SeedSequence([seed, 901]))
    base_point = original.encode(base)
    population = np.column_stack([
        (rng.permutation(POPULATION) + rng.random(POPULATION)) / POPULATION for _ in original.SPACE
    ])
    population[0] = base_point
    seen, trace = {}, []
    best, running_cpu, running_wall, n_fits = float("inf"), 0.0, 0.0, 0

    async def assess(proposals, generation, phase, incumbent=None):
        nonlocal best, running_cpu, running_wall, n_fits
        queued = []
        for bird, point in enumerate(np.clip(proposals, 0, 1)):
            cfg = base.copy() if np.array_equal(point, base_point) else original.decode(point, base)
            if phase == "budget_top_up":
                point, cfg = random_candidate(base, seen, substitute_rng)
            proposed = cfg
            duplicate = key(cfg) in seen
            action = "cached" if duplicate else "direct"
            if duplicate and method == NEIGHBOR:
                replacement = adjacent(point, cfg, seen, substitute_rng)
                if replacement is None:
                    point, cfg = random_candidate(base, seen, substitute_rng)
                    action = "uniform_fallback"
                else:
                    point, cfg = replacement
                    action = "adjacent"
            elif duplicate and method == RANDOM:
                point, cfg = random_candidate(base, seen, substitute_rng)
                action = "uniform_replacement"
            identity = key(cfg)
            new_fit = identity not in seen
            if new_fit:
                seen[identity] = fits.submit(battery, cfg, TRAIN_SEEDS[0])
            queued.append((bird, point, cfg, proposed, duplicate, action, new_fit, seen[identity]))

        results = await asyncio.gather(*(entry[-1] for entry in queued))
        actual_positions, scores = [], []
        for entry, row in zip(queued, results, strict=True):
            bird, point, cfg, proposed, duplicate, action, new_fit, _ = entry
            score = row["validation_rmse"]
            best = min(best, score)
            n_fits += int(new_fit)
            running_cpu += row["fit_cpu_seconds"] if new_fit else 0
            running_wall += row["fit_wall_seconds"] if new_fit else 0
            scores.append(score)
            actual_positions.append(point)
            trace.append(dict(
                step=len(trace) + 1, generation=generation, phase=phase, bird=bird, action=action,
                duplicate=duplicate, proposed_config=proposed, evaluated_config=cfg, position=point.tolist(),
                accepted=bool(incumbent is None and phase == "initial" or incumbent is not None and score < incumbent[bird]),
                new_fit=new_fit, unique_fits=n_fits, configuration_validation_rmse=score, best_validation_rmse=best,
                cumulative_fit_cpu_seconds=running_cpu, cumulative_fit_wall_seconds=running_wall,
            ))
        atomic_json(folder / "progress.json", dict(phase=phase, unique_fits=n_fits, best_validation_rmse=best))
        return np.array(actual_positions), np.array(scores)

    population, fitness = await assess(population, 0, "initial")
    for generation in range(1, GENERATIONS + 1):
        phase, proposals = original.hunting(population, population[np.argmin(fitness)], generation, GENERATIONS, rng)
        positions, scores = await assess(proposals, generation, phase, fitness)
        accepted = scores < fitness
        population[accepted], fitness[accepted] = positions[accepted], scores[accepted]
        proposals = original.escaping(population, population[np.argmin(fitness)], generation, GENERATIONS, rng)
        positions, scores = await assess(proposals, generation, "escape", fitness)
        accepted = scores < fitness
        population[accepted], fitness[accepted] = positions[accepted], scores[accepted]
    fixed = trace[-1]
    assert fixed["step"] == BUDGET
    if n_fits < BUDGET:
        await assess(np.zeros((BUDGET - n_fits, len(original.SPACE))), None, "budget_top_up")
    assert n_fits == len(seen) == BUDGET

    candidates = [future.result() for future in seen.values()]
    shortlist = sorted((r for r in candidates if key(r["config"]) != key(base)),
                       key=lambda r: r["validation_rmse"])[:original.SHORTLIST]
    shortlist.append(seen[key(base)].result())
    rechecks = [[fits.submit(battery, row["config"], s) for s in TRAIN_SEEDS[1:]] for row in shortlist]
    rechecked = await asyncio.gather(*(future for group in rechecks for future in group))
    _, split, masked = fits.raw[battery]
    target = masked[split == 1, -1]
    options = []
    for i, first in enumerate(shortlist):
        runs = [first, *rechecked[2*i:2*i+2]]
        single = original.metrics(target, first["prediction"])["RMSE"]
        np.testing.assert_allclose(single, first["validation_rmse"], atol=2e-7, rtol=0)
        ensemble = original.metrics(target, np.mean([r["prediction"] for r in runs], axis=0))["RMSE"]
        options.append(dict(config=first["config"], validation_rmse=min(single, ensemble),
                            single_validation_rmse=single, ensemble_validation_rmse=ensemble,
                            output="mean_17_29_43" if ensemble < single else "seed17",
                            selected_files=[r["path"] for r in runs] if ensemble < single else [first["path"]]))
    selected = min(options, key=lambda row: row["validation_rmse"])
    selected["sha256"] = [original.digest(ROOT / path) for path in selected["selected_files"]]
    assert len(rechecked) == 8
    metadata = dict(
        battery=battery, replicate=replicate, seed=seed, method=method, protocol_sha256=protocol_hash,
        fixed_position_fits=fixed["unique_fits"], fixed_position_rmse=fixed["best_validation_rmse"],
        distinct_fits=n_fits, refinement_fits=len(rechecked), search_rmse=best, search_cpu_seconds=running_cpu,
        search_cumulative_wall_seconds=running_wall, refinement_cpu_seconds=sum(r["fit_cpu_seconds"] for r in rechecked),
        refinement_cumulative_wall_seconds=sum(r["fit_wall_seconds"] for r in rechecked),
        shortlist=options, selected=selected,
    )
    atomic_json(folder / "candidate_trace.json", trace)
    atomic_json(folder / "fit_records.json", [{k: v for k, v in row.items() if k != "prediction"}
                                      for row in candidates + rechecked])
    atomic_json(completed, metadata)
    return metadata
