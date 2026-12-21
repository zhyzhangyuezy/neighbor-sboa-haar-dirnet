"""Secretary bird position updates from Fu et al. (2024), equations 4–16."""
from math import gamma, pi, sin

import numpy as np


def hunting(population, best, iteration, iterations, rng):
    progress = iteration / iterations
    if progress <= 1 / 3:
        pairs = [rng.choice(len(population), size=2, replace=False) for _ in population]
        first, second = np.asarray(pairs).T
        return "prey_search", population + (population[first] - population[second]) * rng.random(population.shape)
    if progress <= 2 / 3:
        return "prey_approach", best + np.exp(progress**4) * (rng.normal(size=population.shape) - .5) * (best - population)
    beta = 1.5
    sigma = (gamma(1 + beta) * sin(pi * beta / 2) /
             (gamma((1 + beta) / 2) * beta * 2**((beta - 1) / 2)))**(1 / beta)
    u = rng.normal(size=population.shape) * sigma
    v = np.maximum(np.abs(rng.normal(size=population.shape)), np.finfo(float).tiny)
    flight = .005 * u / v**(1 / beta)
    return "prey_attack", best + (1 - progress)**(2 * progress) * population * flight


def escaping(population, best, iteration, iterations, rng):
    progress = iteration / iterations
    proposals = []
    for position in population:
        if rng.random() < .5:
            updated = best + (2 * rng.normal(size=position.size) - 1) * (1 - progress)**2 * position
        else:
            peer = population[rng.integers(len(population))]
            k = rng.integers(1, 3)
            updated = position + rng.random(position.size) * (peer - k * position)
        proposals.append(updated)
    return np.asarray(proposals)
