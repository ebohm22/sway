"""Confidence intervals for placement rates (pure Python)."""

from __future__ import annotations

import math
import random


def wilson_interval(successes: int, trials: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion (95% for z = 1.96)."""
    if trials <= 0:
        return (math.nan, math.nan)
    if not 0 <= successes <= trials:
        raise ValueError('successes must be between 0 and trials')
    p = successes / trials
    denom = 1 + z * z / trials
    centre = (p + z * z / (2 * trials)) / denom
    half = z * math.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def cluster_bootstrap_interval(per_episode: list[tuple[int, int]], level: float = 0.95,
                               resamples: int = 10000, seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap over episodes for the pooled rate sum(correct) / sum(objects).

    Objects in one episode share a world and a robot state, so they are not
    independent; resampling whole episodes accounts for that.
    per_episode: list of (correct, objects).
    """
    episodes = [e for e in per_episode if e[1] > 0]
    if not episodes:
        return (math.nan, math.nan)
    rng = random.Random(seed)
    n = len(episodes)
    rates = []
    for _ in range(resamples):
        sample = [episodes[rng.randrange(n)] for _ in range(n)]
        rates.append(sum(c for c, _ in sample) / sum(t for _, t in sample))
    rates.sort()
    lo_index = int(math.floor((1 - level) / 2 * resamples))
    hi_index = min(resamples - 1, int(math.ceil((1 + level) / 2 * resamples)) - 1)
    return (rates[lo_index], rates[hi_index])
