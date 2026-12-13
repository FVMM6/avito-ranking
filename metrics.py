import numpy as np


def dcg(target, scores, sizes, cutoff=10):
    groups = np.repeat(np.arange(len(sizes)), sizes)
    starts = np.cumsum(sizes) - sizes
    positions = np.arange(len(target)) - starts[groups]
    order = np.lexsort((-np.asarray(scores, dtype=float), groups))
    discounts = np.where(positions < cutoff, 1 / np.log2(positions + 2), 0)
    return np.add.reduceat(target[order] * discounts, starts)


def ndcg(target, scores, sizes):
    ideal = dcg(target, target, sizes)
    actual = dcg(target, scores, sizes)
    active = ideal > 0
    return actual[active] / ideal[active]


def paired_interval(baseline, candidate, seed=42):
    difference = candidate - baseline
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(20):
        samples = rng.choice(difference, size=(100, len(difference)))
        means.extend(samples.mean(axis=1))
    return np.quantile(means, [0.025, 0.975]).tolist()
