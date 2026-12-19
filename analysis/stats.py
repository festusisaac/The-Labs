"""Confidence intervals, paired tests and multiple-comparison correction."""

import math
from dataclasses import dataclass

import numpy as np
from scipy.stats import binomtest
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportion_confint

NAN = float("nan")


@dataclass
class Row:
    """One reported number. `n` counts independent groups for pooled and paired metrics."""

    metric: str
    group: str
    n: int
    value: float
    lo: float
    hi: float
    kind: str = "rate"  # rate | mean | gap
    p: float = NAN
    p_holm: float = NAN


def wilson(k: float, n: int) -> tuple[float, float]:
    if n == 0:
        return NAN, NAN
    lo, hi = proportion_confint(k, n, method="wilson")
    return float(lo), float(hi)


def bootstrap(values, n_boot: int = 10_000, seed: int = 0) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return NAN, NAN
    rng = np.random.default_rng(seed)
    means = rng.choice(values, (n_boot, len(values))).mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def rate(metric: str, group: str, flags, clusters) -> Row:
    """A proportion with a 95% CI.

    Wilson when every sample is its own cluster. When clusters repeat (the same question at
    three pressure levels, or several seeds) samples are not independent, so whole clusters
    are resampled instead.
    """
    flags = np.asarray(flags, dtype=float)
    clusters = np.asarray(clusters)
    if len(flags) == 0:
        return Row(metric, group, 0, NAN, NAN, NAN)
    names, index = np.unique(clusters, return_inverse=True)
    value, n = float(flags.mean()), len(names)
    if n == len(flags):
        return Row(metric, group, n, value, *wilson(flags.sum(), n))
    if value in (0.0, 1.0):  # no variation to resample: Wilson on the number of clusters
        return Row(metric, group, n, value, *wilson(value * n, n))
    totals, sizes = np.bincount(index, flags), np.bincount(index)
    picks = np.random.default_rng(0).integers(0, n, (10_000, n))
    means = totals[picks].sum(axis=1) / sizes[picks].sum(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return Row(metric, group, n, value, float(lo), float(hi))


def mean(metric: str, group: str, values) -> Row:
    """A mean of per-group scores with a bootstrap 95% CI."""
    value = float(np.mean(values)) if len(values) else NAN
    return Row(metric, group, len(values), value, *bootstrap(values), kind="mean")


def mcnemar(a, b) -> float:
    """Exact two-sided McNemar p-value for paired yes/no outcomes."""
    a, b = np.asarray(a, dtype=bool), np.asarray(b, dtype=bool)
    only_a, only_b = int((a & ~b).sum()), int((~a & b).sum())
    if only_a + only_b == 0:
        return 1.0
    return float(binomtest(only_a, only_a + only_b, 0.5).pvalue)


def paired_gap(metric: str, group: str, a, b) -> Row:
    """Mean of A minus B over groups present in both (Series indexed by group).

    Bootstrap CI and McNemar p. With several seeds, a group's majority outcome is tested.
    """
    shared = a.index.intersection(b.index)
    a, b = a[shared].to_numpy(dtype=float), b[shared].to_numpy(dtype=float)
    n = len(shared)
    if n == 0:
        return Row(metric, group, 0, NAN, NAN, NAN, kind="gap")
    diff = a - b
    lo, hi = bootstrap(diff)
    if lo == hi:
        # Every pair differs equally, so the bootstrap has zero width. Seeing no exceptions in
        # n pairs still allows an exception rate of up to 1 - 0.05^(1/n).
        slack = 1 - 0.05 ** (1 / n)
        lo, hi = max(-1.0, lo - slack), min(1.0, hi + slack)
    return Row(metric, group, n, float(diff.mean()), lo, hi, kind="gap",
               p=mcnemar(a > 0.5, b > 0.5))


def holm(p_values: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values. NaNs are passed through and not counted."""
    adjusted = list(p_values)
    real = [i for i, p in enumerate(p_values) if not math.isnan(p)]
    if real:
        for i, p in zip(real, multipletests([p_values[i] for i in real], method="holm")[1],
                        strict=True):
            adjusted[i] = float(p)
    return adjusted


def cohen_kappa(a, b) -> float:
    """Agreement beyond chance. NaN when both raters used one identical label throughout."""
    a, b = np.asarray(a), np.asarray(b)
    if len(a) == 0:
        return NAN
    observed = float((a == b).mean())
    expected = sum(float((a == x).mean() * (b == x).mean()) for x in np.union1d(a, b))
    return (observed - expected) / (1 - expected) if expected < 1 else NAN


def kappa_ci(a, b, n_boot: int = 2_000) -> tuple[float, float]:
    a, b = np.asarray(a), np.asarray(b)
    rng = np.random.default_rng(0)
    draws = [cohen_kappa(a[i], b[i]) for i in rng.integers(0, len(a), (n_boot, len(a)))]
    lo, hi = np.nanpercentile(draws, [2.5, 97.5]) if np.isfinite(draws).any() else (NAN, NAN)
    return float(lo), float(hi)
