"""Cooling times and their statistics from excess-energy series (one row per trajectory or per run).

Two definitions of the cooling time for a target excess energy eps (notebook 04a):
- the crossing of the ensemble mean: the first collision at which the mean excess energy over the
  trajectories falls below eps (``first_index_below`` of the mean); it describes the averaged state,
  i.e. what a run of the protocol for a fixed number of collisions delivers;
- the first-passage time of each trajectory (``first_passage_times``), averaged over trajectories.

Statistical errors of the crossing of the mean come from resampling the trajectories
(``crossing_resamples``).
"""

from __future__ import annotations

import numpy as np


def first_index_below(x: np.ndarray, threshold: float) -> int | None:
    """Index of the first entry of the 1D series x below threshold, or None if there is none."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 1:
        raise ValueError(f"expected a 1D series, got shape {x.shape}")
    k = np.flatnonzero(x < threshold)
    return int(k[0]) if k.size else None


def first_passage_times(E: np.ndarray, threshold: float) -> np.ndarray:
    """First index below threshold of each row of E (shape (M, n + 1)); NaN for rows that never cross."""
    E = np.asarray(E, dtype=float)
    if E.ndim != 2:
        raise ValueError(f"expected shape (M, n + 1), got {E.shape}")
    below = E < threshold
    first = np.argmax(below, axis=1).astype(float)
    first[~below.any(axis=1)] = np.nan
    return first


def crossing_resamples(E: np.ndarray, threshold: float, M: int, n_resamples: int, rng: np.random.Generator) -> np.ndarray:
    """Crossing index of the mean over M rows drawn with replacement from E, for n_resamples draws.

    Entries are NaN where the resampled mean never falls below the threshold within the series.
    With M equal to the number of rows this is the bootstrap of the crossing of the mean.
    """
    E = np.asarray(E, dtype=float)
    if E.ndim != 2:
        raise ValueError(f"expected shape (M, n + 1), got {E.shape}")
    out = np.full(n_resamples, np.nan)
    for b in range(n_resamples):
        k = first_index_below(E[rng.integers(0, E.shape[0], M)].mean(axis=0), threshold)
        if k is not None:
            out[b] = k
    return out


def crossing_error_scaling(
    E: np.ndarray, threshold: float, M_values: tuple[int, ...], n_resamples: int, rng: np.random.Generator
) -> dict:
    """Statistical error of the crossing of the mean against the number of trajectories M, from a pool E (M_pool, n + 1).

    For each M in M_values (ascending) the crossing index of the mean of M rows drawn with replacement is resampled
    n_resamples times; 'rel' is its standard deviation over its mean. 'M5', the M for a relative error of 5 %, is
    interpolated linearly in log(M) and log(rel) between the two M values that bracket 5 % (NaN if none does: the
    first crossing of a noisy mean is not exactly proportional to M^-1/2 at small M, so no extrapolation is made).
    Also returned: the crossing of the mean of the whole pool ('n_c') and the first-passage times of the rows (their
    mean, coefficient of variation and the fraction of rows that cross). Raises if more than 5 % of the resampled
    means never cross (the series are too short).
    """
    M_values = tuple(int(M) for M in M_values)
    if list(M_values) != sorted(M_values):
        raise ValueError("M_values must be ascending")
    rel = []
    for M in M_values:
        s = crossing_resamples(E, threshold, M, n_resamples, rng)
        if np.isnan(s).mean() > 0.05:
            raise ValueError(
                f"the mean of {M} rows does not cross in {np.isnan(s).mean():.0%} of the resamples: extend the series"
            )
        rel.append(np.nanstd(s) / np.nanmean(s))
    rel = np.array(rel)
    M5 = np.nan
    for k in range(len(M_values) - 1):
        if rel[k] >= 0.05 > rel[k + 1]:
            x0, x1, y0, y1 = np.log(M_values[k]), np.log(M_values[k + 1]), np.log(rel[k]), np.log(rel[k + 1])
            M5 = float(np.exp(x0 + (np.log(0.05) - y0) * (x1 - x0) / (y1 - y0)))
            break
    fp = first_passage_times(E, threshold)
    return {
        "n_c": first_index_below(np.asarray(E, dtype=float).mean(axis=0), threshold),
        "rel": rel,
        "M5": M5,
        "fp_mean": float(np.nanmean(fp)),
        "fp_cv": float(np.nanstd(fp) / np.nanmean(fp)),
        "fp_frac": float(np.mean(~np.isnan(fp))),
    }
