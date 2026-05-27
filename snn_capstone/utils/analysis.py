"""
Analysis helpers: decisions from spike counts, rolling accuracy, weight
distribution statistics.
"""

from __future__ import annotations

import numpy as np


def decisions_from_spikemon(spike_mon, labels, trial_ms=500.0,
                             tie_breaker='random', seed=None):
    """Pick a winner per trial from the readout SpikeMonitor.

    Parameters
    ----------
    spike_mon : brian2.SpikeMonitor
        Monitor on the 2-neuron readout (index 0 = action_L, 1 = action_R).
    labels : array of 'L'/'R' of length n_trials
        Correct answers.
    trial_ms : float
        Duration of each trial in milliseconds.

    Returns
    -------
    dict with keys:
        decisions : array of 'L'/'R'
        correct   : bool array
        counts_L, counts_R : per-trial spike counts
    """
    t_ms = np.asarray(spike_mon.t / 0.001)   # seconds → ms; robust to unit
    # spike_mon.t is a Quantity with units; /0.001 converts seconds to ms.
    # (We use raw float to avoid issues with Quantity arithmetic on older
    # Brian2 builds.)
    t_ms = np.asarray(spike_mon.t) * 1000.0
    idx  = np.asarray(spike_mon.i)

    n_trials = len(labels)
    counts_L = np.zeros(n_trials, dtype=int)
    counts_R = np.zeros(n_trials, dtype=int)

    trial_idx = np.clip((t_ms // trial_ms).astype(int), 0, n_trials - 1)
    np.add.at(counts_L, trial_idx[idx == 0], 1)
    np.add.at(counts_R, trial_idx[idx == 1], 1)

    rng = np.random.default_rng(seed)
    ties = counts_L == counts_R
    tie_decisions = rng.integers(0, 2, size=int(ties.sum()))
    decisions = np.where(counts_L > counts_R, 'L',
                np.where(counts_R > counts_L, 'R', 'L'))
    if tie_breaker == 'random':
        decisions[ties] = np.where(tie_decisions == 0, 'L', 'R')

    correct = decisions == labels
    return dict(decisions=decisions, correct=correct,
                counts_L=counts_L, counts_R=counts_R)


def rolling_accuracy(correct, window=20):
    """Rolling mean of a boolean `correct` array."""
    correct = np.asarray(correct, dtype=float)
    if len(correct) < window:
        return np.cumsum(correct) / np.arange(1, len(correct) + 1)
    kernel = np.ones(window) / window
    # 'valid' convolution, then prepend the ramp-up cumulative mean so the
    # returned array has the same length as `correct`.
    ramp = np.cumsum(correct[:window]) / np.arange(1, window + 1)
    full = np.convolve(correct, kernel, mode='valid')
    return np.concatenate([ramp[:window - 1], full])


def trials_to_criterion(correct, window=20, threshold=0.70):
    """First trial index where rolling accuracy ≥ threshold (or -1 if never)."""
    roll = rolling_accuracy(correct, window=window)
    hits = np.where(roll >= threshold)[0]
    return int(hits[0]) if len(hits) else -1


def weight_stats(w):
    """Summary statistics capturing bimodality risk for STDP diagnostics."""
    w = np.asarray(w)
    q = np.quantile(w, [0.05, 0.25, 0.5, 0.75, 0.95])
    frac_low  = float(np.mean(w < 0.1))
    frac_high = float(np.mean(w > 0.9))
    return dict(
        mean=float(w.mean()), std=float(w.std()),
        q05=float(q[0]), q25=float(q[1]), median=float(q[2]),
        q75=float(q[3]), q95=float(q[4]),
        frac_low=frac_low, frac_high=frac_high,
        bimodality=frac_low + frac_high,
    )


__all__ = ['decisions_from_spikemon', 'rolling_accuracy',
           'trials_to_criterion', 'weight_stats']
