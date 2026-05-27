"""
Sensory-cue encoding for the Y-maze task.

Each trial presents exactly one cue — LEFT or RIGHT. The cue drives
one of two Poisson input populations (stim_L, stim_R) at 60 Hz while the
other is silent. `TrialScheduler` produces a Brian2 `TimedArray` of
shape (n_steps, 2) containing the two population rates over time, given
a list of trial labels and a trial duration.
"""

from __future__ import annotations

import numpy as np
from brian2 import TimedArray, Hz, ms


DEFAULT_RATE_HZ = 60.0
DEFAULT_TRIAL_MS = 500.0


def make_trial_labels(n_trials, seed=None, p_left=0.5):
    """Random list of 'L'/'R' labels for a block of trials."""
    rng = np.random.default_rng(seed)
    return np.where(rng.random(n_trials) < p_left, 'L', 'R')


def make_rate_timed_array(labels, trial_ms=DEFAULT_TRIAL_MS,
                           rate_hz=DEFAULT_RATE_HZ, dt_ms=1.0):
    """Build a (time × 2) TimedArray of Poisson input rates.

    Column 0 drives stim_L, column 1 drives stim_R.
    """
    steps_per_trial = int(round(trial_ms / dt_ms))
    n_steps = len(labels) * steps_per_trial
    rates = np.zeros((n_steps, 2))

    for i, lab in enumerate(labels):
        col = 0 if lab == 'L' else 1
        rates[i * steps_per_trial:(i + 1) * steps_per_trial, col] = rate_hz

    return TimedArray(rates * Hz, dt=dt_ms * ms)


def total_duration_ms(labels, trial_ms=DEFAULT_TRIAL_MS):
    return len(labels) * trial_ms


__all__ = ['make_trial_labels', 'make_rate_timed_array',
           'total_duration_ms', 'DEFAULT_RATE_HZ', 'DEFAULT_TRIAL_MS']
