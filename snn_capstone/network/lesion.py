"""
Lesion and GABA-recovery utilities.

The cleanest Brian2-friendly way to silence a neuron is to push its
effective threshold out of reach. We raise `v_thresh_base` on the lesioned
indices to 1000 mV — the neuron still integrates input but will never fire.

GABA upregulation (acute post-stroke) multiplies the weights of the patch_A
inhibitory-to-excitatory synapses by 1.6 immediately. A Brian2
`@network_operation` then relaxes those weights back to baseline with
`tau_recovery` ≈ 10 simulated days.

One simulated day maps to one training block (50 trials) as established
in the capstone spec. Justification: Cramer 2017 describes a 7–14 day
disinhibition window during which useful plasticity reopens; 10 blocks
gives us headroom above the lower bound while keeping the simulation
compact.
"""

from __future__ import annotations

import numpy as np
from brian2 import network_operation, mV, ms, second


def apply_lesion(group, fraction=0.35, rng=None):
    """Silence a random fraction of neurons by raising their threshold.

    Returns the array of lesioned indices (for logging / opto targeting
    of the survivors).
    """
    n = len(group)
    n_lesion = int(round(n * fraction))
    rng = rng or np.random.default_rng()
    lesioned = rng.choice(n, size=n_lesion, replace=False)

    v_thresh = np.asarray(group.v_thresh_base / mV, dtype=float).copy()
    if v_thresh.ndim == 0:
        v_thresh = np.full(n, float(v_thresh))
    v_thresh[lesioned] = 1000.0
    group.v_thresh_base = v_thresh * mV

    survivors = np.setdiff1d(np.arange(n), lesioned)
    return lesioned, survivors


def upregulate_gaba(inh_synapses, factor=1.6):
    """Acute GABA boost. Returns the baseline weights (unitless ndarray of
    siemens values) so recovery can target them later.

    Uses the underscore-suffixed setter (`w_`) so we can assign a bare
    numpy array — the regular `w =` requires explicit Brian2 units.
    """
    baseline = np.asarray(inh_synapses.w).copy()
    inh_synapses.w_ = baseline * factor
    return baseline


def make_gaba_recovery(inh_synapses, baseline_w, acute_w,
                        tau_days=10.0, seconds_per_day=1.0,
                        check_dt_ms=100.0):
    """Build a Brian2 @network_operation that exponentially relaxes the
    inhibitory weights from `acute_w` back to `baseline_w`.

    Parameters
    ----------
    tau_days : float
        Recovery time constant in simulated days.
    seconds_per_day : float
        One simulated day in wall-clock simulation time (seconds). This
        should match however long a 50-trial block takes.
    """
    tau_sec = tau_days * seconds_per_day

    @network_operation(dt=check_dt_ms * ms, when='before_thresholds')
    def gaba_recovery(t):
        frac = float(np.exp(-(t / second) / tau_sec))
        inh_synapses.w_ = baseline_w + (acute_w - baseline_w) * frac

    return gaba_recovery


def reset_lesion(group):
    """Restore the original threshold (used before re-running a condition)."""
    # Original threshold lives in CORTICAL_PARAMS; the canonical value is
    # reapplied by store/restore in the caller, so this helper mostly
    # exists for completeness when store/restore isn't being used.
    from .neurons import CORTICAL_PARAMS
    group.v_thresh_base = CORTICAL_PARAMS['v_thresh_base']


__all__ = ['apply_lesion', 'upregulate_gaba',
           'make_gaba_recovery', 'reset_lesion']
