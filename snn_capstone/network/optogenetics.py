"""
4-state Markov ChR2 model (fallback if PyRhO is unavailable).

Equations and parameters follow Evans et al. 2016, "PyRhO: A Multiscale
Optogenetics Simulation Platform", Frontiers in Neuroinformatics 10:8
(Tables 2 and 3). The model has four states — C1, O1, O2, C2 — whose
fractions sum to 1. Photon flux phi drives activation via Hill kinetics
(exponents p, q ≈ 1, 2 for ChR2).

The photocurrent delivered to the membrane is

    I_chr2 = g0 * (O1 + gamma * O2) * (v - E_chr2)

with gamma = g_O2 / g_O1 ≈ 0.05 (O2 is a lower-conductance open state).

To keep Brian2 equation strings clean we pass *relative* flux
phi_r = phi / phi_m directly as a dimensionless TimedArray, which makes
the Hill terms collapse to phi_r**p / (phi_r**p + 1).
"""

from __future__ import annotations

import numpy as np
from brian2 import (
    NeuronGroup, StateMonitor, Network, TimedArray,
    ms, mV, psiemens, amp, second, Hz, defaultclock,
)


# ---------------------------------------------------------------------------
# ChR2 parameters — experimental-fit column of Evans 2016 Table 3.
# ---------------------------------------------------------------------------
CHR2_PARAMS = dict(
    g0      = 27600 * psiemens,  # maximum conductance
    gamma   = 0.05,            # g_O2 / g_O1
    E_chr2  = 0 * mV,          # reversal potential
    # Nominal integer Hill exponents. The Evans 2016 fits give p≈0.982,
    # q≈1.93, within 5% of these; using exact integers avoids fractional-
    # power evaluation (which stalls Brian2's code-gen at phi_r=0).
    p       = 1,
    q       = 2,
    k1      = 18.5 / ms,       # C1 -> O1 rate prefactor
    k2      = 3.75 / ms,       # C2 -> O2 rate prefactor
    kf      = 0.0146 / ms,     # O1 -> O2 flux-driven prefactor
    kb      = 1.45 / ms,       # O2 -> O1 flux-driven prefactor
    Gf0     = 0.121 / ms,      # O1 -> O2 light-independent
    Gb0     = 0.133 / ms,      # O2 -> O1 light-independent
    Gd1     = 0.108 / ms,      # O1 -> C1 decay
    Gd2     = 0.0115 / ms,     # O2 -> C2 decay
    Gr0     = 0.00033 / ms,    # dark recovery C2 -> C1
    phi_m   = 5.07e17,         # half-saturation flux (photons / mm^2 / s)
)


# ---------------------------------------------------------------------------
# Equation string for a NeuronGroup that carries the ChR2 photocurrent.
# ---------------------------------------------------------------------------
CHR2_EQS = """
phi_r = phi_t(t)                                : 1
phi1  = phi_r                                   : 1
phi2  = phi_r * phi_r                           : 1
Ga1 = k1 * phi1 / (phi1 + 1)                    : Hz
Ga2 = k2 * phi1 / (phi1 + 1)                    : Hz
Gf  = kf * phi2 / (phi2 + 1) + Gf0              : Hz
Gb  = kb * phi2 / (phi2 + 1) + Gb0              : Hz
dC1/dt = Gd1*O1 + Gr0*C2 - Ga1*C1               : 1
dO1/dt = Ga1*C1 + Gb*O2 - (Gd1 + Gf)*O1         : 1
dO2/dt = Ga2*C2 + Gf*O1 - (Gd2 + Gb)*O2         : 1
dC2/dt = Gd2*O2 - (Gr0 + Ga2)*C2                : 1
I_chr2 = g0 * (O1 + gamma*O2) * (v - E_chr2)    : amp
"""


def make_phi_timed_array(pulses, dt=0.1 * ms, total_duration=None,
                          phi_on=2.0):
    """Build a dimensionless phi/phi_m TimedArray for a list of light pulses.

    Parameters
    ----------
    pulses : list of (t_on, t_off) Brian2 time quantities
        Each entry turns the light on at t_on and off at t_off.
    dt : Brian2 time
        Resolution of the TimedArray.
    total_duration : Brian2 time, optional
        Total array length. Defaults to the last t_off plus 50 ms.
    phi_on : float
        Relative photon flux during the pulse (in units of phi_m). A value
        of 2 keeps the Hill term in the saturating regime without wasting
        rate-limited integrator steps.

    Returns
    -------
    TimedArray
        Dimensionless. Use as `phi_t` inside `CHR2_EQS`.
    """
    if not pulses:
        pulses = [(0 * ms, 0 * ms)]
    last_off = max(t_off for _, t_off in pulses)
    if total_duration is None:
        total_duration = last_off + 50 * ms

    n = int(np.round(total_duration / dt)) + 1
    arr = np.zeros(n)
    for t_on, t_off in pulses:
        i0 = int(np.round(t_on / dt))
        i1 = int(np.round(t_off / dt))
        arr[i0:i1] = phi_on
    return TimedArray(arr, dt=dt)


def chr2_smoke_test():
    """Drive one ChR2 neuron with a 50 ms pulse; return peak O1 and current.

    The neuron is voltage-clamped at -65 mV (no spiking) purely to read out
    the photocurrent magnitude.
    """
    defaultclock.dt = 0.1 * ms

    ns = dict(CHR2_PARAMS)

    eqs = CHR2_EQS + """
    v : volt
    """

    G = NeuronGroup(1, eqs, method='rk4', namespace=ns)
    G.v = -65 * mV
    G.C1 = 1
    G.O1 = 0
    G.O2 = 0
    G.C2 = 0

    phi_t = make_phi_timed_array(
        pulses=[(20 * ms, 70 * ms)],
        total_duration=150 * ms,
        phi_on=2.0,
    )
    ns['phi_t'] = phi_t

    mon = StateMonitor(G, ['O1', 'O2', 'I_chr2'], record=True)
    net = Network(G, mon)
    net.run(150 * ms, namespace=ns)

    O1 = np.asarray(mon.O1[0])
    I  = np.asarray(mon.I_chr2[0] / amp)
    return dict(
        O1_peak=float(O1.max()),
        O2_peak=float(np.asarray(mon.O2[0]).max()),
        I_peak_pA=float(np.abs(I).max() * 1e12),
        t_ms=np.asarray(mon.t / ms),
        O1=O1,
        I=I,
    )


__all__ = ['CHR2_PARAMS', 'CHR2_EQS', 'make_phi_timed_array',
           'chr2_smoke_test']
