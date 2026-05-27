"""
Neuron populations for the Y-maze SNN.

All cortical neurons are conductance-based LIF with an adaptive threshold
(Diehl & Cook 2015 style). `build_cortical_patch` produces the excitatory +
inhibitory pair that forms a single cortical patch; `build_readout_group`
produces the 2-neuron decision layer.

Canonical parameters are collected in `CORTICAL_PARAMS` and come from the
capstone spec (C_m, g_l, E_l, E_e, E_i, tau_e, tau_i, V_thresh, V_reset)
plus Diehl & Cook 2015 supplement (theta_plus = 0.05 mV,
tau_theta = 1e7 ms).
"""

from __future__ import annotations

from brian2 import NeuronGroup, mV, ms, nS, pF


CORTICAL_PARAMS = dict(
    E_l            = -65 * mV,
    E_e            =   0 * mV,
    E_i            = -75 * mV,
    C_m            = 281 * pF,
    g_l            =  30 * nS,
    v_thresh_base  = -50 * mV,
    v_reset        = -60 * mV,
    tau_e          =   5 * ms,
    tau_i          =  10 * ms,
    # Adaptive threshold — Diehl & Cook 2015, recalibrated for trial-based training.
    # Original tau_theta=1e7ms was designed for continuous single-run simulations;
    # with 300 trials × 500ms = 150,000ms the original never decays, causing theta
    # to accumulate by ~12.5mV/50 trials and exponentially silence A_exc by trial 100.
    # tau_theta=1e4ms (10s) reaches equilibrium in ~60 trials (3τ).
    # theta_plus=0.01mV gives θ_eq = 0.01 × r[Hz] × 10s = 1mV at r=10Hz —
    # a gentle 1mV threshold shift rather than progressive silencing.
    theta_plus     = 0.01 * mV,
    tau_theta      = 1e4  * ms,
    # Refractory period prevents runaway firing at high drive.
    tau_ref        =   2  * ms,
)


# Shared equations for any conductance-based LIF with adaptive threshold.
# `I_ext` is an optional current term used by ChR2-expressing neurons
# (I_ext := I_chr2) but is zero otherwise; keeping it in the skeleton
# means the post-lesion network can re-use the same group machinery.
# `v_thresh_base` is a per-neuron parameter (not a namespace constant) so
# `apply_lesion` can raise its value on selected indices to silence them.
LIF_EQS = """
dv/dt     = (g_l*(E_l - v) + g_e*(E_e - v) + g_i*(E_i - v) + I_ext) / C_m : volt (unless refractory)
dg_e/dt   = -g_e / tau_e                                                 : siemens
dg_i/dt   = -g_i / tau_i                                                 : siemens
dtheta/dt = -theta / tau_theta                                           : volt
v_thresh  = v_thresh_base + theta                                        : volt
v_thresh_base                                                            : volt
I_ext                                                                    : amp
"""


def make_lif_group(n, name, extra_eqs='', theta_plus_override=None):
    """Build a conductance-based LIF group.

    `theta_plus_override` (optional) replaces the namespace's `theta_plus`
    so individual groups can opt out of the adaptive-threshold homeostasis.
    The 2-neuron readout uses this to keep firing alive over many trials
    (theta accumulates per spike with tau_theta=1e7 ms ≈ never).
    """
    eqs = LIF_EQS + extra_eqs
    # `v_thresh_base` is now a per-neuron state variable in LIF_EQS — drop
    # it from the namespace so Brian2 doesn't warn about a name conflict.
    ns = {k: v for k, v in CORTICAL_PARAMS.items() if k != 'v_thresh_base'}
    if theta_plus_override is not None:
        ns['theta_plus'] = theta_plus_override
    G = NeuronGroup(
        n, eqs,
        threshold='v > v_thresh',
        reset='v = v_reset; theta += theta_plus',
        refractory='tau_ref',
        method='euler',
        namespace=ns,
        name=name,
    )
    G.v = CORTICAL_PARAMS['E_l']
    G.theta = 0 * mV
    G.v_thresh_base = CORTICAL_PARAMS['v_thresh_base']
    G.I_ext = 0 * nS * mV  # 0 amp, typed as voltage·siemens for unit consistency
    return G


def build_cortical_patch(n_exc, n_inh, patch_name):
    """Build one excitatory + inhibitory LIF pair for a cortical patch.

    Parameters
    ----------
    n_exc, n_inh : int
        Number of excitatory and inhibitory neurons.
    patch_name : str
        Used as prefix for Brian2 group names (for store/restore and logs).

    Returns
    -------
    (G_exc, G_inh) : tuple of NeuronGroup
    """
    G_exc = make_lif_group(n_exc, name=f'{patch_name}_exc')
    G_inh = make_lif_group(n_inh, name=f'{patch_name}_inh')
    return G_exc, G_inh


def build_readout_group(n=2, name='readout'):
    """Two-neuron decision layer (action_L, action_R) with mutual inhibition.

    Adaptive-threshold homeostasis is disabled (`theta_plus=0 mV`) — with
    only 2 neurons, even a few hundred spikes accumulate enough theta to
    silence the readout for the rest of training (tau_theta=1e7 ms).
    """
    G = make_lif_group(n, name=name, theta_plus_override=0 * mV)
    return G


__all__ = ['CORTICAL_PARAMS', 'LIF_EQS', 'make_lif_group',
           'build_cortical_patch', 'build_readout_group']
