"""
Synapse builders: static conductance, pair-STDP, and three-factor (dopamine)
STDP for the cortex→readout decision link.

Parameters come straight from the capstone spec:

    tau_pre = tau_post = 20 ms
    A_pre   = 0.01
    A_post  = -0.0105  (slight asymmetry ensures LTD > LTP on equal timing)
    w_max   = 1.0  (normalized)

    tau_elig = tau_da = 200 ms
    lr       = 1e-3

Dopamine is delivered post-trial by directly setting `S.da = reward`; the
variable then decays with `tau_da`. The continuous weight update
`dw/dt = lr * da * e` is written into the synapse equations so Brian2 takes
care of it every timestep without a custom @network_operation.
"""

from __future__ import annotations

from brian2 import Synapses, ms, nS


STDP_PARAMS = dict(
    tau_pre   = 20 * ms,
    tau_post  = 20 * ms,
    A_pre     = 0.01,
    A_post    = -0.0105,
    w_max     = 1.0,
    # Floor prevents net-LTD STDP from depressing all input→A_exc weights to 0.
    # At 60 Hz input / 10 Hz post, net Δw/s ≈ -0.006 → weights hit 0 after
    # ~100 trials, killing A_exc drive entirely. w_min=0.20 keeps mean g_e
    # near threshold (15 syns × 0.20 × 10nS × 60Hz × 5ms ≈ 9nS) so A_exc
    # stays in the fluctuation-driven regime throughout training.
    w_min     = 0.20,
)

THREE_FACTOR_PARAMS = dict(
    tau_elig  = 200 * ms,
    # The elig accumulators use unit-amplitude increments (apre/apost += 1
    # per spike, see connect_threefactor), so at 10 Hz pre × 20 Hz post the
    # mean elig sits around 2-5 per synapse. With lr=0.005 and |R_eff|~1
    # this gave Δw ≈ 0.01-0.02/trial, saturating weights at w_max in ~25
    # trials and killing all subsequent discrimination. lr=0.0008 gives
    # Δw ≈ 0.002-0.004/trial — slow enough to let the baseline-subtracted
    # advantage signal differentiate L-preferring from R-preferring
    # synapses before the population saturates.
    lr        = 0.0008,
    w_max     = 1.0,
    # Minimum weight floor prevents the "silence attractor": if negative
    # rewards depress all synapses below threshold the readout stops spiking,
    # elig drops to zero, and learning halts permanently. w_min=0.3 keeps
    # synaptic drive in the fluctuation-driven regime even after depression.
    w_min     = 0.3,
)


# ---------------------------------------------------------------------------
# Static conductance synapses.
# ---------------------------------------------------------------------------
def connect_static(source, target, kind, p, w, name,
                    namespace=None, delay=None):
    """Sparse fixed-weight conductance synapses.

    kind : 'exc' or 'inh' — selects g_e_post / g_i_post as the target.
    w    : scalar weight (in nS) added to the target conductance per spike.
    """
    target_g = 'g_e_post' if kind == 'exc' else 'g_i_post'
    S = Synapses(source, target,
                 model='w : siemens',
                 on_pre=f'{target_g} += w',
                 namespace=namespace or {}, name=name)
    S.connect(p=p)
    S.w = w
    if delay is not None:
        S.delay = delay
    return S


# ---------------------------------------------------------------------------
# Pair-STDP (input → patch_A, patch_A intra-cortex learning).
# ---------------------------------------------------------------------------
def connect_stdp(source, target, p, w_init, name,
                  kind='exc', g_scale=10 * nS, delay=None):
    """Pair-STDP excitatory synapses with event-driven traces.

    Weights are unitless ∈ [0, w_max]; they multiply `g_scale` (default 10 nS)
    when driving the postsynaptic conductance. This keeps `A_pre`, `A_post`
    and `w_max` all around 0.01–1 while maintaining physiological conductance
    magnitudes on the postsynaptic neuron.
    """
    target_g = 'g_e_post' if kind == 'exc' else 'g_i_post'
    ns = dict(STDP_PARAMS, g_scale=g_scale)

    model = '''
    w : 1
    dapre/dt  = -apre  / tau_pre  : 1 (event-driven)
    dapost/dt = -apost / tau_post : 1 (event-driven)
    '''
    on_pre = f'''
    {target_g} += w * g_scale
    apre += A_pre
    w = clip(w + apost, w_min, w_max)
    '''
    on_post = '''
    apost += A_post
    w = clip(w + apre, w_min, w_max)
    '''

    S = Synapses(source, target, model=model,
                 on_pre=on_pre, on_post=on_post,
                 namespace=ns, name=name)
    S.connect(p=p)
    S.w = w_init
    if delay is not None:
        S.delay = delay
    return S


# ---------------------------------------------------------------------------
# Three-factor dopamine-gated STDP (cortex → readout).
# ---------------------------------------------------------------------------
def connect_threefactor(source, target, p, w_init, name,
                         g_scale=10 * nS, delay=None):
    """Dopamine-gated STDP for the decision readout.

    Per-synapse state:
        a_pre, a_post : event-driven traces (as in pair-STDP)
        e             : eligibility trace combining a_pre/a_post on spikes
        da            : local copy of the dopamine signal
        w             : weight, continuously updated via dw/dt = lr*da*e

    Dopamine delivery (per trial): `S.da = reward_value` just after the
    decision is made. `da` then decays with tau_da, so only eligibility
    within ~tau_elig of the dopamine pulse accumulates weight change.
    """
    # Only pass variables actually used in synapse equations.
    ns = {'tau_elig': THREE_FACTOR_PARAMS['tau_elig'],
          'w_max':    THREE_FACTOR_PARAMS['w_max'],
          'g_scale':  g_scale}

    # No continuous dw/dt — weight update is a one-shot snapshot applied by
    # deliver_dopamine() at reward time. This prevents trial N's dopamine
    # from reinforcing trial N+1's activity (temporal credit-assignment bug).
    model = '''
    dapre/dt   = -apre  / (20*ms)  : 1 (event-driven)
    dapost/dt  = -apost / (20*ms)  : 1 (event-driven)
    delig/dt   = -elig  / tau_elig : 1 (clock-driven)
    w : 1
    '''
    on_pre = '''
    g_e_post += clip(w, 0, w_max) * g_scale
    apre += 1
    elig += apost
    '''
    on_post = '''
    apost += 1
    elig += apre
    '''

    S = Synapses(source, target, model=model,
                 on_pre=on_pre, on_post=on_post,
                 namespace=ns, name=name)
    S.connect(p=p)
    S.w = w_init
    if delay is not None:
        S.delay = delay
    return S


def deliver_dopamine(synapses_list, reward):
    """One-shot weight update: Δw = lr * reward * elig, then reset elig.

    Called immediately after the trial ends, before the next net.run().
    Captures the eligibility trace built during the just-completed trial,
    applies the signed reward, clips to [0, w_max], and zeroes elig so the
    next trial starts with a clean slate. This eliminates the inter-trial
    credit-assignment contamination that arises from continuous dw/dt updates.
    """
    import numpy as _np
    lr    = float(THREE_FACTOR_PARAMS['lr'])
    w_max = float(THREE_FACTOR_PARAMS['w_max'])
    w_min = float(THREE_FACTOR_PARAMS['w_min'])
    for S in synapses_list:
        elig = _np.asarray(S.elig)
        w    = _np.asarray(S.w)
        S.w    = _np.clip(w + lr * reward * elig, w_min, w_max)
        S.elig = 0.0  # clean slate for the next trial


def clip_weights(synapses_list, w_max=None):
    """Clamp raw `w` back into [0, w_max] on each three-factor synapse.

    Call between trials — the continuous `dw/dt = lr*da*e` equation can
    drive `w` out of range. The conductance delivery uses `clip(w, 0, w_max)`
    already, so this is about keeping the raw state meaningful for
    statistics and preventing unbounded drift.
    """
    import numpy as _np
    for S in synapses_list:
        cap = w_max if w_max is not None else THREE_FACTOR_PARAMS['w_max']
        w = _np.asarray(S.w)
        S.w = _np.clip(w, 0.0, cap)


__all__ = ['STDP_PARAMS', 'THREE_FACTOR_PARAMS',
           'connect_static', 'connect_stdp',
           'connect_threefactor', 'deliver_dopamine', 'clip_weights']
