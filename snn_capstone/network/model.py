"""
Full Y-maze SNN assembly.

`build_network(...)` returns a dict of handles (neuron groups, synapse
groups, monitors, and the `Network` object itself) so the notebooks
don't each have to reproduce the wiring. `include_chr2=True` augments
each surviving patch_A excitatory neuron with the 4-state ChR2 photocurrent
(fallback model from `network.optogenetics`).
"""

from __future__ import annotations

import numpy as np
from brian2 import (
    Network, NeuronGroup, PoissonGroup, SpikeMonitor, StateMonitor,
    TimedArray, defaultclock, ms, mV, nS, psiemens, Hz,
)

from .neurons      import (
    build_cortical_patch, build_readout_group,
    make_lif_group, CORTICAL_PARAMS,
)
from .synapses     import (
    connect_static, connect_threefactor,
)
from .optogenetics import CHR2_PARAMS, CHR2_EQS


# Default architecture sizes (from capstone spec).
ARCH = dict(
    n_input     = 50,     # per stim population
    n_A_exc     = 120,
    n_A_inh     = 30,
    n_B_exc     = 80,     # 80+20 = 100 total for patch_B
    n_B_inh     = 20,
    n_readout   = 2,
    input_rate  = 60 * Hz,
    trial_ms    = 500.0,
    dt_ms       = 0.1,
)


def build_network(rates_ta, include_chr2=False, phi_t=None, seed=0):
    """Assemble the full network, return a dict of handles and the Network.

    Parameters
    ----------
    rates_ta : TimedArray
        Shape (n_steps, 2). Column 0 drives stim_L, column 1 drives stim_R.
    include_chr2 : bool
        If True, patch_A excitatory neurons get a ChR2 photocurrent driven
        by `phi_t` (a dimensionless phi/phi_m TimedArray).
    phi_t : TimedArray or None
        Required if include_chr2 is True.
    seed : int
        Seed for the connection-probability RNG.
    """
    defaultclock.dt = ARCH['dt_ms'] * ms
    np.random.seed(seed)

    # --- Inputs ------------------------------------------------------------
    stim_L = PoissonGroup(ARCH['n_input'], rates='rates_ta(t, 0)',
                          name='stim_L')
    stim_R = PoissonGroup(ARCH['n_input'], rates='rates_ta(t, 1)',
                          name='stim_R')

    # --- Cortical patch_A (perilesional, STDP, opto) -----------------------
    if include_chr2:
        from .neurons import LIF_EQS
        assert phi_t is not None, 'phi_t required when include_chr2=True'
        # Drop `v_thresh_base` — it is a per-neuron state variable in LIF_EQS.
        ns = {k: v for k, v in CORTICAL_PARAMS.items() if k != 'v_thresh_base'}
        ns.update(CHR2_PARAMS)
        # Re-route I_ext ← I_chr2 so the main LIF equation picks up the
        # photocurrent. Replace the parameter line with a subexpression.
        eqs = LIF_EQS.replace(
            'I_ext                                                                    : amp',
            'I_ext = I_chr2                                                           : amp',
        ) + CHR2_EQS
        A_exc = NeuronGroup(
            ARCH['n_A_exc'], eqs,
            threshold='v > v_thresh',
            reset='v = v_reset; theta += theta_plus',
            refractory='tau_ref',
            method='rk4',   # rk4 is stable for the stiff ChR2 rates
            namespace=ns,
            # Same name as the non-chr2 build so `net.restore('post_lesion')`
            # finds matching state — Brian2 store/restore matches by group name.
            name='A_exc',
        )
        A_exc.v = CORTICAL_PARAMS['E_l']
        A_exc.theta = 0 * mV
        A_exc.v_thresh_base = CORTICAL_PARAMS['v_thresh_base']
        A_exc.C1, A_exc.O1, A_exc.O2, A_exc.C2 = 1, 0, 0, 0
        A_inh = make_lif_group(ARCH['n_A_inh'], name='A_inh')
    else:
        A_exc, A_inh = build_cortical_patch(
            ARCH['n_A_exc'], ARCH['n_A_inh'], patch_name='A')

    # --- Cortical patch_B (intact mirror) ---------------------------------
    B_exc, B_inh = build_cortical_patch(
        ARCH['n_B_exc'], ARCH['n_B_inh'], patch_name='B')

    # --- Readout ----------------------------------------------------------
    readout = build_readout_group(ARCH['n_readout'], name='readout')

    # --- Input → patch_A (static, mirrors patch_B) ------------------------
    # Pair-STDP here was unconditionally LTD-dominated for uncorrelated Poisson
    # inputs: A_pre*tau_pre + A_post*tau_post = -1e-5 s → ~-3e-3 weight/trial,
    # collapsing input drive to the w_min floor (~4.5 nS, below the ~9 nS
    # rheobase) within ~30 trials. With the WTA pathway also under-driven
    # (A_inh barely fires), no input selectivity could form anyway. Static
    # synapses give patch_A a stable substrate; all learning now happens at
    # the dopamine-modulated readout.
    S_inL_A = connect_static(stim_L, A_exc, 'exc', p=0.15, w=3.0 * nS,
                             name='in_L_A')
    S_inR_A = connect_static(stim_R, A_exc, 'exc', p=0.15, w=3.0 * nS,
                             name='in_R_A')

    # --- Input → patch_B (static) -----------------------------------------
    # Match the effective drive that patch_A gets via STDP (w_init=0.3 *
    # g_scale=10nS = 3 nS). 1 nS leaves B_exc completely silent under the
    # local inhibition load (p=0.5 B_inh→B_exc at 1 nS).
    S_inL_B = connect_static(stim_L, B_exc, 'exc', p=0.15, w=3.0 * nS,
                             name='in_L_B')
    S_inR_B = connect_static(stim_R, B_exc, 'exc', p=0.15, w=3.0 * nS,
                             name='in_R_B')

    # --- patch_A intra: exc→inh 1-to-1, inh→exc WTA ------------------------
    from brian2 import Synapses
    S_A_ei = Synapses(A_exc, A_inh, model='w : siemens',
                      on_pre='g_e_post += w', name='A_ei')
    # Fan-in: each inhibitory neuron gets one excitatory partner
    # (n_exc = 120, n_inh = 30 → 4:1 fan-in).
    S_A_ei.connect(condition='i % N_post == j')
    S_A_ei.w = 2.0 * nS

    S_A_ie = Synapses(A_inh, A_exc, model='w : siemens',
                      on_pre='g_i_post += w', name='A_ie')
    S_A_ie.connect(condition='i != j')   # all-to-all minus self (WTA)
    S_A_ie.w = 1.5 * nS

    # --- patch_B local inhibition (static) --------------------------------
    S_B_ei = Synapses(B_exc, B_inh, model='w : siemens',
                      on_pre='g_e_post += w', name='B_ei')
    S_B_ei.connect(p=0.5)
    S_B_ei.w = 1.5 * nS
    S_B_ie = Synapses(B_inh, B_exc, model='w : siemens',
                      on_pre='g_i_post += w', name='B_ie')
    S_B_ie.connect(p=0.5)
    S_B_ie.w = 1.0 * nS

    # --- Transcallosal: patch_B inh → patch_A exc -------------------------
    S_B_A_trans = connect_static(B_inh, A_exc, 'inh', p=0.1, w=0.8 * nS,
                                 name='B_to_A_trans')

    # --- Cortex → readout (three-factor dopamine STDP) --------------------
    # w_init=0.5 gives headroom in BOTH directions: discriminating synapses
    # need to potentiate AND complementary synapses need to depress. Earlier
    # w_init=0.7 left only 0.3 of upward headroom and 0.4 down, biasing
    # learning toward saturation at w_max before differentiation could form.
    # At 24·10·5·5e-3 = 6 nS effective drive (mean), with mutual inhibition
    # on the readout this is still in the spiking regime.
    S_A_out = connect_threefactor(A_exc, readout, p=0.2, w_init=0.5,
                                  name='tf_A_out')
    S_B_out = connect_threefactor(B_exc, readout, p=0.2, w_init=0.5,
                                  name='tf_B_out')

    # --- Readout mutual inhibition ----------------------------------------
    S_out_mut = Synapses(readout, readout, model='w : siemens',
                         on_pre='g_i_post += w', name='out_mut')
    S_out_mut.connect(condition='i != j')
    S_out_mut.w = 8.0 * nS

    # --- Monitors ---------------------------------------------------------
    mon_readout = SpikeMonitor(readout,  name='mon_readout')
    mon_Aexc    = SpikeMonitor(A_exc,    name='mon_A_exc')

    groups = [stim_L, stim_R, A_exc, A_inh, B_exc, B_inh, readout]
    syns   = [S_inL_A, S_inR_A, S_inL_B, S_inR_B,
              S_A_ei, S_A_ie, S_B_ei, S_B_ie,
              S_B_A_trans, S_A_out, S_B_out, S_out_mut]
    mons   = [mon_readout, mon_Aexc]
    net = Network(*groups, *syns, *mons)

    return dict(
        net=net,
        stim_L=stim_L, stim_R=stim_R,
        A_exc=A_exc, A_inh=A_inh, B_exc=B_exc, B_inh=B_inh,
        readout=readout,
        stdp_in_A=[S_inL_A, S_inR_A],
        threefactor=[S_A_out, S_B_out],
        inh_A=S_A_ie,
        trans=S_B_A_trans,
        mon_readout=mon_readout,
        mon_Aexc=mon_Aexc,
        include_chr2=include_chr2,
    )


def save_state(handles, filename):
    """Save the learnable state needed to reproduce a phase boundary.

    Avoids Brian2's net.store/restore because it cannot bridge the
    architecture change between the non-chr2 and chr2 builds of A_exc
    (I_ext flips between a state variable and a subexpression).
    """
    # in_L_A/in_R_A are static-conductance siemens now (post-FixA); save raw
    # float values so load_state can use the unit-stripped `.w_` setter.
    np.savez(
        filename,
        in_L_A_w=np.asarray(handles['stdp_in_A'][0].w),
        in_R_A_w=np.asarray(handles['stdp_in_A'][1].w),
        tf_A_out_w=np.asarray(handles['threefactor'][0].w),
        tf_B_out_w=np.asarray(handles['threefactor'][1].w),
        inh_A_w=np.asarray(handles['inh_A'].w),
        A_exc_v_thresh_base_mV=np.asarray(handles['A_exc'].v_thresh_base / mV),
    )


def load_state(handles, filename):
    """Restore weights and the lesion-encoding v_thresh_base.

    Handles architecture mismatches (e.g., loading non-ChR2 state into
    ChR2 networks) by only loading weights for synapses that exist.
    """
    data = np.load(filename, allow_pickle=True)

    # Input→A_exc weights are static siemens floats (post-FixA). Legacy
    # checkpoints stored unitless STDP weights ∈ [0, 1] under `stdp_*_A_w`;
    # convert those to siemens by multiplying by the old 10 nS g_scale so
    # the effective conductance per spike is preserved.
    if 'in_L_A_w' in data.files:
        saved_w_L = data['in_L_A_w']
        saved_w_R = data['in_R_A_w']
    else:
        import warnings
        warnings.warn(
            f'{filename!r} uses legacy `stdp_*_A_w` keys (unitless STDP weights). '
            'Converting to siemens via the old g_scale=10 nS. Re-run the phase '
            'that produced this file to write the new format and remove this warning.',
            stacklevel=2,
        )
        _G_SCALE_LEGACY = 10e-9  # the old connect_stdp default g_scale, in S
        saved_w_L = np.asarray(data['stdp_L_A_w'], dtype=float) * _G_SCALE_LEGACY
        saved_w_R = np.asarray(data['stdp_R_A_w'], dtype=float) * _G_SCALE_LEGACY
    n_saved_L = len(saved_w_L)
    n_saved_R = len(saved_w_R)

    curr_w_L = np.asarray(handles['stdp_in_A'][0].w)
    curr_w_R = np.asarray(handles['stdp_in_A'][1].w)

    if len(curr_w_L) == n_saved_L:
        handles['stdp_in_A'][0].w_ = saved_w_L
    else:
        curr_w_L[:min(len(curr_w_L), n_saved_L)] = saved_w_L[:min(len(curr_w_L), n_saved_L)]
        handles['stdp_in_A'][0].w_ = curr_w_L

    if len(curr_w_R) == n_saved_R:
        handles['stdp_in_A'][1].w_ = saved_w_R
    else:
        curr_w_R[:min(len(curr_w_R), n_saved_R)] = saved_w_R[:min(len(curr_w_R), n_saved_R)]
        handles['stdp_in_A'][1].w_ = curr_w_R

    # Load threefactor (readout) weights, handling architecture mismatch
    saved_tf_A = data['tf_A_out_w']
    saved_tf_B = data['tf_B_out_w']
    curr_tf_A = np.asarray(handles['threefactor'][0].w)
    curr_tf_B = np.asarray(handles['threefactor'][1].w)

    if len(curr_tf_A) == len(saved_tf_A):
        handles['threefactor'][0].w = saved_tf_A
    else:
        curr_tf_A[:min(len(curr_tf_A), len(saved_tf_A))] = saved_tf_A[:min(len(curr_tf_A), len(saved_tf_A))]
        handles['threefactor'][0].w = curr_tf_A

    if len(curr_tf_B) == len(saved_tf_B):
        handles['threefactor'][1].w = saved_tf_B
    else:
        curr_tf_B[:min(len(curr_tf_B), len(saved_tf_B))] = saved_tf_B[:min(len(curr_tf_B), len(saved_tf_B))]
        handles['threefactor'][1].w = curr_tf_B

    # Load GABA weights (inh_A)
    # Saved values are raw siemens floats — use w_ (unit-stripped) setter.
    saved_w_gaba = data['inh_A_w']
    curr_w_gaba = np.asarray(handles['inh_A'].w)
    if len(curr_w_gaba) == len(saved_w_gaba):
        handles['inh_A'].w_ = saved_w_gaba
    else:
        curr_w_gaba[:min(len(curr_w_gaba), len(saved_w_gaba))] = saved_w_gaba[:min(len(curr_w_gaba), len(saved_w_gaba))]
        handles['inh_A'].w_ = curr_w_gaba

    # Load threshold
    handles['A_exc'].v_thresh_base = data['A_exc_v_thresh_base_mV'] * mV


__all__ = ['build_network', 'ARCH', 'save_state', 'load_state']
