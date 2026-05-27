"""Verify save_state/load_state survives non-chr2 → chr2 architecture switch."""
import os, sys
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__) or '.'))

import numpy as np
from brian2 import set_device, defaultclock, ms, nS

from network.model        import build_network, save_state, load_state
from network.optogenetics import make_phi_timed_array
from utils.encoding       import make_trial_labels, make_rate_timed_array

set_device('runtime')
defaultclock.dt = 0.1 * ms

N = 5
TRIAL_MS = 500.0
labels   = make_trial_labels(N, seed=3)
rates_ta = make_rate_timed_array(labels, trial_ms=TRIAL_MS)

# Build a non-chr2 network, perturb its weights so save is not all-defaults,
# and save state.
h1 = build_network(rates_ta, include_chr2=False, seed=3)
h1['stdp_in_A'][0].w = 0.42 * nS  # static-conductance siemens (post-FixA)
h1['threefactor'][0].w = 0.71
h1['inh_A'].w_ = np.full(len(h1['inh_A']), 2.5e-9)
import numpy as _np
v = _np.asarray(h1['A_exc'].v_thresh_base / (1e-3))  # mV
v[:5] = 1000.0
from brian2 import mV
h1['A_exc'].v_thresh_base = v * mV
save_state(h1, '_smoke_state.npz')
print('Saved smoke state.')

# Now build a chr2-enabled network, restore state, run 1 trial.
pulses = [(k * TRIAL_MS * ms + 10 * ms, k * TRIAL_MS * ms + 20 * ms) for k in range(N)]
phi_t = make_phi_timed_array(pulses=pulses,
                              total_duration=(N * TRIAL_MS + 50) * ms,
                              phi_on=2.0)
h2 = build_network(rates_ta, include_chr2=True, phi_t=phi_t, seed=3)
load_state(h2, '_smoke_state.npz')
print('Restored into chr2 network.')

# Verify the values match.
import numpy as np
w1 = float(np.asarray(h2['stdp_in_A'][0].w)[0])
w2 = float(np.asarray(h2['threefactor'][0].w)[0])
w3 = float(np.asarray(h2['inh_A'].w)[0])
v0 = float(np.asarray(h2['A_exc'].v_thresh_base / mV)[0])
print(f'  in_L_A.w[0]={w1} (expect 4.2e-10)')
print(f'  tf_A_out.w[0]={w2} (expect 0.71)')
print(f'  inh_A.w[0]={w3} (expect 2.5e-9)')
print(f'  A_exc.v_thresh_base[0]={v0} mV (expect 1000.0)')

# Run one trial to confirm chr2 build is functional with restored state.
try:
    h2['net'].run(TRIAL_MS * ms,
                  namespace=dict(rates_ta=rates_ta, phi_t=phi_t))
    print('1 trial (chr2 + restored state): OK')
except Exception as e:
    print(f'Run raised: {type(e).__name__}: {e}')

os.remove('_smoke_state.npz')
print('Cleaned up.')
