"""Verify the chr2 build can restore from a non-chr2 saved state."""
import os, sys
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__) or '.'))

import numpy as np
from brian2 import set_device, defaultclock, ms

from network.model        import build_network
from network.optogenetics import make_phi_timed_array
from utils.encoding       import make_trial_labels, make_rate_timed_array

set_device('runtime')
defaultclock.dt = 0.1 * ms

N = 5
TRIAL_MS = 500.0
labels   = make_trial_labels(N, seed=3)
rates_ta = make_rate_timed_array(labels, trial_ms=TRIAL_MS)

# Build the chr2-enabled network as condition B/C would
pulses = [(k * TRIAL_MS * ms + 10 * ms, k * TRIAL_MS * ms + 20 * ms)
          for k in range(N)]
phi_t = make_phi_timed_array(pulses=pulses,
                              total_duration=(N * TRIAL_MS + 50) * ms,
                              phi_on=2.0)
handles = build_network(rates_ta, include_chr2=True, phi_t=phi_t, seed=3)
net = handles['net']

print('A_exc group name:', handles['A_exc'].name)
print('Has chr2 state vars:',
      hasattr(handles['A_exc'], 'C1'),
      hasattr(handles['A_exc'], 'O1'))

try:
    net.restore('post_lesion', filename='results/state_post_lesion.b2')
    print('Restore succeeded')
    print('  A_exc.v_thresh_base unique:',
          np.unique(np.asarray(handles['A_exc'].v_thresh_base / ms))[:3])
    print('  C1 (should still be 1.0):', float(handles['A_exc'].C1[0]))
except Exception as e:
    print(f'Restore raised: {type(e).__name__}: {e}')

# Try running one trial to confirm the network is functional
try:
    net.run(TRIAL_MS * ms,
             namespace=dict(rates_ta=rates_ta, phi_t=phi_t))
    print('1 trial run with chr2 + restored state: OK')
except Exception as e:
    print(f'Run raised: {type(e).__name__}: {e}')
