"""Verify GABA upregulation/decay assignments handle units correctly."""
import os, sys
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__) or '.'))

import numpy as np
from brian2 import set_device, defaultclock, ms

from network.model    import build_network
from network.lesion   import apply_lesion, upregulate_gaba
from utils.encoding   import make_trial_labels, make_rate_timed_array

set_device('runtime')
defaultclock.dt = 0.1 * ms

labels   = make_trial_labels(5, seed=2)
rates_ta = make_rate_timed_array(labels)
handles  = build_network(rates_ta, include_chr2=False, seed=1)

# Lesion + upregulate GABA
lesioned, survivors = apply_lesion(handles['A_exc'],
                                    fraction=0.35,
                                    rng=np.random.default_rng(7))
print(f'Lesioned {len(lesioned)}/{len(handles["A_exc"])} A_exc neurons.')

baseline_w = upregulate_gaba(handles['inh_A'], factor=1.6)
acute_w    = np.asarray(handles['inh_A'].w)
print(f'baseline_w shape={baseline_w.shape} mean={baseline_w.mean():.3e}')
print(f'acute_w     shape={acute_w.shape} mean={acute_w.mean():.3e}')

# Now apply GABA decay (as 03 does in the loop)
for frac in [1.0, 0.7, 0.3, 0.0]:
    try:
        handles['inh_A'].w_ = baseline_w + (acute_w - baseline_w) * frac
        cur = np.asarray(handles['inh_A'].w)
        print(f'  frac={frac:.1f} -> w mean = {cur.mean():.3e} OK')
    except Exception as e:
        print(f'  frac={frac:.1f} -> raised {type(e).__name__}: {e}')
        break

# Test running a trial after lesion + GABA upregulation
try:
    handles['net'].run(500 * ms, namespace=dict(rates_ta=rates_ta))
    print('Trial run after lesion: OK')
except Exception as e:
    print(f'Trial run raised: {type(e).__name__}: {e}')
