"""50-trial learning sanity check after the synapse param fixes."""
import os, sys, time
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__) or '.'))

import numpy as np
from brian2 import set_device, defaultclock, ms

from network.model    import build_network
from network.synapses import deliver_dopamine, clip_weights
from utils.encoding   import make_trial_labels, make_rate_timed_array
from utils.analysis   import decisions_from_spikemon, rolling_accuracy

set_device('runtime')
defaultclock.dt = 0.1 * ms

N_TRIALS = 80
TRIAL_MS = 500.0

labels   = make_trial_labels(N_TRIALS, seed=1)
rates_ta = make_rate_timed_array(labels, trial_ms=TRIAL_MS)
handles  = build_network(rates_ta, include_chr2=False, seed=1)
net = handles['net']
mon_readout = handles['mon_readout']
tf_syns     = handles['threefactor']

correct_hist = np.zeros(N_TRIALS, dtype=bool)
t0 = time.time()
for trial in range(N_TRIALS):
    net.run(TRIAL_MS * ms, namespace=dict(rates_ta=rates_ta))
    d = decisions_from_spikemon(mon_readout, labels[:trial + 1],
                                 trial_ms=TRIAL_MS)
    correct_hist[trial] = d['correct'][trial]
    deliver_dopamine(tf_syns, 1.0 if d['correct'][trial] else -1.0)
    clip_weights(tf_syns)
    if (trial + 1) % 20 == 0:
        wA = np.asarray(tf_syns[0].w)
        wB = np.asarray(tf_syns[1].w)
        roll = rolling_accuracy(correct_hist[:trial + 1], window=20)[-1]
        print(f'  trial {trial+1:3d} | acc={roll:.2%} | '
              f'wA m={wA.mean():.3f}/s={wA.std():.3f} '
              f'wB m={wB.mean():.3f}/s={wB.std():.3f}')

print(f'\nElapsed: {time.time()-t0:.0f}s')
print(f'Final 20-trial rolling acc: {rolling_accuracy(correct_hist, 20)[-1]:.2%}')
print(f'Block accs: '
      f'{correct_hist[:20].mean():.2%}/{correct_hist[20:40].mean():.2%}/'
      f'{correct_hist[40:60].mean():.2%}/{correct_hist[60:].mean():.2%}')
