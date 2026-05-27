"""Quick diagnostic of the baseline network — spike rates, weight movement."""
import os, sys
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__) or '.'))

import numpy as np
from brian2 import set_device, defaultclock, ms, SpikeMonitor

from network.model    import build_network
from network.synapses import deliver_dopamine, clip_weights
from utils.encoding   import make_trial_labels, make_rate_timed_array

set_device('runtime')
defaultclock.dt = 0.1 * ms

N_TRIALS = 10
TRIAL_MS = 500.0

labels   = make_trial_labels(N_TRIALS, seed=1)
rates_ta = make_rate_timed_array(labels, trial_ms=TRIAL_MS)

handles = build_network(rates_ta, include_chr2=False, seed=1)
net = handles['net']

# Add monitors for B_exc to see if it spikes
mon_B = SpikeMonitor(handles['B_exc'], name='mon_B_diag')
net.add(mon_B)

mon_readout = handles['mon_readout']
mon_Aexc    = handles['mon_Aexc']
tf_syns     = handles['threefactor']

print(f'Initial A->out w: mean={np.asarray(tf_syns[0].w).mean():.4f} '
      f'std={np.asarray(tf_syns[0].w).std():.4f}')
print(f'Initial B->out w: mean={np.asarray(tf_syns[1].w).mean():.4f} '
      f'std={np.asarray(tf_syns[1].w).std():.4f}')
print(f'A->out has {len(tf_syns[0])} synapses')
print(f'B->out has {len(tf_syns[1])} synapses')

for trial in range(N_TRIALS):
    n_R_before = mon_readout.num_spikes
    n_A_before = mon_Aexc.num_spikes
    n_B_before = mon_B.num_spikes
    net.run(TRIAL_MS * ms, namespace=dict(rates_ta=rates_ta))
    nR = mon_readout.num_spikes - n_R_before
    nA = mon_Aexc.num_spikes - n_A_before
    nB = mon_B.num_spikes - n_B_before
    wA = np.asarray(tf_syns[0].w)
    wB = np.asarray(tf_syns[1].w)
    print(f'  trial {trial+1:2d} ({labels[trial]}): A_exc={nA:5d} B_exc={nB:5d} '
          f'readout={nR:3d} | wA mean={wA.mean():.4f}/std={wA.std():.4f} '
          f'wB mean={wB.mean():.4f}/std={wB.std():.4f}')
    deliver_dopamine(tf_syns, 1.0 if trial % 2 == 0 else -1.0)
    clip_weights(tf_syns)

# Per-trial readout breakdown by neuron index
import collections
tms = np.asarray(mon_readout.t) * 1000.0
idx = np.asarray(mon_readout.i)
tr  = (tms // TRIAL_MS).astype(int)
counts = collections.Counter(zip(tr.tolist(), idx.tolist()))
print('\nReadout L/R counts per trial:')
for t in range(N_TRIALS):
    print(f'  trial {t+1:2d} ({labels[t]}): L={counts.get((t,0),0):3d} '
          f'R={counts.get((t,1),0):3d}')
