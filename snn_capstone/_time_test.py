"""Time how long each trial takes to estimate full notebook runtime."""
import os, sys, time
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__) or '.'))

from brian2 import set_device, defaultclock, ms
from network.model import build_network
from utils.encoding import make_trial_labels, make_rate_timed_array

set_device('runtime')
defaultclock.dt = 0.1 * ms

N_WARM = 3
N_TIMED = 10
TRIAL_MS = 500.0
N_TRIALS = N_WARM + N_TIMED

labels   = make_trial_labels(N_TRIALS, seed=1)
rates_ta = make_rate_timed_array(labels, trial_ms=TRIAL_MS)

t0 = time.time()
handles = build_network(rates_ta, include_chr2=False, seed=1)
print(f'build: {time.time() - t0:.1f}s')
net = handles['net']

t0 = time.time()
for _ in range(N_WARM):
    net.run(TRIAL_MS * ms, namespace=dict(rates_ta=rates_ta))
print(f'warmup ({N_WARM} trials): {time.time() - t0:.1f}s')

t0 = time.time()
for _ in range(N_TIMED):
    net.run(TRIAL_MS * ms, namespace=dict(rates_ta=rates_ta))
elapsed = time.time() - t0
print(f'timed ({N_TIMED} trials): {elapsed:.1f}s ({elapsed/N_TIMED:.2f}s/trial)')
print(f'estimate for 500 trials: {500*elapsed/N_TIMED/60:.1f} min')
