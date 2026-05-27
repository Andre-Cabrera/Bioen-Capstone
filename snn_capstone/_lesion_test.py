"""Test whether apply_lesion actually mutates v_thresh_base."""
import os, sys
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__) or '.'))

import numpy as np
from brian2 import set_device, defaultclock, ms, mV
from network.neurons import make_lif_group
from network.lesion import apply_lesion

set_device('runtime')
defaultclock.dt = 0.1 * ms

G = make_lif_group(10, name='test_grp')
print('Before lesion:')
try:
    print(f'  group.v_thresh_base type: {type(G.v_thresh_base)}')
    print(f'  value: {G.v_thresh_base}')
except Exception as e:
    print(f'  raised: {type(e).__name__}: {e}')

try:
    lesioned, survivors = apply_lesion(G, fraction=0.3,
                                        rng=np.random.default_rng(0))
    print(f'\nLesioned: {lesioned}')
    print(f'Survivors: {survivors}')
    print(f'  group.v_thresh_base after: {G.v_thresh_base}')
except Exception as e:
    print(f'\napply_lesion raised: {type(e).__name__}: {e}')
