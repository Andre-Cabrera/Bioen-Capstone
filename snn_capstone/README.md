# SNN Capstone: Y-Maze Decision + Stroke Recovery via Optogenetic STDP

A Brian2-based spiking neural network capstone project simulating a rodent
Y-maze decision task and comparing three post-lesion recovery methods.

## Scientific question

After a focal lesion to the decision circuit (perilesional cortex),
which recovery method best restores behavioral performance?

1. **A** Passive STDP recovery
2. **B** Optogenetic STDP with +10 ms offset (→ LTD direction)
3. **C** Optogenetic STDP with +25 ms offset (→ LTP direction)

Offsets are drawn from Cramer et al. 2017 paired-associative stimulation
data in human post-stroke cortex (PMC5352696).

## Architecture

Four populations:

- **Input**: 2 × 50 Poisson neurons (stim_L, stim_R) firing at 60 Hz
- **patch_A** (perilesional): 120 exc + 30 inh conductance-based LIF, WTA,
  STDP on exc synapses, ChR2 on survivors
- **patch_B** (intact mirror): 100 conductance-based LIF, transcallosal
  inhibition to patch_A
- **Readout**: 2 LIF neurons (action_L, action_R), mutual inhibition,
  three-factor dopamine-gated STDP

## Build order

Run the notebooks in order. Each imports from `network/` and `utils/`,
so they are independent once the modules are written.

1. `00_environment_check.ipynb` — verify Brian2 and resolve PyRhO status
2. `01_lif_stdp_core.ipynb` — Phase 1: build and train baseline network
3. `02_lesion.ipynb` — Phase 2: lesion + GABA upregulation
4. `03_recovery.ipynb` — Phase 3 (passive) and Phase 4 (opto, +10/+25 ms)
5. `04_figures.ipynb` — publication figures from saved `results/*.npz`

## Layout

```
snn_capstone/
├── 00_environment_check.ipynb
├── 01_lif_stdp_core.ipynb
├── 02_lesion.ipynb
├── 03_recovery.ipynb
├── 04_figures.ipynb
├── network/
│   ├── __init__.py
│   ├── neurons.py
│   ├── synapses.py
│   ├── lesion.py
│   └── optogenetics.py
├── utils/
│   ├── __init__.py
│   ├── encoding.py
│   ├── analysis.py
│   └── plotting.py
├── results/
├── requirements.txt
└── README.md
```

## Brian2 conventions

- Always `set_device('runtime')` — no cpp_standalone.
- `net.store('baseline')` / `net.store('post_lesion')` at phase transitions.
- Save `np.savez()` after each phase into `results/`.
