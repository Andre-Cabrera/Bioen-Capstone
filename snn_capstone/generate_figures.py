"""
generate_figures.py — Offline figure generation from saved NPZ checkpoints.

Usage
-----
    python generate_figures.py                          # auto-discovers NPZ files in cwd
    python generate_figures.py --npz-dir /path/to/npz  # explicit NPZ location
    python generate_figures.py --out-dir /path/to/out  # explicit output location
    python generate_figures.py --npz-dir /data/run2 --out-dir /figures/run2

The script looks for these NPZ files (all optional — it skips figures whose data
is absent and tells you which ones were skipped):
    phase1_baseline.npz
    phase2_lesion.npz
    phase3_4_recovery.npz
    state_baseline.npz
    state_post_lesion.npz

Output folders created under --out-dir:
    overview/          high-level accuracy summary for each phase
    weight_dynamics/   weight mean histories, final distributions, bimodality
    decision_analysis/ per-trial decisions, choice bias, confusion
    lesion_spatial/    lesioned vs survivor indices, GABA weight shift
    condition_compare/ side-by-side A/B/C recovery metrics
"""

from __future__ import annotations

import argparse
import os
import sys
import warnings

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# ── CLI ───────────────────────────────────────────────────────────────────────

def _parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--npz-dir', default=None,
                   help='Directory containing the .npz files. '
                        'Defaults to the current working directory.')
    p.add_argument('--out-dir', default=None,
                   help='Root directory for output figures. '
                        'Defaults to <npz-dir>/figures.')
    p.add_argument('--dpi', type=int, default=150,
                   help='Resolution for saved PNGs (default 150).')
    return p.parse_args()


# ── NPZ loading ───────────────────────────────────────────────────────────────

def _load(npz_dir: str, name: str):
    """Load an NPZ file if it exists; return None with a warning if not."""
    path = os.path.join(npz_dir, name)
    if not os.path.exists(path):
        warnings.warn(f'[skip] {name} not found — related figures will be skipped.')
        return None
    return np.load(path, allow_pickle=True)


# ── shared style ──────────────────────────────────────────────────────────────

COLORS = {
    'A': '#546E7A',   # passive — slate
    'B': '#E65100',   # +10 ms LTD — orange
    'C': '#1B5E20',   # +25 ms LTP — green
}
CRIT_THRESHOLD = 0.70

matplotlib.rcParams.update({
    'font.family': 'DejaVu Sans',
    'axes.spines.top': False,
    'axes.spines.right': False,
    'figure.dpi': 100,
})


def _save(fig, folder: str, name: str, dpi: int):
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, name)
    fig.savefig(path, dpi=dpi, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'  saved  {path}')


def _rolling(correct, window=20):
    correct = np.asarray(correct, dtype=float)
    if len(correct) < window:
        return np.cumsum(correct) / np.arange(1, len(correct) + 1)
    kernel = np.ones(window) / window
    ramp = np.cumsum(correct[:window]) / np.arange(1, window + 1)
    return np.concatenate([ramp[:window - 1], np.convolve(correct, kernel, mode='valid')])


def _t_crit(rolling_acc, threshold=CRIT_THRESHOLD):
    hits = np.where(np.asarray(rolling_acc) >= threshold)[0]
    return int(hits[0]) if len(hits) else -1


def _weight_stats(w):
    w = np.asarray(w, dtype=float)
    frac_low  = float(np.mean(w < 0.1))
    frac_high = float(np.mean(w > 0.9))
    return dict(mean=w.mean(), std=w.std(),
                frac_low=frac_low, frac_high=frac_high,
                bimodality=frac_low + frac_high)


# ═══════════════════════════════════════════════════════════════════════════════
# OVERVIEW
# ═══════════════════════════════════════════════════════════════════════════════

def fig_overview_accuracy(p1, p2, p3, folder, dpi):
    """Single panel per phase showing rolling accuracy."""
    phases = []
    if p1 is not None:
        phases.append(('Phase 1 — Baseline', p1['rolling'], None, 'tab:blue'))
    if p2 is not None:
        phases.append(('Phase 2 — Post-Lesion Probe', p2['rolling'], None, 'tab:red'))
    if p3 is not None:
        for key, label, col in [
            ('A_rolling', 'Cond. A — passive',      COLORS['A']),
            ('B_rolling', 'Cond. B — opto +10 ms',  COLORS['B']),
            ('C_rolling', 'Cond. C — opto +25 ms',  COLORS['C']),
        ]:
            phases.append((f'Phase 3/4 {label}', p3[key], None, col))

    n = len(phases)
    if n == 0:
        return
    fig, axes = plt.subplots(1, n, figsize=(4.5 * n, 4), sharey=True)
    if n == 1:
        axes = [axes]

    for ax, (title, rolling, _, color) in zip(axes, phases):
        ax.plot(rolling, color=color, lw=1.5)
        ax.axhline(CRIT_THRESHOLD, ls='--', color='gray', lw=0.8, label='70% criterion')
        ax.axhline(0.5, ls=':', color='gray', lw=0.8, label='chance')
        ax.set_ylim(0, 1)
        ax.set_xlabel('trial')
        ax.set_title(title, fontsize=9)
    axes[0].set_ylabel('rolling accuracy (window=20)')
    axes[0].legend(fontsize=7, loc='lower right')
    fig.suptitle('Overview — Rolling Accuracy by Phase', fontweight='bold')
    fig.tight_layout()
    _save(fig, folder, 'overview_accuracy_all_phases.png', dpi)


def fig_overview_bar(p1, p2, p3, folder, dpi):
    """Bar chart of final accuracy per phase / condition."""
    labels, values, colors = [], [], []
    if p1 is not None:
        labels.append('Baseline\n(end)');     values.append(float(p1['final_acc']));     colors.append('tab:blue')
    if p2 is not None:
        post_acc = float(p2['correct'].mean())
        labels.append('Post-lesion\nprobe');  values.append(post_acc);                   colors.append('tab:red')
    if p3 is not None:
        for key, lab, col in [
            ('A_final_acc', 'Cond. A\npassive',     COLORS['A']),
            ('B_final_acc', 'Cond. B\n+10 ms',      COLORS['B']),
            ('C_final_acc', 'Cond. C\n+25 ms',      COLORS['C']),
        ]:
            labels.append(lab); values.append(float(p3[key])); colors.append(col)
    if not labels:
        return

    fig, ax = plt.subplots(figsize=(max(5, 1.5 * len(labels)), 4))
    bars = ax.bar(labels, values, color=colors, edgecolor='k', linewidth=0.6)
    ax.axhline(CRIT_THRESHOLD, ls='--', color='gray', lw=0.8, label='70% criterion')
    ax.axhline(0.5, ls=':', color='gray', lw=0.8, label='chance')
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.02, f'{v:.1%}',
                ha='center', va='bottom', fontsize=8)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel('accuracy')
    ax.legend(fontsize=8)
    ax.set_title('Final Accuracy per Phase / Condition', fontweight='bold')
    fig.tight_layout()
    _save(fig, folder, 'overview_final_accuracy_bar.png', dpi)


# ═══════════════════════════════════════════════════════════════════════════════
# WEIGHT DYNAMICS
# ═══════════════════════════════════════════════════════════════════════════════

def fig_weight_mean_history(p1, folder, dpi):
    """A_exc→readout and B_exc→readout weight mean over baseline training."""
    if p1 is None:
        return
    fig, ax = plt.subplots(figsize=(8, 4))
    trials = np.arange(len(p1['wA_mean_hist']))
    ax.plot(trials, p1['wA_mean_hist'], label='A_exc→readout mean', color='tab:blue', lw=1.5)
    ax.plot(trials, p1['wB_mean_hist'], label='B_exc→readout mean', color='tab:orange', lw=1.5)
    if 'wA_std_hist' in p1.files:
        ax.fill_between(trials,
                        p1['wA_mean_hist'] - p1['wA_std_hist'],
                        p1['wA_mean_hist'] + p1['wA_std_hist'],
                        alpha=0.18, color='tab:blue')
    ax.set_xlabel('trial')
    ax.set_ylabel('mean synaptic weight')
    ax.set_title('Weight Mean History — Phase 1 Baseline', fontweight='bold')
    ax.legend(fontsize=8)
    fig.tight_layout()
    _save(fig, folder, 'weight_mean_history_baseline.png', dpi)


def fig_weight_distributions(p1, p3, state_b, state_l, folder, dpi):
    """Final weight distributions at key checkpoints."""
    panels = []

    if state_b is not None:
        panels.append(('Baseline state\nA→readout', state_b['tf_A_out_w'], 'tab:blue'))
        panels.append(('Baseline state\nB→readout', state_b['tf_B_out_w'], 'tab:cyan'))

    if state_l is not None:
        panels.append(('Post-lesion state\nA→readout', state_l['tf_A_out_w'], 'tab:red'))

    if p3 is not None:
        for key, label, col in [
            ('A_w_A_out', 'Cond. A end\nA→readout', COLORS['A']),
            ('B_w_A_out', 'Cond. B end\nA→readout', COLORS['B']),
            ('C_w_A_out', 'Cond. C end\nA→readout', COLORS['C']),
        ]:
            panels.append((label, p3[key], col))

    if not panels:
        return

    n = len(panels)
    fig, axes = plt.subplots(1, n, figsize=(3.2 * n, 3.5), sharey=False)
    if n == 1:
        axes = [axes]

    for ax, (title, w, color) in zip(axes, panels):
        w = np.asarray(w, dtype=float)
        ax.hist(w, bins=30, color=color, edgecolor='k', linewidth=0.4, alpha=0.85)
        stats = _weight_stats(w)
        ax.set_title(f'{title}\nbimod={stats["bimodality"]:.2f}  μ={stats["mean"]:.3f}',
                     fontsize=8)
        ax.set_xlabel('weight')
        ax.axvline(w.mean(), color='k', ls='--', lw=0.8)
    axes[0].set_ylabel('count')
    fig.suptitle('Synaptic Weight Distributions at Key Checkpoints', fontweight='bold')
    fig.tight_layout()
    _save(fig, folder, 'weight_distributions_checkpoints.png', dpi)


def fig_weight_bimodality_summary(p3, folder, dpi):
    """Bar chart of bimodality index across conditions."""
    if p3 is None:
        return

    entries = []
    for cond in 'ABC':
        for target, tlab in [('A_out', 'A→read'), ('B_out', 'B→read')]:
            key = f'{cond}_w_{target}'
            if key in p3.files:
                stats = _weight_stats(p3[key])
                entries.append((f'{cond} / {tlab}', stats['bimodality'], COLORS[cond]))

    if not entries:
        return

    labels, values, colors = zip(*entries)
    fig, ax = plt.subplots(figsize=(max(5, 1.4 * len(labels)), 4))
    bars = ax.bar(labels, values, color=colors, edgecolor='k', linewidth=0.6)
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.01, f'{v:.2f}',
                ha='center', va='bottom', fontsize=8)
    ax.set_ylabel('bimodality index (frac<0.1 + frac>0.9)')
    ax.set_title('Bimodality Index by Condition & Pathway', fontweight='bold')
    ax.set_ylim(0, 1.1)
    fig.tight_layout()
    _save(fig, folder, 'weight_bimodality_summary.png', dpi)


def fig_gaba_shift(p2, folder, dpi):
    """Baseline vs acute GABA weight distribution shift."""
    if p2 is None or 'baseline_gaba_w' not in p2.files:
        return
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(p2['baseline_gaba_w'], bins=40, alpha=0.6, label='Baseline GABA', color='tab:blue')
    ax.hist(p2['acute_gaba_w'],    bins=40, alpha=0.6, label='Acute GABA (x1.6)', color='tab:red')
    ax.set_xlabel('conductance weight')
    ax.set_ylabel('count')
    ax.set_title('GABA Weight Distribution — Baseline vs. Acute Lesion Phase', fontweight='bold')
    ax.legend(fontsize=9)
    fig.tight_layout()
    _save(fig, folder, 'weight_gaba_shift.png', dpi)


# ═══════════════════════════════════════════════════════════════════════════════
# DECISION ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════════

def _choice_bias(decisions, labels):
    """Fraction of L choices per trial block of 10, and per-label accuracy."""
    decisions = np.asarray(decisions)
    labels    = np.asarray(labels)
    frac_L    = np.array([np.mean(decisions[i:i+10] == 'L') for i in range(0, len(decisions), 10)])
    acc_L     = np.mean(decisions[labels == 'L'] == 'L') if np.any(labels == 'L') else float('nan')
    acc_R     = np.mean(decisions[labels == 'R'] == 'R') if np.any(labels == 'R') else float('nan')
    return frac_L, acc_L, acc_R


def fig_decision_baseline(p1, folder, dpi):
    if p1 is None or 'decisions' not in p1.files:
        return
    decisions = p1['decisions']
    labels    = p1['labels']
    frac_L, acc_L, acc_R = _choice_bias(decisions, labels)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    # Choice bias over training
    x = np.arange(len(frac_L)) * 10
    axes[0].plot(x, frac_L, color='tab:blue', lw=1.5)
    axes[0].axhline(0.5, ls='--', color='gray', lw=0.8, label='unbiased')
    axes[0].set_ylim(0, 1)
    axes[0].set_xlabel('trial')
    axes[0].set_ylabel('fraction Left choices (per 10 trials)')
    axes[0].set_title('Choice bias — Baseline Training')
    axes[0].legend(fontsize=8)

    # Per-label accuracy bar
    axes[1].bar(['Label=L', 'Label=R'], [acc_L, acc_R],
                color=['#1565C0', '#B71C1C'], edgecolor='k')
    axes[1].axhline(0.5, ls=':', color='gray', lw=0.8)
    axes[1].set_ylim(0, 1)
    axes[1].set_ylabel('accuracy')
    axes[1].set_title(f'Per-label accuracy — Baseline\nL={acc_L:.1%}  R={acc_R:.1%}')
    for ax in axes:
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    fig.suptitle('Decision Analysis — Phase 1 Baseline', fontweight='bold')
    fig.tight_layout()
    _save(fig, folder, 'decision_baseline.png', dpi)


def fig_decision_spike_counts(p1, p2, folder, dpi):
    """Mean spike counts (readout L vs R) across baseline and lesion probe."""
    panels = []
    if p1 is not None and 'counts_L' in p1.files:
        panels.append(('Baseline', p1['counts_L'], p1['counts_R'], 'tab:blue'))
    if p2 is not None and 'counts_L' in p2.files:
        panels.append(('Post-lesion probe', p2['counts_L'], p2['counts_R'], 'tab:red'))
    if not panels:
        return

    fig, axes = plt.subplots(1, len(panels), figsize=(5.5 * len(panels), 4), sharey=False)
    if len(panels) == 1:
        axes = [axes]

    for ax, (title, cL, cR, color) in zip(axes, panels):
        trials = np.arange(len(cL))
        ax.plot(trials, cL, label='readout L spikes', color='tab:blue',   alpha=0.7, lw=1.0)
        ax.plot(trials, cR, label='readout R spikes', color='tab:orange',  alpha=0.7, lw=1.0)
        ax.set_xlabel('trial')
        ax.set_ylabel('spike count')
        ax.set_title(f'{title}\nL mean={cL.mean():.1f}  R mean={cR.mean():.1f}')
        ax.legend(fontsize=8)

    fig.suptitle('Readout Spike Counts per Trial', fontweight='bold')
    fig.tight_layout()
    _save(fig, folder, 'decision_readout_spike_counts.png', dpi)


def fig_decision_recovery_bias(p3, folder, dpi):
    """Choice bias during recovery for each condition."""
    if p3 is None or 'labels' not in p3.files:
        return

    labels = p3['labels']
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)

    for ax, cond in zip(axes, 'ABC'):
        key = f'{cond}_correct'
        if key not in p3.files:
            ax.set_visible(False)
            continue
        decisions_key = None  # decisions not always saved in p3
        # Reconstruct bias from counts if available
        cL_key, cR_key = f'{cond}_counts_L', f'{cond}_counts_R'
        if cL_key in p3.files:
            cL, cR = p3[cL_key], p3[cR_key]
            frac_L = np.array([np.mean((cL[i:i+10] > cR[i:i+10])) for i in range(0, len(cL), 10)])
        else:
            # Approximate from correct + labels
            correct = p3[key]
            frac_L = np.array([np.mean(labels[i:i+10] == 'L') for i in range(0, len(correct), 10)])

        x = np.arange(len(frac_L)) * 10
        ax.plot(x, frac_L, color=COLORS[cond], lw=1.5)
        ax.axhline(0.5, ls='--', color='gray', lw=0.8)
        ax.set_ylim(0, 1)
        ax.set_xlabel('trial')
        ax.set_title(f'Cond. {cond}')

    axes[0].set_ylabel('fraction Left choices (per 10 trials)')
    fig.suptitle('Choice Bias During Recovery — All Conditions', fontweight='bold')
    fig.tight_layout()
    _save(fig, folder, 'decision_recovery_choice_bias.png', dpi)


# ═══════════════════════════════════════════════════════════════════════════════
# LESION SPATIAL
# ═══════════════════════════════════════════════════════════════════════════════

def fig_lesion_indices(p2, folder, dpi):
    """Which neurons were silenced vs survived."""
    if p2 is None or 'lesioned' not in p2.files:
        return
    lesioned  = np.asarray(p2['lesioned'])
    survivors = np.asarray(p2['survivors'])
    n_total   = len(lesioned) + len(survivors)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    # Dot plot of neuron indices
    ax = axes[0]
    ax.scatter(survivors, np.zeros(len(survivors)), s=8,  color='tab:blue',  alpha=0.6, label=f'survivors ({len(survivors)})')
    ax.scatter(lesioned,  np.ones(len(lesioned)),   s=8,  color='tab:red',   alpha=0.8, label=f'lesioned ({len(lesioned)})')
    ax.set_yticks([0, 1])
    ax.set_yticklabels(['survivors', 'lesioned'])
    ax.set_xlabel('neuron index (A_exc population)')
    ax.set_title(f'Lesioned vs Surviving Neurons\n'
                 f'{len(lesioned)}/{n_total} = {len(lesioned)/n_total:.1%} silenced')
    ax.legend(fontsize=8, loc='upper right')

    # Histogram of lesioned indices
    ax2 = axes[1]
    ax2.hist(lesioned,  bins=20, color='tab:red',  alpha=0.7, label='lesioned',  edgecolor='k', lw=0.4)
    ax2.hist(survivors, bins=20, color='tab:blue', alpha=0.5, label='survivors', edgecolor='k', lw=0.4)
    ax2.set_xlabel('neuron index')
    ax2.set_ylabel('count')
    ax2.set_title('Index Distribution of Lesioned/Surviving Neurons')
    ax2.legend(fontsize=8)

    fig.suptitle('Lesion Spatial Profile — A_exc Population', fontweight='bold')
    fig.tight_layout()
    _save(fig, folder, 'lesion_spatial_indices.png', dpi)


def fig_lesion_gaba_spatial(p2, state_b, folder, dpi):
    """GABA weight change magnitude across synapse indices."""
    if p2 is None or 'baseline_gaba_w' not in p2.files:
        return

    baseline = np.asarray(p2['baseline_gaba_w'])
    acute    = np.asarray(p2['acute_gaba_w'])
    delta    = acute - baseline

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    ax = axes[0]
    ax.plot(delta, color='tab:red', lw=0.6, alpha=0.7)
    ax.axhline(0, color='gray', lw=0.8, ls='--')
    ax.set_xlabel('synapse index')
    ax.set_ylabel('Δ conductance weight')
    ax.set_title('GABA Weight Change (acute − baseline)\nper synapse')

    ax2 = axes[1]
    ax2.hist(delta, bins=50, color='tab:red', alpha=0.75, edgecolor='k', lw=0.3)
    ax2.axvline(0, color='gray', ls='--', lw=0.8)
    ax2.set_xlabel('Δ conductance weight')
    ax2.set_ylabel('count')
    ax2.set_title(f'Distribution of GABA Δ\nmean={delta.mean():.4f}  std={delta.std():.4f}')

    fig.suptitle('Lesion — GABA Conductance Upregulation', fontweight='bold')
    fig.tight_layout()
    _save(fig, folder, 'lesion_gaba_spatial.png', dpi)


def fig_lesion_readout_weights(p2, state_b, state_l, folder, dpi):
    """A→readout weight change after lesion using state NPZs."""
    if state_b is None or state_l is None:
        return

    w_pre  = np.asarray(state_b['tf_A_out_w'])
    w_post = np.asarray(state_l['tf_A_out_w'])

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))

    axes[0].hist(w_pre,  bins=25, color='tab:blue', edgecolor='k', lw=0.4, alpha=0.85)
    axes[0].set_title('A→readout\nPre-lesion (state_baseline)')
    axes[0].set_xlabel('weight')

    axes[1].hist(w_post, bins=25, color='tab:red',  edgecolor='k', lw=0.4, alpha=0.85)
    axes[1].set_title('A→readout\nPost-lesion (state_post_lesion)')
    axes[1].set_xlabel('weight')

    delta = w_post - w_pre
    axes[2].bar(np.arange(len(delta)), delta,
                color=np.where(delta >= 0, 'tab:blue', 'tab:red'), edgecolor='none')
    axes[2].axhline(0, color='k', lw=0.6)
    axes[2].set_xlabel('readout synapse index')
    axes[2].set_ylabel('Δ weight')
    axes[2].set_title('Per-synapse Δ weight (post − pre)')

    for ax in axes:
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    fig.suptitle('Lesion Impact on A→Readout Weights', fontweight='bold')
    fig.tight_layout()
    _save(fig, folder, 'lesion_readout_weights.png', dpi)


# ═══════════════════════════════════════════════════════════════════════════════
# CONDITION COMPARE
# ═══════════════════════════════════════════════════════════════════════════════

def fig_condition_recovery_curves(p3, folder, dpi):
    if p3 is None:
        return
    fig, ax = plt.subplots(figsize=(9, 5))
    for cond, label, col in [
        ('A', 'Cond. A — passive STDP', COLORS['A']),
        ('B', 'Cond. B — opto +10 ms (LTD)', COLORS['B']),
        ('C', 'Cond. C — opto +25 ms (LTP)', COLORS['C']),
    ]:
        key = f'{cond}_rolling'
        if key not in p3.files:
            continue
        rolling = np.asarray(p3[key])
        ax.plot(rolling, label=label, color=col, lw=2.0)
        tc = int(p3[f'{cond}_t_crit'])
        if tc >= 0:
            ax.axvline(tc, color=col, ls='--', lw=1.0, alpha=0.7)
            ax.text(tc + 1, 0.06, f'{cond}@{tc}', color=col, fontsize=7)

    ax.axhline(CRIT_THRESHOLD, ls='--', color='gray', lw=0.8, label='70% criterion')
    ax.axhline(0.5, ls=':', color='gray', lw=0.8, label='chance')
    ax.set_ylim(0, 1)
    ax.set_xlabel('trial')
    ax.set_ylabel('rolling accuracy (window=20)')
    ax.legend(fontsize=8, loc='lower right')
    ax.set_title('Recovery Curves — All Conditions', fontweight='bold')
    fig.tight_layout()
    _save(fig, folder, 'condition_recovery_curves.png', dpi)


def fig_condition_trials_to_criterion(p3, folder, dpi):
    if p3 is None:
        return
    labels, values, colors = [], [], []
    for cond, label, col in [
        ('A', 'Cond. A\npassive',     COLORS['A']),
        ('B', 'Cond. B\n+10 ms LTD', COLORS['B']),
        ('C', 'Cond. C\n+25 ms LTP', COLORS['C']),
    ]:
        tc = int(p3[f'{cond}_t_crit'])
        labels.append(label)
        values.append(tc if tc >= 0 else float('nan'))
        colors.append(col)

    fig, ax = plt.subplots(figsize=(6, 4))
    x = np.arange(len(labels))
    bars = ax.bar(x, [v if not np.isnan(v) else 0 for v in values],
                  color=colors, edgecolor='k', linewidth=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel('trials to 70% criterion')
    ax.set_title('Trials to 70% Criterion\n(lower = faster recovery)', fontweight='bold')
    for bar, v in zip(bars, values):
        label_text = f'{int(v)}' if not np.isnan(v) else 'never'
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2,
                label_text, ha='center', va='bottom', fontsize=9, fontweight='bold')
    fig.tight_layout()
    _save(fig, folder, 'condition_trials_to_criterion.png', dpi)


def fig_condition_auc(p3, folder, dpi):
    """Cumulative AUC (integral of rolling accuracy) per condition."""
    if p3 is None:
        return
    labels, aucs, colors = [], [], []
    for cond, label, col in [
        ('A', 'Cond. A\npassive',     COLORS['A']),
        ('B', 'Cond. B\n+10 ms LTD', COLORS['B']),
        ('C', 'Cond. C\n+25 ms LTP', COLORS['C']),
    ]:
        key = f'{cond}_rolling'
        if key not in p3.files:
            continue
        rolling = np.asarray(p3[key])
        auc = float(np.trapz(rolling) / len(rolling))
        labels.append(label); aucs.append(auc); colors.append(col)

    if not labels:
        return
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(labels, aucs, color=colors, edgecolor='k', linewidth=0.6)
    ax.axhline(CRIT_THRESHOLD, ls='--', color='gray', lw=0.8, label='70% criterion')
    for bar, v in zip(bars, aucs):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.005,
                f'{v:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
    ax.set_ylim(0, 1)
    ax.set_ylabel('mean rolling accuracy (AUC / trial)')
    ax.set_title('Cumulative AUC During Recovery', fontweight='bold')
    ax.legend(fontsize=8)
    fig.tight_layout()
    _save(fig, folder, 'condition_auc.png', dpi)


def fig_condition_weight_compare(p3, folder, dpi):
    """A→readout weight distributions side-by-side for all three conditions."""
    if p3 is None:
        return
    panels = []
    for cond, label, col in [
        ('A', 'Cond. A — passive',     COLORS['A']),
        ('B', 'Cond. B — +10 ms LTD', COLORS['B']),
        ('C', 'Cond. C — +25 ms LTP', COLORS['C']),
    ]:
        key = f'{cond}_w_A_out'
        if key in p3.files:
            panels.append((label, p3[key], col))
    if not panels:
        return

    fig, axes = plt.subplots(1, len(panels), figsize=(4.5 * len(panels), 3.8), sharey=True)
    if len(panels) == 1:
        axes = [axes]
    for ax, (title, w, col) in zip(axes, panels):
        w = np.asarray(w, dtype=float)
        ax.hist(w, bins=20, color=col, edgecolor='k', lw=0.4, alpha=0.85)
        stats = _weight_stats(w)
        ax.axvline(w.mean(), color='k', ls='--', lw=0.8)
        ax.set_title(f'{title}\nbimod={stats["bimodality"]:.2f}  μ={stats["mean"]:.3f}', fontsize=8)
        ax.set_xlabel('weight')
    axes[0].set_ylabel('count')
    fig.suptitle('A→Readout Weight Distributions at End of Recovery', fontweight='bold')
    fig.tight_layout()
    _save(fig, folder, 'condition_weight_compare.png', dpi)


def fig_condition_summary_table(p3, folder, dpi):
    """Text-heavy table figure summarising all key metrics."""
    if p3 is None:
        return

    rows = []
    for cond, label, col in [
        ('A', 'A — passive',     COLORS['A']),
        ('B', 'B — +10 ms LTD', COLORS['B']),
        ('C', 'C — +25 ms LTP', COLORS['C']),
    ]:
        rolling = np.asarray(p3[f'{cond}_rolling'])
        auc = float(np.trapz(rolling) / len(rolling))
        tc  = int(p3[f'{cond}_t_crit'])
        fa  = float(p3[f'{cond}_final_acc'])
        w   = np.asarray(p3[f'{cond}_w_A_out']) if f'{cond}_w_A_out' in p3.files else np.array([])
        bim = _weight_stats(w)['bimodality'] if len(w) else float('nan')
        rows.append((label, col, fa, tc if tc >= 0 else -1, auc, bim))

    col_headers = ['Condition', 'Final Acc', 'T to 70%', 'AUC/trial', 'A→out bimod']
    table_data  = [[r[0], f'{r[2]:.1%}',
                    str(r[3]) if r[3] >= 0 else 'never',
                    f'{r[4]:.3f}', f'{r[5]:.2f}'] for r in rows]
    row_colors  = [[r[1]] + ['white'] * 4 for r in rows]

    fig, ax = plt.subplots(figsize=(9, 2.2))
    ax.axis('off')
    tbl = ax.table(cellText=table_data, colLabels=col_headers,
                   cellLoc='center', loc='center')
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10)
    tbl.scale(1.2, 2.0)

    for (r, c), cell in tbl.get_celld().items():
        if r == 0:
            cell.set_facecolor('#1565C0')
            cell.set_text_props(color='white', fontweight='bold')
        elif c == 0 and r > 0:
            cell.set_facecolor(rows[r - 1][1])
            cell.set_text_props(color='white', fontweight='bold')
        else:
            cell.set_facecolor('#F5F5F5' if r % 2 == 0 else 'white')

    ax.set_title('Summary Table — Recovery Metrics by Condition',
                 fontweight='bold', pad=12)
    fig.tight_layout()
    _save(fig, folder, 'condition_summary_table.png', dpi)


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    args = _parse_args()

    npz_dir = os.path.abspath(args.npz_dir or os.getcwd())
    out_dir = os.path.abspath(args.out_dir or os.path.join(npz_dir, 'figures'))

    print(f'NPZ source : {npz_dir}')
    print(f'Output root: {out_dir}')
    print()

    p1      = _load(npz_dir, 'phase1_baseline.npz')
    p2      = _load(npz_dir, 'phase2_lesion.npz')
    p3      = _load(npz_dir, 'phase3_4_recovery.npz')
    state_b = _load(npz_dir, 'state_baseline.npz')
    state_l = _load(npz_dir, 'state_post_lesion.npz')

    # overview
    print('-- overview --')
    ov = os.path.join(out_dir, 'overview')
    fig_overview_accuracy(p1, p2, p3, ov, args.dpi)
    fig_overview_bar(p1, p2, p3, ov, args.dpi)

    # weight dynamics
    print('-- weight_dynamics --')
    wd = os.path.join(out_dir, 'weight_dynamics')
    fig_weight_mean_history(p1, wd, args.dpi)
    fig_weight_distributions(p1, p3, state_b, state_l, wd, args.dpi)
    fig_weight_bimodality_summary(p3, wd, args.dpi)
    fig_gaba_shift(p2, wd, args.dpi)

    # decision analysis
    print('-- decision_analysis --')
    da = os.path.join(out_dir, 'decision_analysis')
    fig_decision_baseline(p1, da, args.dpi)
    fig_decision_spike_counts(p1, p2, da, args.dpi)
    fig_decision_recovery_bias(p3, da, args.dpi)

    # lesion spatial
    print('-- lesion_spatial --')
    ls = os.path.join(out_dir, 'lesion_spatial')
    fig_lesion_indices(p2, ls, args.dpi)
    fig_lesion_gaba_spatial(p2, state_b, ls, args.dpi)
    fig_lesion_readout_weights(p2, state_b, state_l, ls, args.dpi)

    # condition compare
    print('-- condition_compare --')
    cc = os.path.join(out_dir, 'condition_compare')
    fig_condition_recovery_curves(p3, cc, args.dpi)
    fig_condition_trials_to_criterion(p3, cc, args.dpi)
    fig_condition_auc(p3, cc, args.dpi)
    fig_condition_weight_compare(p3, cc, args.dpi)
    fig_condition_summary_table(p3, cc, args.dpi)

    print(f'\nDone. All figures under: {out_dir}')


if __name__ == '__main__':
    main()
