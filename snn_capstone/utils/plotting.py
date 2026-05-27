"""
Plotting helpers — raster, weight histogram, accuracy curves.
Nothing clever: thin wrappers around matplotlib that keep the notebooks
readable.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt


def plot_raster(spike_mon, ax=None, title='', color='k', size=2):
    ax = ax or plt.gca()
    t_ms = np.asarray(spike_mon.t) * 1000.0
    ax.scatter(t_ms, np.asarray(spike_mon.i), s=size, c=color, marker='.')
    ax.set_xlabel('time (ms)')
    ax.set_ylabel('neuron index')
    ax.set_title(title)
    return ax


def plot_weight_hist(weights, ax=None, bins=40, title=''):
    ax = ax or plt.gca()
    ax.hist(np.asarray(weights), bins=bins, color='steelblue', edgecolor='k')
    ax.set_xlabel('weight')
    ax.set_ylabel('count')
    ax.set_title(title)
    return ax


def plot_accuracy_curves(curves, labels=None, ax=None,
                          threshold=0.70, title=''):
    """Plot one or more rolling-accuracy traces on shared axes.

    curves : list of 1D arrays of equal length (rolling accuracy per trial)
    labels : list of strings, one per curve
    """
    ax = ax or plt.gca()
    labels = labels or [f'run {i}' for i in range(len(curves))]
    for c, l in zip(curves, labels):
        ax.plot(c, label=l, lw=1.5)
    ax.axhline(threshold, ls='--', color='gray', lw=0.8,
               label=f'{int(threshold*100)}% criterion')
    ax.axhline(0.5, ls=':', color='gray', lw=0.8, label='chance')
    ax.set_xlabel('trial')
    ax.set_ylabel('rolling accuracy')
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8, loc='lower right')
    ax.set_title(title)
    return ax


__all__ = ['plot_raster', 'plot_weight_hist', 'plot_accuracy_curves']
