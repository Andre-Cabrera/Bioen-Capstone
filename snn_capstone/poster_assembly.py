"""
poster_assembly.py  —  48x36 in landscape poster composite.

Run from 05_poster_figures.ipynb after all figure PNGs are saved:
    exec(open('poster_assembly.py').read())

Or standalone:
    python poster_assembly.py
"""
import os, textwrap
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.lines

# ── paths ────────────────────────────────────────────────────────────────────
# If called via exec() from the notebook, RESULTS_DIR is already defined.
# If run standalone, search for results/ the same way the notebook does.
import pathlib as _pl

def _find_results_dir():
    candidates = [
        _pl.Path.cwd() / 'results',
        _pl.Path.cwd().parent / 'results',
    ]
    try:
        candidates.append(_pl.Path(__file__).resolve().parent / 'results')
    except NameError:
        pass
    for c in candidates:
        if c.is_dir():
            return str(c)
    raise FileNotFoundError(
        "Cannot find results/ folder. Set RESULTS_DIR manually before calling this script."
    )

try:
    _rd = RESULTS_DIR   # already set by notebook
except NameError:
    _rd = _find_results_dir()

OUT      = os.path.join(_rd, 'poster')
P3_PATH  = os.path.join(_rd, 'phase3_4_recovery.npz')
HAS_RECOVERY = os.path.exists(P3_PATH)
os.makedirs(OUT, exist_ok=True)

# ── scale & font sizes ───────────────────────────────────────────────────────
# Design at SCALE=0.5  →  24x18 in figure for the notebook.
# Save at 200 dpi  →  4800x3600 px  →  print at 48x36 in (100 dpi).
# Every font size below is for the 24x18 display; it doubles on the printed poster.
SCALE      = 0.5
W_IN, H_IN = 48 * SCALE, 36 * SCALE        # 24 x 18 in

FS_TITLE   = int(80  * SCALE)   # 40 pt displayed  →  80 pt printed
FS_SECTION = int(44  * SCALE)   # 22  →  44
FS_BODY    = int(26  * SCALE)   # 13  →  26
FS_CAPTION = int(20  * SCALE)   # 10  →  20
FS_CALLOUT = int(30  * SCALE)   # 15  →  30

# ── colours ──────────────────────────────────────────────────────────────────
BANNER_BG  = '#1A237E'
COL1_BG    = '#F3F4F6'
HDR_BLUE   = '#1565C0'
HDR_SLATE  = '#37474F'
HDR_STEEL  = '#546E7A'
CALLOUT_BG = '#E3F2FD'
TXT_LIGHT  = 'white'
TXT_DARK   = '#1A237E'
TXT_BODY   = '#212121'
TXT_GRAY   = '#555555'

NL  = chr(10)       # newline character — avoids \n escape sequences
NL2 = chr(10) * 2  # blank line between paragraphs

# ── figure ───────────────────────────────────────────────────────────────────
matplotlib.rcParams.update({'font.family': 'DejaVu Sans'})
fig_poster = plt.figure(figsize=(W_IN, H_IN), facecolor='white', dpi=120)
fig_poster.patch.set_facecolor('white')


# ── helpers ──────────────────────────────────────────────────────────────────
def _img(path, rect, caption=None):
    """Load a PNG into an axes positioned by rect=[L,B,W,H] in figure coords."""
    ax = fig_poster.add_axes(rect)
    if os.path.exists(path):
        ax.imshow(plt.imread(path), aspect='auto')
    else:
        ax.set_facecolor('#EEEEEE')
        name = os.path.basename(path)
        ax.text(0.5, 0.55, '[Not generated yet]',
                ha='center', va='center', transform=ax.transAxes,
                fontsize=FS_BODY, color='#9E9E9E', style='italic')
        ax.text(0.5, 0.38, name,
                ha='center', va='center', transform=ax.transAxes,
                fontsize=FS_BODY - 2, color='#BDBDBD')
    ax.axis('off')
    if caption:
        ax.set_title(caption, fontsize=FS_CAPTION, pad=3,
                     color=TXT_GRAY, loc='left')
    return ax


def _wrap_paras(text, width):
    """Fill each paragraph separately, preserving blank-line separators."""
    paras = text.split(NL2)
    return NL2.join(textwrap.fill(p.strip(), width=width) for p in paras)


def _txt(rect, text, fs=None, color=None, fc='none', wrap=55, pad=0.03):
    """Wrapped text block inside rect."""
    fs    = fs    or FS_BODY
    color = color or TXT_BODY
    ax = fig_poster.add_axes(rect)
    ax.set_facecolor(fc)
    ax.axis('off')
    ax.text(pad, 1 - pad, _wrap_paras(text.strip(), wrap),
            transform=ax.transAxes, ha='left', va='top',
            fontsize=fs, color=color, multialignment='left', linespacing=1.45)
    return ax


def _hdr(rect, title, bg=None, fg=TXT_LIGHT):
    """Coloured section-header bar."""
    bg = bg or HDR_BLUE
    ax = fig_poster.add_axes(rect)
    ax.set_facecolor(bg)
    ax.axis('off')
    ax.text(0.013, 0.5, title, transform=ax.transAxes,
            ha='left', va='center', fontsize=FS_SECTION,
            fontweight='bold', color=fg)
    return ax


# ═══════════════════════════════════════════════════════════════════════════════
# TOP BANNER
# ═══════════════════════════════════════════════════════════════════════════════
ax_banner = fig_poster.add_axes([0, 0.90, 1.0, 0.10])
ax_banner.set_facecolor(BANNER_BG)
ax_banner.axis('off')
ax_banner.axhline(y=0.02, color='#FDD835', lw=5 * SCALE)

banner_title = (
    'Optogenetic Paired-Associative Stimulation Accelerates' + NL +
    'Post-Stroke Recovery in a Spiking Neural Network Model'
)
ax_banner.text(
    0.5, 0.74, banner_title,
    transform=ax_banner.transAxes,
    ha='center', va='top',
    fontsize=FS_TITLE, fontweight='bold', color='white',
    multialignment='center', linespacing=1.2)

banner_sub = (
    '[Andre Cabrera   ·   Advisor: Dr. Azadeh Yazdan   ·   '
    'Dept. of Bioengineering   ·   University of Washington   ·   2026'
)
ax_banner.text(
    0.5, 0.20, banner_sub,
    transform=ax_banner.transAxes,
    ha='center', va='center',
    fontsize=FS_BODY, color='#90CAF9')


# ═══════════════════════════════════════════════════════════════════════════════
# COLUMN LAYOUT  (left, bottom, width, height in figure [0,1] space)
# Content area: y 0.043 – 0.893  between banner and bottom strip
# Three columns with ~1% gap
# ═══════════════════════════════════════════════════════════════════════════════
C1L, C1W = 0.010, 0.308
C2L, C2W = 0.325, 0.330
C3L, C3W = 0.665, 0.325

# Column background fills
for cl, cw, fc in [(C1L, C1W, COL1_BG), (C2L, C2W, 'white'), (C3L, C3W, 'white')]:
    ax_bg = fig_poster.add_axes([cl, 0.043, cw, 0.850])
    ax_bg.set_facecolor(fc)
    ax_bg.axis('off')

# Thin vertical dividers between columns
for xv in [C2L - 0.007, C3L - 0.007]:
    fig_poster.add_artist(
        matplotlib.lines.Line2D(
            [xv, xv], [0.043, 0.893],
            transform=fig_poster.transFigure,
            color='#CFD8DC', lw=1.0, zorder=10))


# ═══════════════════════════════════════════════════════════════════════════════
# COLUMN 1 — Introduction / Background / STDP schematic
# ═══════════════════════════════════════════════════════════════════════════════
_hdr([C1L, 0.862, C1W, 0.031], 'Introduction')

intro = (
    'Stroke is the leading cause of acquired disability worldwide. '
    'Recovery of motor and cognitive function depends on reorganization '
    'of perilesional cortex — the surviving tissue surrounding the infarct. '
    'Paired-associative stimulation (PAS) uses precisely timed optogenetic '
    'pulses to bias synaptic plasticity via spike-timing-dependent plasticity '
    '(STDP), offering mechanistic control over directed cortical recovery. '
    'Computational models allow systematic comparison of PAS timing windows '
    'not yet feasible to screen in vivo.'
)
_txt([C1L, 0.762, C1W, 0.100], intro, wrap=52)

# Research question callout box
ax_rq = fig_poster.add_axes([C1L, 0.673, C1W, 0.089])
ax_rq.set_facecolor(CALLOUT_BG)
for sp in ax_rq.spines.values():
    sp.set_edgecolor(HDR_BLUE)
    sp.set_linewidth(2.5 * SCALE)
ax_rq.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
ax_rq.text(0.5, 0.93, 'Research Question',
           transform=ax_rq.transAxes, ha='center', va='top',
           fontsize=FS_CAPTION, fontweight='bold', color=HDR_BLUE)
rq = (
    'Does optogenetic PAS at +10 ms (LTD)' + NL +
    'or +25 ms (LTP) offset restore behavioral' + NL +
    'performance faster than passive STDP alone?'
)
ax_rq.text(0.5, 0.70, rq,
           transform=ax_rq.transAxes, ha='center', va='top',
           fontsize=FS_CALLOUT, color=TXT_DARK, fontweight='bold',
           style='italic', multialignment='center', linespacing=1.5)

_hdr([C1L, 0.641, C1W, 0.030], 'Biological Grounding', bg=HDR_SLATE)

bio = (
    'Lesion model: 35% excitatory neuron silencing + GABA conductance x1.6 '
    '(Alia et al. 2017, PMC5352696). PAS timing offsets (+10 ms, +25 ms) '
    'derived from post-stroke human paired-associative stimulation data. '
    'GABA normalization: exponential decay with tau = 10 simulated days, '
    'mirroring the 7-14 day acute phase observed in vivo.'
)
_txt([C1L, 0.538, C1W, 0.103], bio, wrap=52)

_img(os.path.join(OUT, 'fig2_stdp_window.png'),
     [C1L, 0.045, C1W, 0.493],
     caption='Fig. 1  STDP learning window with PAS timing offsets (Alia et al. 2017)')


# ═══════════════════════════════════════════════════════════════════════════════
# COLUMN 2 — Methods  (bottom→top: fig4, fig1b, params, pipeline, architecture)
# ═══════════════════════════════════════════════════════════════════════════════
_hdr([C2L, 0.862, C2W, 0.031], 'Methods')

# Architecture — reduced height to make room for phase 1-2 results below
_img(os.path.join(OUT, 'fig3_architecture.png'),
     [C2L, 0.618, C2W, 0.244],
     caption='Fig. 2  Y-maze SNN: 4 populations, 6 synaptic pathways')

_hdr([C2L, 0.585, C2W, 0.028], 'Experimental Pipeline', bg=HDR_SLATE)

# Shorter pipeline text to fit reduced height
pipeline = NL2.join([
    'Phase 1 — Baseline (300 trials): dopamine-gated STDP trains Y-maze circuit to >=70% accuracy.',
    'Phase 2 — Focal lesion: 35% A_exc silenced; GABA x1.6. Accuracy collapses to ~25%.',
    'Phase 3 — Passive recovery (Cond. A): GABA decays tau=10 days; no optogenetic input.',
    'Phase 4 — Optogenetic PAS (Conds. B & C): ChR2 at +10 ms (LTD) or +25 ms (LTP); 500 trials.',
])
_txt([C2L, 0.462, C2W, 0.120], pipeline, wrap=54)

_hdr([C2L, 0.430, C2W, 0.028], 'Key Parameters', bg=HDR_STEEL)

params = [
    ('Neuron model',  'Conductance-based LIF,  tau_m = 20 ms'),
    ('STDP window',   '+/-20 ms  (pair-STDP + 3-factor)'),
    ('Learning rate', '0.0008  (REINFORCE, raw \xb11 reward)'),
    ('Lesion',        '35% A_exc silenced,  GABA x1.6'),
    ('Recovery',      '350 trials x 3 conditions'),
    ('Timestep',      'dt = 0.1 ms,  trial = 500 ms'),
]
ax_par = fig_poster.add_axes([C2L, 0.325, C2W, 0.102])
ax_par.set_facecolor('#ECEFF1')
ax_par.axis('off')
rh = 1.0 / len(params)
for i, (key, val) in enumerate(params):
    y = 1.0 - (i + 0.5) * rh
    ax_par.text(0.025, y, key + ':',
                transform=ax_par.transAxes, ha='left', va='center',
                fontsize=FS_BODY, fontweight='bold', color=TXT_DARK)
    ax_par.text(0.42,  y, val,
                transform=ax_par.transAxes, ha='left', va='center',
                fontsize=FS_BODY, color=TXT_BODY)
    if i < len(params) - 1:
        ax_par.axhline(1.0 - (i + 1) * rh, color='#CFD8DC', lw=0.8)

# Phase 1-2 results moved here from column 3
_hdr([C2L, 0.292, C2W, 0.028], 'Phase 1–2 Results', bg=HDR_STEEL)
_img(os.path.join(OUT, 'fig1b_baseline_training.png'),
     [C2L, 0.168, C2W, 0.121],
     caption='Fig. 3  Baseline training — rolling accuracy + weight evolution')
_img(os.path.join(OUT, 'fig4_lesion_impact.png'),
     [C2L, 0.047, C2W, 0.118],
     caption='Fig. 4  Lesion impact: accuracy drop ~70% to ~25%')


# ═══════════════════════════════════════════════════════════════════════════════
# COLUMN 3 — Results  (recovery figures + discussion only)
# Layout bottom→top: discussion, speed-analysis header, 5b+5c, fig5
# Fig 6 (weight distributions) removed — finding stated in discussion text
# ═══════════════════════════════════════════════════════════════════════════════
_hdr([C3L, 0.862, C3W, 0.031], 'Results')

if HAS_RECOVERY:
    # Main recovery curves — large, this is the centrepiece
    _img(os.path.join(OUT, 'fig5_recovery_curves.png'),
         [C3L, 0.608, C3W, 0.254],
         caption='Fig. 5  Recovery: passive STDP vs. optogenetic PAS (3 conditions)')

    # Speed analysis sub-header + 5b & 5c at full height side by side
    _hdr([C3L, 0.575, C3W, 0.028], 'Recovery Speed Analysis', bg=HDR_STEEL)
    half_w = C3W / 2 - 0.007
    _img(os.path.join(OUT, 'fig5b_trials_to_criterion.png'),
         [C3L,                    0.395, half_w, 0.177],
         caption='Fig. 5b  Trials to 70% criterion')
    _img(os.path.join(OUT, 'fig5c_auc_recovery.png'),
         [C3L + half_w + 0.012,  0.395, half_w, 0.177],
         caption='Fig. 5c  Cumulative AUC / trial')

    # Discussion & Conclusions — clear space, no overlap
    _hdr([C3L, 0.362, C3W, 0.028], 'Discussion & Conclusions', bg=HDR_SLATE)
    disc = NL2.join([
        ('LTD-timed PAS (Cond. B, +10 ms) achieved the highest cumulative '
        'AUC (0.733 vs. 0.677 passive, 0.621 LTP), maintaining higher '
        'accuracy across the full recovery window despite comparable '
        'speed to criterion (B=40, A=40 trials).'),
        ('LTP-timed PAS (Cond. C, +25 ms) destabilized mid-recovery '
        'performance — dropping to ~50% accuracy at trial 200 before '
        'partial recovery — suggesting LTP over-potentiates maladaptive '
        'perilesional pathways, impairing stable circuit reorganization.'),
        ('Equal synaptic weight bimodality across conditions indicates PAS '
         'acts through spike-rate modulation rather than weight restructuring.'),
        ('Clinical implication: LTD-biased PAS timing (+10 ms) is optimal '
         'for post-stroke neurorehabilitation in this model. LTP-biased '
         'stimulation should be avoided during the acute recovery phase.'),
        ('Limitation: the 8 nS mutual readout inhibition exceeds the '
         'post-lesion A_exc drive (~3.9 nS); intact B_exc contributes '
         'substantially to all three conditions, so observed differences '
         'reflect global circuit state rather than isolated perilesional reorganization.'),
        ('Future work: multi-compartment neurons, structural plasticity, '
         'in silico screening of GABA modulators across recovery windows.'),
    ])
    _txt([C3L, 0.047, C3W, 0.312], disc, fc='#F9FBE7', wrap=50)

else:
    # No recovery data — show pending message
    _img(os.path.join(OUT, 'fig1b_baseline_training.png'),
         [C3L, 0.660, C3W, 0.200],
         caption='Fig. 3  Phase 1 baseline — rolling accuracy + weight evolution')
    _img(os.path.join(OUT, 'fig4_lesion_impact.png'),
         [C3L, 0.445, C3W, 0.210],
         caption='Fig. 4  Lesion impact: accuracy drop ~70% to ~25%')
    _hdr([C3L, 0.413, C3W, 0.029], 'Discussion & Conclusions', bg=HDR_SLATE)
    disc = NL2.join([
        ('Baseline network converges to >=70% accuracy via three-factor '
         'dopamine-gated STDP, validating the Y-maze decision circuit.'),
        ('Focal lesion (35% neuron loss + GABA x1.6) reproduces the accuracy '
         'collapse seen in post-stroke animal models.'),
        ('PENDING — run 03_recovery.ipynb to compare:' + NL +
         '  Cond. A: passive STDP  |  Cond. B: +10 ms LTD  |  Cond. C: +25 ms LTP'),
        ('Future work: structural plasticity, multi-compartment neurons, '
         'in silico screening of GABA modulators.'),
    ])
    _txt([C3L, 0.047, C3W, 0.363], disc, fc='#F9FBE7', wrap=50)


# ═══════════════════════════════════════════════════════════════════════════════
# BOTTOM STRIP
# ═══════════════════════════════════════════════════════════════════════════════
ax_bot = fig_poster.add_axes([0, 0.0, 1.0, 0.043])
ax_bot.set_facecolor('#E8EAF6')
ax_bot.axis('off')

refs = (
    '[1] Alia et al. 2017 PMC5352696  '
    '[2] Diehl & Cook 2015 Front. Comput. Neurosci.  '
    '[3] Fremaux & Gerstner 2016 Front. Neural Circuits'
)
ax_bot.text(0.01, 0.55, refs,
            transform=ax_bot.transAxes, ha='left', va='center',
            fontsize=int(17 * SCALE), color=TXT_DARK)
ax_bot.text(0.99, 0.55, 'Acknowledgments: [Lab / funding source]',
            transform=ax_bot.transAxes, ha='right', va='center',
            fontsize=int(17 * SCALE), color=TXT_DARK)


# ═══════════════════════════════════════════════════════════════════════════════
# SAVE
# ═══════════════════════════════════════════════════════════════════════════════
preview  = os.path.join(OUT, 'poster_preview.png')
printpdf = os.path.join(OUT, 'poster_PRINT.pdf')

fig_poster.savefig(preview,  dpi=120, bbox_inches='tight', facecolor='white')
fig_poster.savefig(printpdf, dpi=200, bbox_inches='tight', facecolor='white')

plt.show()

print('\nSaved:')
print('  Preview PNG : ' + os.path.abspath(preview))
print('  Print PDF   : ' + os.path.abspath(printpdf))
print('\nSend poster_PRINT.pdf to the print shop — specify 48 x 36 in landscape.')

