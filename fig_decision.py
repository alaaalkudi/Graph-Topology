import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

fig, ax = plt.subplots(figsize=(6.8, 4.2)); ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis('off')

def box(x, y, w, h, t, fc='#eef2f7', ec='#33475b', fs=8.5, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.02,rounding_size=0.10', fc=fc, ec=ec, lw=1.0))
    ax.text(x + w/2, y + h/2, t, ha='center', va='center', fontsize=fs, fontweight='bold' if bold else 'normal')

def dia(x, y, w, h, t, fc='#fdf2e2'):
    ax.add_patch(plt.Polygon([(x, y+h/2), (x+w/2, y+h), (x+w, y+h/2), (x+w/2, y)], closed=True, fc=fc, ec='#b9770e', lw=1.0))
    ax.text(x + w/2, y + h/2, t, ha='center', va='center', fontsize=8)

def arr(x0, y0, x1, y1, t=None):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle='-|>', mutation_scale=11, lw=1.0, color='#333'))
    if t: ax.text((x0+x1)/2 + 0.25, (y0+y1)/2, t, fontsize=7.5, color='#333', ha='left', va='center')

box(3.2, 8.9, 3.6, 0.9, 'Flow-level NIDS task', fc='#dfeaf5', bold=True)
dia(2.7, 6.7, 4.6, 1.6, 'Real host / endpoint\nrelations available?')
box(7.7, 7.1, 2.1, 0.9, 'RF / HGB / MLP\n(edge tier)', fc='#e7f0e7')
dia(2.7, 4.1, 4.6, 1.6, 'Relations improve\nvalidation macro-F1?')
box(7.7, 4.3, 2.1, 0.9, 'RF / HGB / MLP\n(edge tier)', fc='#e7f0e7')
box(2.9, 1.9, 4.2, 1.2, 'Graph-based cloud refinement:\nadaptive GNN over the host graph,\ninvoked for low-confidence windows', fc='#dfeaf5', bold=False)
box(2.9, 0.3, 4.2, 0.9, 'Re-calibrate edge threshold on\nrecent traffic under drift', fc='#f3eef7')

arr(5.0, 8.9, 5.0, 8.3)
arr(7.3, 7.5, 7.7, 7.55, 'no')
arr(5.0, 6.7, 5.0, 5.7, 'yes')
arr(7.3, 4.9, 7.7, 4.75, 'no')
arr(5.0, 4.1, 5.0, 3.1, 'yes')
arr(5.0, 1.9, 5.0, 1.2)

fig.savefig('/home/claude/paper/figures/fig_decision.pdf', bbox_inches='tight')
import pymupdf; d=pymupdf.open('/home/claude/paper/figures/fig_decision.pdf'); d[0].get_pixmap(dpi=110).save('/tmp/dec.png'); print('ok')
