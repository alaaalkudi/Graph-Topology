import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

fig, ax = plt.subplots(figsize=(7.2, 3.3))
ax.set_xlim(0, 10); ax.set_ylim(0, 4.6); ax.axis('off')

def box(x, y, w, h, text, fc='#f2f2f2', ec='#444', fs=8, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.02,rounding_size=0.08',
                                fc=fc, ec=ec, lw=0.9))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs,
            fontweight='bold' if bold else 'normal')

def arrow(x0, y0, x1, y1, text=None, style='-|>', ls='-', color='#333'):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=9,
                                 lw=0.9, color=color, linestyle=ls))
    if text:
        ax.text((x0 + x1) / 2, (y0 + y1) / 2 + 0.13, text, ha='center', va='bottom', fontsize=6.5, color=color)

# tiers
ax.text(1.35, 4.35, 'Device tier', ha='center', fontsize=8.5, fontweight='bold')
ax.text(5.0, 4.35, 'Edge tier (per edge server)', ha='center', fontsize=8.5, fontweight='bold')
ax.text(8.65, 4.35, 'Cloud tier', ha='center', fontsize=8.5, fontweight='bold')
ax.plot([2.7, 2.7], [0.1, 4.2], color='#bbb', lw=0.7, ls='--')
ax.plot([7.3, 7.3], [0.1, 4.2], color='#bbb', lw=0.7, ls='--')

# devices
for i, t in enumerate(['XR headsets', 'IoT sensors /\ndigital-twin nodes', 'Compromised\ndevices / bots']):
    box(0.3, 3.15 - i * 1.15, 2.1, 0.85, t, fc='#fbe9e7' if i == 2 else '#e8f1fa')

# edge
box(3.0, 2.85, 4.0, 0.9, 'Metaverse edge services\n(state sync, anchoring, render offload)', fc='#eef7ee')
box(3.0, 1.75, 1.9, 0.75, 'Flow record\nexporter', fc='#fff')
box(5.1, 1.75, 1.9, 0.75, 'Edge model $E$\n(small MLP, per flow)', fc='#fff')
box(3.0, 0.45, 4.0, 0.9, 'Escalation gate: window $\\mathcal{W}$ escalated iff\n'
    r'$c(\mathcal{W})=\frac{1}{n}\sum_i \max_k p^E_{ik} < \tau$', fc='#fff8e1')

# cloud
box(7.6, 2.55, 2.1, 1.2, 'Flow-interaction graph\nshared-src / shared-dst /\n$k$-NN relations', fc='#fff')
box(7.6, 1.05, 2.1, 1.2, 'Adaptive GNN $C$\nedge gate $g_{ji}$,\nnode mixing $\\alpha_i$', fc='#e3ecf7')
box(7.6, 0.2, 2.1, 0.6, 'Alerts / policy / SOC', fc='#f2f2f2', fs=7.5)

# arrows
for i in range(3):
    arrow(2.4, 3.57 - i * 1.15, 3.0, 3.3, color='#777')
arrow(5.0, 2.85, 5.0, 2.5, color='#777')          # services -> exporter (traffic mirror)
arrow(4.9, 2.12, 5.1, 2.12)                        # exporter -> edge model
arrow(6.05, 1.75, 6.05, 1.35)                      # edge model -> gate
arrow(7.0, 1.1, 7.6, 3.0, None, color='#b35c00')
ax.text(7.05, 2.15, 'escalated\nwindows +\nendpoints', fontsize=6.3, color='#b35c00', ha='left', va='center')
arrow(8.65, 2.55, 8.65, 2.25)
arrow(8.65, 1.05, 8.65, 0.8)
arrow(7.0, 0.55, 7.6, 0.45, None, color='#2e7d32')
ax.text(7.32, 0.28, 'edge decisions', fontsize=6.3, color='#2e7d32', ha='center', va='top')

fig.savefig('/home/claude/paper/figures/fig_architecture.pdf')
print('ok')
