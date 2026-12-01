"""
Definition sketch for "The shape of water, the shape of risk" (Figure 2,
Supplementary Material).

Run: python notation_figure.py
The figure is written to ./output/ next to this script (created if needed).

A schematic section from the sea, over the village and the saddle, to the
high ground G, for a static flood at water level zeta. It shows the bed
elevation z_b, the water depth h, the free-surface elevation eta = z_b + h,
the bottleneck elevation zstar, the evacuation depth hstar = (zeta - zstar)_+
of the village, the runup R and a route gamma. The profile is schematic; the
three elevations (village 6.03 m, saddle 3.79 m, water level 5 m) are those
of the synthetic example computed by synthetic_flood_topology.py.
"""

import os
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.interpolate import PchipInterpolator
plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "dejavuserif", "font.size": 7})

zeta, zv, zs = 5.0, 6.03, 3.79
xp = np.array([-18, 0, 22, 38, 50, 63, 76, 88, 104])
zp = np.array([-2.2, 0, 1.6, 2.7, zv, zs, zeta, 7.6, 9.4])
f = PchipInterpolator(xp, zp)
x = np.linspace(-18, 104, 2400); zb = f(x)
WATER, LAND, EDGE, RED = (0.16, 0.42, 0.75), (0.86, 0.76, 0.58), (0.45, 0.33, 0.20), (0.75, 0.1, 0.1)

fig = plt.figure(figsize=(3.35, 1.95))
ax = fig.add_axes([0.085, 0.02, 0.905, 0.96])
ax.fill_between(x, zb, zeta, where=zb < zeta, color=WATER, alpha=0.82, lw=0)
ax.fill_between(x, -3.0, zb, color=LAND, lw=0)
ax.plot(x, zb, color=EDGE, lw=1.0)
ax.plot([-18, 104], [0, 0], color="k", lw=0.6, ls=(0, (5, 4)))
ax.plot([-18, 76], [zeta, zeta], color=WATER, lw=1.2)

def varrow(xx, y0, y1, txt, side="right", dx=1.3, col="k", yt=None, fs=7.5):
    ax.annotate("", xy=(xx, y1), xytext=(xx, y0), arrowprops=dict(arrowstyle="<->", color=col, lw=0.8, shrinkA=0, shrinkB=0, mutation_scale=7))
    ax.text(xx + (dx if side == "right" else -dx), (y0 + y1) / 2 if yt is None else yt, txt, ha="left" if side == "right" else "right", va="center", fontsize=fs, color=col)

ax.text(-17, zeta + 0.25, r"$\zeta$", fontsize=8, color=WATER, va="bottom")
ax.text(30, -0.25, "datum, $z=0$", fontsize=6.5, va="top")
ax.text(-8.5, -1.45, "sea", fontsize=6.5, color="w", ha="center")
xa = 26.0; za = float(f(xa))
varrow(xa, 0, za, r"$z_b$"); varrow(xa, za, zeta, r"$h$")
varrow(11, 0, zeta, r"$\eta$", side="left")
ax.plot([50], [zv + 0.2], marker="+", color="k", ms=7, mew=1.3)
ax.text(50, zv + 0.75, "village", ha="center", va="bottom", fontsize=6.5)
ax.text(61.3, 2.6, "saddle", ha="right", va="center", fontsize=6.5)
varrow(63, zs, zeta, r"$h^\ast$", col=RED, yt=zeta + 0.75, dx=-0.5)
varrow(63, 0, zs, r"$z^\ast$")
ax.plot([76], [zeta], "o", ms=3, color="k")
varrow(95, 0, zeta, r"$R$")
ax.plot([76, 96], [zeta, zeta], color="k", lw=0.4, ls=":")
ax.text(103.5, 9.95, "$G$", ha="right", va="bottom", fontsize=8)
xr = np.linspace(50.8, 99, 300)
ax.plot(xr, f(xr) + 0.3, color="k", lw=0.7, ls=(0, (2, 2)))
ax.annotate("", xy=(100.5, float(f(100.5)) + 0.3), xytext=(99, float(f(99)) + 0.3), arrowprops=dict(arrowstyle="->", color="k", lw=0.7, mutation_scale=7))
ax.text(84, float(f(84)) + 0.95, r"$\gamma$", fontsize=8, ha="right", va="bottom")
ax.set_xlim(-18, 104); ax.set_ylim(-3.0, 11.4)
ax.set_xticks([]); ax.set_yticks([0, 5, 10]); ax.tick_params(length=2, pad=1.5, labelsize=6.5)
for s in ("top", "right", "bottom"): ax.spines[s].set_visible(False)
ax.spines["left"].set_linewidth(0.6)
out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
os.makedirs(out_dir, exist_ok=True)
fig.savefig(os.path.join(out_dir, "notation_figure.png"), dpi=400)
fig.savefig(os.path.join(out_dir, "notation_figure.pdf"))
print("ok")
