"""
Synthetic example for "The shape of water, the shape of risk" (Figure 1).

Run: python synthetic_flood_topology.py
The figure is written to ./output/ next to this script (created if needed).

Terrain: a coastal plain rising at 1:200 from a straight shore, two shallow
basins, a low ridge running from the inland high ground to a knoll near the
shore, a village on the knoll, and small-scale roughness. The roughness is
Gaussian white noise smoothed by a Gaussian kernel of standard deviation 20 m
and scaled to a standard deviation of 0.15 m, drawn with a fixed seed so that
the figure is exactly reproducible.

For water level zeta the flooded region Omega(zeta) is the component of
{z <= zeta} connected to the sea (connected-inundation rule).

Computed as functions of zeta:
    A(zeta)         flooded area
    b1(zeta)        dry components touching no domain boundary, the first
                    Betti number of the sea-connected flooded region
    b1_delta(zeta)  islands whose prominence exceeds 2*delta, which the
                    stability theorem for persistence diagrams certifies
                    when the elevation model is within delta of the true terrain
    h_loc(x; zeta)  local water depth (zeta - z)_+
    h_ev(x; zeta)   evacuation depth, the smallest over all
                    routes from x to the inland high ground G of the
                    greatest water depth on the route, computed on the
                    sea-connected flood; (zeta - zstar(x))_+ with zstar the
                    terrain bottleneck elevation is the terrain-based upper
                    bound, with equality unless a depression the sea
                    has not reached offers a route with a smaller
                    maximum depth
All of zstar, the islands and their prominences come from one union-find
sweep over the terrain in order of decreasing elevation (the merge tree of
the superlevel sets, rooted at the high ground).
"""

import os
import numpy as np
from scipy import ndimage
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LightSource, ListedColormap

rng = np.random.default_rng(7)

# ----------------------------------------------------------------------------
# Terrain
# ----------------------------------------------------------------------------
dx = 5.0
Lx, Ly = 2000.0, 1500.0
x = np.arange(0, Lx + dx, dx)
y = np.arange(0, Ly + dx, dx)
X, Y = np.meshgrid(x, y)
ny, nx = X.shape

z = (1.0 / 200.0) * Y
for (xc, yc, depth, w) in [(550.0, 520.0, 1.6, 230.0), (1450.0, 480.0, 1.4, 210.0)]:
    z -= depth * np.exp(-(((X - xc) ** 2 + (Y - yc) ** 2) / w ** 2))
xr = 1000.0
ridge_profile = 3.6 * np.exp(-((Y - 260.0) / 150.0) ** 2) + 1.0 + 0.004 * np.clip(Y - 480.0, 0.0, None)
z += ridge_profile * np.exp(-((X - xr) / 110.0) ** 2)

# small-scale roughness: Gaussian white noise smoothed by a Gaussian kernel of
# standard deviation 4 cells (20 m), scaled to a standard deviation of 0.15 m
noise = ndimage.gaussian_filter(rng.standard_normal(z.shape), sigma=4.0)
noise *= 0.15 / noise.std()
z += noise

z = np.maximum(z, 0.0)
z[0, :] = 0.0                                  # shoreline row

settle = (np.abs(X - xr) < 60.0) & (np.abs(Y - 260.0) < 60.0)
iy_s, ix_s = int(260.0 / dx), int(xr / dx)     # village center cell
z_settle = z[iy_s, ix_s]

# ----------------------------------------------------------------------------
# Merge tree of the superlevel sets by union-find (4-connectivity).
# merge_tree(field, root) returns, for every cell, the level at which its
# component merges into the root component (the bottleneck elevation to the
# root), and the (summit, saddle, summit_cell) triples of the finite
# components, i.e. those that merge into the root at a finite level.
# The root is the inland high ground (top row). Applied to z this is the
# terrain merge tree, which gives the bottleneck elevations zstar and the
# island prominences. Only root cells are treated as +inf.
# ----------------------------------------------------------------------------
root = np.zeros((ny, nx), dtype=bool)
root[-1, :] = True                                 # the inland high ground G (top row)
G_cells = np.flatnonzero(root.ravel())


def find(parent, a):
    while parent[a] != a:
        parent[a] = parent[parent[a]]
        a = parent[a]
    return a


def merge_tree(field, root_cells):
    N = field.size
    zproc = field.ravel().astype(float).copy()
    zproc[root_cells] = np.inf
    is_root = np.zeros(N, dtype=bool); is_root[root_cells] = True
    order = np.argsort(-zproc, kind="stable")
    parent = np.arange(N)
    birth = np.full(N, -np.inf)
    summit_cell = np.arange(N)
    members = [None] * N
    added = np.zeros(N, dtype=bool)
    zstar = np.full(N, np.nan)
    pairs = []
    G_root = None
    for idx in order:
        tau = zproc[idx]
        added[idx] = True
        members[idx] = [idx]
        birth[idx] = tau
        if is_root[idx]:
            if G_root is None:
                G_root = idx
            else:
                parent[idx] = G_root
                members[G_root].append(idx)
                members[idx] = None
            zstar[idx] = np.inf
            continue
        i, j = divmod(idx, nx)
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            ii, jj = i + di, j + dj
            if ii < 0 or ii >= ny or jj < 0 or jj >= nx:
                continue
            nb = ii * nx + jj
            if not added[nb]:
                continue
            ra, rb = find(parent, idx), find(parent, nb)
            if ra == rb:
                continue
            if birth[ra] < birth[rb] or (birth[ra] == birth[rb] and ra != G_root):
                ra, rb = rb, ra
            if ra == G_root or rb == G_root:
                surv = G_root
                dead = rb if ra == G_root else ra
                for c in members[dead]:
                    zstar[c] = tau
                if np.isfinite(birth[dead]):
                    pairs.append((birth[dead], tau, summit_cell[dead]))
            else:
                surv, dead = ra, rb
                pairs.append((birth[dead], tau, summit_cell[dead]))
            if len(members[dead]) > len(members[surv]) and surv != G_root:
                members[surv], members[dead] = members[dead], members[surv]
            members[surv].extend(members[dead])
            members[dead] = None
            parent[dead] = surv
            if birth[rb] > birth[ra]:
                summit_cell[surv] = summit_cell[rb]
            birth[surv] = max(birth[ra], birth[rb])
    return zstar.reshape(field.shape), pairs


zstar, pairs_full = merge_tree(z, G_cells)
pairs = np.array([(p[0], p[1]) for p in pairs_full])
summit_cells = np.array([p[2] for p in pairs_full])
prom = pairs[:, 0] - pairs[:, 1]

# ----------------------------------------------------------------------------
# Flooded region and descriptors per water level
# ----------------------------------------------------------------------------
S8 = np.ones((3, 3), dtype=int)
S4 = ndimage.generate_binary_structure(2, 1)


def flooded_region(zeta):
    wet = z <= zeta
    lab, _ = ndimage.label(wet, structure=S8)
    sea = np.unique(lab[0, :]); sea = sea[sea > 0]
    return np.isin(lab, sea)


def holes(om):
    """Dry components of the sea-connected flood that touch no domain boundary:
    the first Betti number b1 of the flooded region."""
    dry = ~om
    lab, n = ndimage.label(dry, structure=S4)
    edge = np.unique(np.concatenate([lab[0, :], lab[-1, :], lab[:, 0], lab[:, -1]]))
    edge = set(edge[edge > 0].tolist())
    hole_labels = [k for k in range(1, n + 1) if k not in edge]
    return len(hole_labels), lab, set(hole_labels)


def holes_with_prominence(zeta, thr, lab, hole_labels):
    """Holes of the sea-connected flood whose summit belongs to a terrain
    feature of prominence > thr alive at this level."""
    alive = (pairs[:, 1] <= zeta) & (zeta < pairs[:, 0]) & (prom > thr)
    counted = set()
    for k in np.flatnonzero(alive):
        c = summit_cells[k]
        lbl = lab.ravel()[c]
        if lbl in hole_labels:
            counted.add(lbl)
    return len(counted)


delta = 0.25                                     # bound on the vertical error of the elevation model (m)
threshold = 2 * delta                            # stability theorem: prominence > 2 delta is certified
zetas = np.arange(0.0, 7.0 + 1e-9, 0.01)
A = np.zeros_like(zetas); b1 = np.zeros_like(zetas, dtype=int); b1d = np.zeros_like(zetas, dtype=int)
for k, zt in enumerate(zetas):
    om = flooded_region(zt)
    A[k] = om.sum() * dx * dx
    b1[k], lab, hl = holes(om)
    b1d[k] = holes_with_prominence(zt, threshold, lab, hl)

z_s = zstar[iy_s, ix_s]
summit = max(s for s, d in pairs if d == z_s) if np.any(pairs[:, 1] == z_s) else np.nan
# the knoll island pair: the one whose saddle is z_s and summit the knoll top
knoll_pairs = pairs[np.isclose(pairs[:, 1], z_s)]
knoll_summit = knoll_pairs[:, 0].max()
prominence_knoll = knoll_summit - z_s


import heapq


def evacuation_depth(zeta):
    """Evacuation depth: d(v) = min over routes from v to the high ground G of the maximum
    depth along the route, on the sea-connected depth field, by a minimax
    (bottleneck) Dijkstra started from the cells of G with their own depth."""
    om = flooded_region(zeta)
    h = np.where(om, np.maximum(zeta - z, 0.0), 0.0)
    d = np.full((ny, nx), np.inf)
    heap = []
    for c in G_cells:
        i, j = divmod(int(c), nx)
        d[i, j] = h[i, j]
        heapq.heappush(heap, (d[i, j], i, j))
    while heap:
        du, i, j = heapq.heappop(heap)
        if du > d[i, j]:
            continue
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            ii, jj = i + di, j + dj
            if 0 <= ii < ny and 0 <= jj < nx:
                cand = max(du, h[ii, jj])
                if cand < d[ii, jj]:
                    d[ii, jj] = cand
                    heapq.heappush(heap, (cand, ii, jj))
    return d, om, h


zeta_show = 5.0
# saddle cell: the bottleneck of the village's best route to high ground, i.e. the
# lowest cell of the superlevel component {z >= zstar} (side-sharing routes, as for
# land) that joins the village to the high ground; its elevation is exactly zstar
lab_sup, _ = ndimage.label(z >= z_s, structure=ndimage.generate_binary_structure(2, 1))
comp = lab_sup == lab_sup[iy_s, ix_s]
cand = np.argwhere(comp & (z <= z_s))
iy_sad, ix_sad = min(map(tuple, cand), key=lambda c: (c[0] - iy_s) ** 2 + (c[1] - ix_s) ** 2)
x_sad, y_sad = x[ix_sad], y[iy_sad]
h_ev_map, om_show, _ = evacuation_depth(zeta_show)            # evacuation depth on the modeled depth field
h_loc_map = np.where(om_show, zeta_show - z, np.nan)          # local depth on the flood

h_loc_settle = np.clip(zetas - z_settle, 0, None)
h_bound_settle = np.clip(zetas - z_s, 0, None)                # terrain-based bound
S4b = ndimage.generate_binary_structure(2, 1)


def actual_route_depth(zeta):
    return evacuation_depth(zeta)[0][iy_s, ix_s]


h_ev_settle = np.array([actual_route_depth(zt) for zt in zetas[::10]])
zetas_ev = zetas[::10]
h_bound_map = np.clip(zeta_show - zstar, 0, None)             # terrain-based upper bound
h_ev_map_dry = np.where(om_show, np.nan, h_ev_map)

print(f"settlement elevation           {z_settle:.2f} m")
print(f"bottleneck (saddle) elevation  {z_s:.2f} m")
print(f"saddle cell (x, y) = ({x_sad:.0f}, {y_sad:.0f}) m, terrain there {z[iy_sad, ix_sad]:.5f} m")
print(f"knoll summit                   {knoll_summit:.2f} m, prominence {prominence_knoll:.2f} m")
print(f"islands (summit,saddle) pairs: {len(pairs)}, with prominence > {threshold} m: {int(np.sum(prom > threshold))}")
print(f"max raw island count over zeta: {b1.max()}, max filtered: {b1d.max()}")
print(f"max |actual - bound| at settlement over levels: {np.max(np.abs(h_ev_settle - np.interp(zetas_ev, zetas, h_bound_settle))):.4f} m")
print(f"dry cells at zeta={zeta_show}: {int((~om_show).sum())}, of which bound > actual route depth: {int(np.sum((~om_show) & (h_bound_map > h_ev_map + 1e-9)))}, actual > bound: {int(np.sum(h_ev_map > h_bound_map + 1e-9))}")
print(f"evacuation depth at settlement, zeta={zeta_show}: {h_ev_map[iy_s, ix_s]:.4f} m; bound {h_bound_map[iy_s, ix_s]:.4f} m")
for zt in (3.5, 4.0, 4.5, 5.0, 5.5):
    k = int(round(zt / 0.01))
    print(f"zeta={zt:.1f}  A={A[k]/1e6:.2f} km2  islands raw={b1[k]:2d}  filtered={b1d[k]}  "
          f"settlement: local depth={h_loc_settle[k]:.2f} m  evacuation depth={actual_route_depth(zt):.2f} m  bound={h_bound_settle[k]:.2f} m")
# the 10 cm pair for reference
for zt in (z_s - 0.05, z_s + 0.05):
    k = int(round(zt / 0.01))
    print(f"zeta={zt:.2f}  A={A[k]/1e6:.3f} km2  filtered islands={b1d[k]}  evac depth={actual_route_depth(zt):.2f} m")

# ----------------------------------------------------------------------------
# Figure
# ----------------------------------------------------------------------------
plt.rcParams.update({"font.size": 8.5, "font.family": "serif"})
fig = plt.figure(figsize=(7.2, 9.3))
gs = fig.add_gridspec(2, 2, left=0.085, right=0.905, bottom=0.05, top=0.625, hspace=0.34, wspace=0.40,
                      height_ratios=[0.82, 1.0])
# top row (A, B): 3D views, added after the layout of the four panels below
# (C) and (D): maps at zeta_show; (E): village depths; (F): area and islands
axA, axB = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
axD, axC = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])

ls = LightSource(azdeg=315, altdeg=45)
# land colours: green at the shore, then tan and brown on the high ground. Land is never blue,
# so that blue means water in every panel
from matplotlib.colors import ListedColormap
_n1 = 200
_low = plt.cm.gist_earth(np.linspace(0.42, 0.80, _n1))
_brown, _dark = np.array(plt.cm.gist_earth(0.80)), np.array([0.50, 0.36, 0.22, 1.0])
_high = _brown + (_dark - _brown) * np.linspace(0, 1, 256 - _n1)[:, None]
land_cmap = ListedColormap(np.vstack([_low, _high]))
rgb = ls.shade(z, cmap=land_cmap, vert_exag=25, blend_mode="soft", vmin=0, vmax=8)
ext = [0, Lx, 0, Ly]

# (C) terrain and local water depth at zeta_show
axA.imshow(rgb, origin="lower", extent=ext, interpolation="nearest")
imA = axA.imshow(np.ma.masked_invalid(h_loc_map), origin="lower", extent=ext,
                 cmap="Blues", vmin=0, vmax=5.0, alpha=0.85, interpolation="nearest")
axA.contour(X, Y, z, levels=np.arange(1, 8, 1), colors="k", linewidths=0.25, alpha=0.5)
axA.plot(xr, 260.0, "k+", ms=9, mew=1.6)
axA.set_title(rf"(C) water depth on the flooded land, $\zeta={zeta_show:.1f}$ m", fontsize=8.5)
axA.set_xlabel("x (m)"); axA.set_ylabel("y (m)")
axA.text(30, 40, "sea", color="w", fontsize=8)
cbA = fig.colorbar(imA, ax=axA, fraction=0.035, pad=0.02, shrink=0.8)
cbA.set_label("water depth $h$ (m)")
axA.annotate("village\ndry, $h=0$", xy=(xr, 260.0), xytext=(1300, 420), fontsize=7.5,
             ha="left", va="center", arrowprops=dict(arrowstyle="-", lw=0.7, color="k"),
             bbox=dict(boxstyle="round,pad=0.25", fc="w", ec="0.5", lw=0.5, alpha=0.9))

# (D) evacuation depth on dry land at zeta_show
axB.imshow(rgb, origin="lower", extent=ext, interpolation="nearest")
axB.imshow(np.ma.masked_invalid(h_loc_map), origin="lower", extent=ext,
           cmap="Blues", vmin=0, vmax=5.0, alpha=0.85, interpolation="nearest")
axB.contour(X, Y, z, levels=np.arange(1, 8, 1), colors="k", linewidths=0.25, alpha=0.5)
hmask = np.ma.masked_where(~(h_ev_map_dry > 0), h_ev_map_dry)
im = axB.imshow(hmask, origin="lower", extent=ext, cmap="YlOrRd", vmin=0, vmax=2.0, alpha=0.9,
                interpolation="nearest")
axB.plot(xr, 260.0, "k+", ms=9, mew=1.6)
axB.set_title(rf"(D) depth on the way out from each dry place, $\zeta={zeta_show:.1f}$ m", fontsize=8.5)
axB.set_xlabel("x (m)")
cb = fig.colorbar(im, ax=axB, fraction=0.035, pad=0.02, shrink=0.8)
cb.set_label("evacuation depth $h^\\ast$ (m)")
axB.annotate(rf"village" "\n" rf"$h^\ast={h_ev_map[iy_s, ix_s]:.2f}$ m" "\ncut off", xy=(xr, 260.0), xytext=(1250, 400), fontsize=7.5,
             ha="left", va="center", arrowprops=dict(arrowstyle="-", lw=0.7, color="k"),
             bbox=dict(boxstyle="round,pad=0.25", fc="w", ec="0.5", lw=0.5, alpha=0.9))
axB.plot(x_sad, y_sad, marker="v", ms=6, mfc="w", mec="k", mew=0.8, ls="none")
axB.annotate(rf"saddle, {z_s:.2f} m", xy=(x_sad, y_sad), xytext=(1250, 760), fontsize=7.5,
             ha="left", va="center", arrowprops=dict(arrowstyle="-", lw=0.7, color="k"),
             bbox=dict(boxstyle="round,pad=0.25", fc="w", ec="0.5", lw=0.5, alpha=0.9))

# (F) area and island counts versus zeta
axC.plot(zetas, A / 1e6, color="C0", lw=1.4, label=r"flooded area (km$^2$)")
axC.set_xlabel(r"water level $\zeta$ (m)"); axC.set_ylabel(r"flooded area (km$^2$)")
axC.set_xlim(0, 7)
axC2 = axC.twinx()
axC2.step(zetas, b1, where="post", color="0.6", lw=0.8, clip_on=False, zorder=3, label="all detected islands")
axC2.step(zetas, b1d, where="post", color="C3", lw=1.6, clip_on=False, zorder=4, label=rf"islands with" "\n" rf"prominence > {threshold:.1f} m")
axC2.set_ylabel("number of dry islands")
axC2.set_ylim(0, 1.5 * max(3, b1.max()) + 0.5)
axC.set_ylim(0, 4.8)
axC.set_yticks([0, 1, 2, 3, 4])
axC2.set_yticks(range(0, 11))   # a labeled mark at every whole number of islands
for zc, lab, ha, yy in [(z_s, "saddle ", "right", 2.2), (knoll_summit, "summit ", "right", 3.3)]:
    axC.axvline(zc, color="k", ls=":", lw=0.8)
    axC.text(zc, yy, lab, ha=ha, va="top", fontsize=7.5)
h1, l1 = axC.get_legend_handles_labels(); h2, l2 = axC2.get_legend_handles_labels()
axC.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7, frameon=True, facecolor="w", edgecolor="none", framealpha=0.95,
           handlelength=1.3, handletextpad=0.4, borderaxespad=0.2)
axC.set_title("(F) area and islands versus water level", fontsize=8.5)


def _cut_at(x, y, top):
    """Keep the curve up to y = top, ending exactly there (linear interpolation)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    k = np.argmax(y > top) if np.any(y > top) else len(y)
    if k == len(y) or k == 0:
        return x[:k or len(y)], y[:k or len(y)]
    xe = x[k - 1] + (top - y[k - 1]) * (x[k] - x[k - 1]) / (y[k] - y[k - 1])
    return np.append(x[:k], xe), np.append(y[:k], top)

# (E) village: local versus evacuation depth
axD.plot(zetas, h_loc_settle, color="C0", lw=1.6, clip_on=False, zorder=3, label="local depth")
axD.plot(*_cut_at(zetas_ev, h_ev_settle, 3.0), color="C3", lw=1.6, clip_on=False, zorder=4, label=r"evacuation depth $h^\ast$")
axD.plot(*_cut_at(zetas, h_bound_settle, 3.0), color="k", lw=0.8, ls="--", clip_on=False, zorder=5, label=r"bound $(\zeta-z^\ast)_+$")
axD.axvspan(z_s, z_settle, color="C3", alpha=0.08)
axD.axvline(z_s, color="k", ls=":", lw=0.8); axD.axvline(z_settle, color="k", ls=":", lw=0.8)
for zc, lab in [(z_s, "saddle "), (z_settle, "village ")]:
    axD.text(zc, 0.35, lab, ha="right", va="center", fontsize=7.5)
axD.text(0.5 * (z_s + z_settle), 2.93, 'Village dry,\nway out flooded',
         ha="center", va="top", fontsize=7, color="C3")
axD.set_xlim(0, 7); axD.set_ylim(0, 3.0)
axD.set_xlabel(r"water level $\zeta$ (m)"); axD.set_ylabel("depth (m)")
axD.legend(loc="upper left", fontsize=7, frameon=False, handlelength=1.3, handletextpad=0.4, borderaxespad=0.2)
axD.set_title("(E) depths at the village versus water level", fontsize=8.5)


# (A), (B) 3D views of the terrain before the flood and at zeta_show
WATER = (0.16, 0.42, 0.75)
_lab, _ = ndimage.label(z <= zeta_show, structure=np.ones((3, 3)))
_flood = (_lab == _lab[0, 0]).astype(float)        # sea-connected flood, as in the maps below
_st = 2
for _k, (_zeta, _title) in enumerate([(0.0, "(A) before the flood, sea at 0 m"),
                                      (zeta_show, rf"(B) during the flood, $\zeta={zeta_show:.1f}$ m")]):
    ax3 = fig.add_axes([0.475 * _k + 0.025, 0.635, 0.47, 0.36], projection="3d", computed_zorder=False)
    ax3.plot_surface(X[::_st, ::_st], Y[::_st, ::_st], z[::_st, ::_st], facecolors=rgb[::_st, ::_st], rstride=1, cstride=1,
                     linewidth=0, antialiased=False, shade=False, zorder=1, rasterized=True)
    _xs, _ys = np.meshgrid(np.array([0.0, Lx]), np.array([-260.0, 0.0]))
    ax3.plot_surface(_xs, _ys, np.full_like(_xs, _zeta), color=WATER, alpha=0.82, linewidth=0, edgecolor="none",
                     shade=False, zorder=2)
    if _zeta > 0:
        ax3.contourf(X, Y, _flood, levels=[0.5, 1.5], zdir="z", offset=_zeta, colors=[WATER], alpha=0.82, zorder=3)
    _zt = max(z_settle, _zeta) + 0.25
    ax3.plot([xr], [260.0], [_zt], marker="+", color="k", ms=9, mew=1.6, zorder=10)
    ax3.text(xr + 60, 230.0, _zt + 0.5, "village", fontsize=7.5, zorder=11)
    ax3.plot([x_sad], [y_sad], [max(z_s, _zeta) + 0.3], marker="v", mfc="w", mec="k", ms=6, mew=0.8, zorder=10)
    ax3.text(x_sad - 80, y_sad + 60, max(z_s, _zeta) + 1.4, rf"saddle, {z_s:.2f} m", ha="right", fontsize=7.5, zorder=11)
    ax3.text(1000.0, 1560.0, 9.6, "high ground", ha="center", fontsize=7.5, zorder=11)
    ax3.text(1650.0, -150.0, _zeta + 0.3, "sea", color="w", fontsize=8, zorder=11)
    ax3.set_xlim(0, Lx); ax3.set_ylim(-260, Ly); ax3.set_zlim(0, 10)
    ax3.set_box_aspect((2.0, 1.76, 0.5), zoom=0.86)
    ax3.view_init(elev=36, azim=-128)
    ax3.set_xlabel("x (m)", labelpad=-4); ax3.set_ylabel("y (m)", labelpad=-4); ax3.zaxis.set_rotate_label(False); ax3.set_zlabel("z (m)", labelpad=-9, rotation=90)
    ax3.set_xticks([0, 500, 1000, 1500, 2000]); ax3.set_yticks([0, 500, 1000, 1500]); ax3.set_zticks([0, 5, 10])
    ax3.tick_params(pad=-3, labelsize=7)
    for _a in (ax3.xaxis, ax3.yaxis, ax3.zaxis):
        _a.pane.set_alpha(0.0)
    ax3.grid(False)
    fig.text(0.26 + 0.475 * _k, 0.982, _title, ha="center", va="center", fontsize=8.5)
out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
os.makedirs(out_dir, exist_ok=True)
fig.savefig(os.path.join(out_dir, "synthetic_flood_topology.png"), dpi=300)
fig.savefig(os.path.join(out_dir, "synthetic_flood_topology.pdf"), dpi=300)
print("figure written")
