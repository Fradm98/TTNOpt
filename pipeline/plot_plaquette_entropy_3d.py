"""
pipeline/plot_plaquette_entropy_3d.py
-------------------------------------
3D landscape of the single-plaquette entropy S_p: the entropy between one
plaquette and the rest of the lattice, from that plaquette's 3x3 reduced
density matrix. ttnopt writes it on the plaquette's physical leg in
basic.csv (the row whose node1 or node2 is the plaquette label).

Default style "surface": the lattice itself is the mesh -- each plaquette is
one triangle coloured by its own S_p, and each site is lifted to the mean
S_p of the plaquettes around it, which gives a continuous landscape.
--style prism draws one prism of height S_p per plaquette instead (exact
heights, but matplotlib's depth sorting gets messy). One column per g, one
row per sector (vacuum, on-axis R2, off-axis custom1). With --zscale row
(default) a row shares one z scale across g, so frames compare directly;
--zscale panel rescales every panel to show the shape at each g.
A second figure shows the excess S_p(baryon) - S_p(vacuum) at the same g
and chi, which isolates the flux string.

For each (sector, g) the requested chi is used if its basic.csv exists,
otherwise the largest chi below it (the panel title says which).

Usage (on the cluster, from the TTNOpt root):
  python -m pipeline.plot_plaquette_entropy_3d --lx 5 --ly 9 --shape hexagon \
      --drive-path /home/fradm/projects/5_Z3 --g-values 0.9 1.1 1.3 --chi 81
"""
import argparse
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors as mcolors
from mpl_toolkits.mplot3d.art3d import Poly3DCollection, Line3DCollection

from pipeline.plot_entropy_chis_vs_g import SECTORS
from Z3_funcs.lattice_plaquettes import label_plaquettes, get_coord_charges
from Z3_funcs.visualize_plaquettes import triangle_vertices, site_pos

# charges of each sector: None = vacuum, "R<n>" = symmetric baryon of radius n,
# otherwise explicit (xs, ys) site coordinates
CHARGES = {
    "vacuum": None,
    "on-axis R2": "R2",
    "off-axis custom1": ([-1, -2, 3], [2, 7, 3]),
}


def charge_sites(name, lx, ly, shape):
    spec = CHARGES.get(name)
    if spec is None:
        return []
    if isinstance(spec, str):
        xs, ys = get_coord_charges(lx, ly, bound_state="baryon", shape=shape, R=int(spec[1:]))
    else:
        xs, ys = spec
    return [site_pos(i, j) for i, j in zip(xs, ys)]


def read_sp(g_folder, chi, chis, n_plaq):
    """S_p per plaquette label from the largest available chi <= chi, or (None, None)."""
    for c in sorted([c for c in chis if c <= chi], reverse=True):
        f = f"{g_folder}/run_chi-{c}/basic.csv"
        if not os.path.exists(f):
            continue
        df = pd.read_csv(f)
        sp = np.full(n_plaq, np.nan)
        for n1, n2, s in zip(df["node1"].astype(int), df["node2"].astype(int), df["entanglement"]):
            leaf = n1 if n1 < n_plaq else (n2 if n2 < n_plaq else None)
            if leaf is not None:
                sp[leaf] = s
        return c, sp
    return None, None


def draw_prisms(ax, tris, heights, cmap, norm, floor_edges, charges, ztop):
    """Triangular prism per plaquette; side faces shaded darker than the top."""
    faces, fcols = [], []
    for v, h in zip(tris, heights):
        if np.isnan(h):
            continue
        c = np.array(cmap(norm(h)))
        top = [(x, y, h) for x, y in v]
        faces.append(top)
        fcols.append(c)
        for k in range(3):
            (x0, y0), (x1, y1) = v[k], v[(k + 1) % 3]
            faces.append([(x0, y0, 0), (x1, y1, 0), (x1, y1, h), (x0, y0, h)])
            fcols.append(np.r_[c[:3] * 0.72, 1.0])
    ax.add_collection3d(Line3DCollection(floor_edges, colors="#bbbbbb", linewidths=0.4))
    ax.add_collection3d(Poly3DCollection(faces, facecolors=fcols, edgecolors=(1, 1, 1, 0.35),
                                         linewidths=0.25))
    for x, y in charges:
        ax.plot([x, x], [y, y], [0, ztop], color="crimson", lw=1.0, ls="--", zorder=50)
        ax.scatter([x], [y], [ztop], marker="*", s=90, color="crimson", depthshade=False, zorder=51)


def draw_surface(ax, tris, values, cmap, norm, floor_edges, charges, ztop):
    """Lattice as a mesh: triangle colour = S_p, site height = mean S_p around the site."""
    key = lambda x, y: (round(x, 6), round(y, 6))
    acc = {}
    for v, s in zip(tris, values):
        if np.isnan(s):
            continue
        for x, y in v:
            acc.setdefault(key(x, y), []).append(s)
    zsite = {k: np.mean(s) for k, s in acc.items()}
    light = np.array([-0.4, -0.5, 0.75]) / np.linalg.norm([-0.4, -0.5, 0.75])
    zspan = max(abs(ztop), 1e-12)
    faces, fcols = [], []
    for v, s in zip(tris, values):
        if np.isnan(s):
            continue
        f = np.array([(x, y, zsite[key(x, y)]) for x, y in v])
        faces.append(f)
        # shade with the normal of the triangle in display-like units (z rescaled)
        g = f.copy()
        g[:, 2] *= 3.0 / zspan
        n = np.cross(g[1] - g[0], g[2] - g[0])
        n = n / (np.linalg.norm(n) or 1.0)
        shade = 0.7 + 0.3 * abs(np.dot(n, light))
        c = np.array(cmap(norm(s)))
        fcols.append(np.r_[c[:3] * shade, 1.0])
    ax.add_collection3d(Line3DCollection(floor_edges, colors="#cccccc", linewidths=0.4))
    ax.add_collection3d(Poly3DCollection(faces, facecolors=fcols, edgecolors=(1, 1, 1, 0.5),
                                         linewidths=0.3))
    for x, y in charges:
        ax.plot([x, x], [y, y], [0, ztop], color="crimson", lw=1.0, ls="--", zorder=50)
        ax.scatter([x], [y], [ztop], marker="*", s=90, color="crimson", depthshade=False, zorder=51)


def setup_axes(ax, xy, zlim, elev, azim, title):
    ax.set_xlim(xy[:, 0].min(), xy[:, 0].max())
    ax.set_ylim(xy[:, 1].min(), xy[:, 1].max())
    ax.set_zlim(*zlim)
    ax.set_box_aspect((np.ptp(xy[:, 0]), np.ptp(xy[:, 1]), 0.45 * np.ptp(xy[:, 0])))
    ax.view_init(elev=elev, azim=azim)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.tick_params(axis="z", labelsize=7, pad=1)
    ax.xaxis.pane.set_visible(False)
    ax.yaxis.pane.set_visible(False)
    ax.zaxis.pane.set_alpha(0.05)
    ax.set_title(title, fontsize=10, pad=0)


def grid_figure(rows, g_values, tris, floor_edges, xy, cmap_for_row, zlim_for_row,
                label_for_row, elev, azim, title, out, style="surface", zscale="row"):
    draw = draw_surface if style == "surface" else draw_prisms
    fig = plt.figure(figsize=(4.6 * len(g_values) + 0.8, 4.2 * len(rows)))
    for r, (name, panels) in enumerate(rows):
        zlo, zhi = zlim_for_row[name]
        cmap, norm = cmap_for_row[name]
        for c, g in enumerate(g_values):
            ax = fig.add_subplot(len(rows), len(g_values), r * len(g_values) + c + 1, projection="3d")
            chi_used, h, charges = panels[g]
            if h is None:
                ax.text2D(0.5, 0.5, "no data", transform=ax.transAxes, ha="center")
                ax.set_axis_off()
                continue
            if zscale == "panel":
                amp = np.nanmax(np.abs(h)) or 1.0
                lo, hi = (-1.08 * amp, 1.08 * amp) if zlo < 0 else (0.0, 1.08 * amp)
                nrm = mcolors.Normalize(-amp, amp) if zlo < 0 else mcolors.Normalize(0, amp)
            else:
                lo, hi, nrm = zlo, zhi, norm
            draw(ax, tris, h, cmap, nrm, floor_edges, charges, hi)
            setup_axes(ax, xy, (min(lo, 0), hi), elev, azim,
                       f"{name}   g={g:.1f}   chi={chi_used}")
        if zscale == "row":
            sm = matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap)
            cax = fig.add_axes([0.93, 1 - (r + 0.8) / len(rows), 0.012, 0.6 / len(rows)])
            fig.colorbar(sm, cax=cax).set_label(label_for_row[name], fontsize=9)
    fig.suptitle(title, fontsize=13)
    fig.subplots_adjust(left=0.01, right=0.91, top=1 - 0.18 / len(rows), bottom=0.01, wspace=0.0, hspace=0.06)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=170)
    plt.close(fig)
    print("saved:", out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--lx", type=int, required=True)
    p.add_argument("--ly", type=int, required=True)
    p.add_argument("--shape", required=True)
    p.add_argument("--drive-path", default="/home/fradm/projects/5_Z3")
    p.add_argument("--g-values", type=float, nargs="+", default=[0.9, 1.1, 1.3],
                   help="|g|; folders are g_-<|g|> with 3 decimals")
    p.add_argument("--chi", type=int, default=81)
    p.add_argument("--chis", type=int, nargs="+", default=[9, 27, 50, 81],
                   help="chis to fall back to when --chi has no basic.csv")
    p.add_argument("--style", choices=["surface", "prism"], default="surface")
    p.add_argument("--zscale", choices=["row", "panel"], default="row",
                   help="row: one z scale per sector across g; panel: rescale every panel")
    p.add_argument("--elev", type=float, default=38)
    p.add_argument("--azim", type=float, default=-62)
    p.add_argument("--out-dir", default=None)
    args = p.parse_args()

    root = f"{args.drive_path}/shape_{args.shape}/_Lx{args.lx}_Ly{args.ly}"
    _, order, _ = label_plaquettes(args.lx, args.ly, args.shape)
    n_plaq = len(order)
    tris = [None] * n_plaq
    for lab, i, j, t in order:
        tris[lab] = triangle_vertices(i, j, t)
    xy = np.vstack(tris)
    floor_edges = [[(*v[k], 0), (*v[(k + 1) % 3], 0)] for v in tris for k in range(3)]

    # ---- read ----
    data = {}  # name -> {g: (chi_used, S_p, charges)}
    for name, rel, _ in SECTORS:
        folder = f"{root}/{rel}"
        charges = charge_sites(name, args.lx, args.ly, args.shape)
        data[name] = {}
        for g in args.g_values:
            chi_used, sp = read_sp(f"{folder}/g_{-abs(g):.3f}", args.chi, args.chis, n_plaq)
            data[name][g] = (chi_used, sp, charges)
            if sp is None:
                print(f"  {name:17s} g={g:.1f}: no basic.csv")
            else:
                print(f"  {name:17s} g={g:.1f}: chi={chi_used:3d}  S_p max={np.nanmax(sp):.4f}"
                      f"  mean={np.nanmean(sp):.4f}  sum={np.nansum(sp):.4f}")

    out_dir = args.out_dir or f"{args.drive_path}/figures"
    tag = f"{args.lx}x{args.ly}_{args.shape}_chi{args.chi}" + ("_panelscale" if args.zscale == "panel" else "")

    # ---- figure 1: S_p per sector ----
    rows = [(name, data[name]) for name, _, _ in SECTORS
            if any(v[1] is not None for v in data[name].values())]
    cmaps, zlims, labels = {}, {}, {}
    for name, panels in rows:
        zmax = max(np.nanmax(v[1]) for v in panels.values() if v[1] is not None)
        zmax = zmax if zmax > 0 else 1.0
        zlims[name] = (0.0, 1.08 * zmax)
        cmaps[name] = (plt.get_cmap("GnBu"), mcolors.Normalize(0, zmax))
        labels[name] = r"$S_p$"
    if rows:
        grid_figure(rows, args.g_values, tris, floor_edges, xy, cmaps, zlims, labels,
                    args.elev, args.azim,
                    f"single-plaquette entropy $S_p$ -- {args.lx}x{args.ly} {args.shape} (" + ("each row: own z scale" if args.zscale == "row" else "each panel rescaled") + ")",
                    f"{out_dir}/plaquette_entropy_3d_{tag}.png", args.style, args.zscale)

    # ---- figure 2: excess over the vacuum ----
    vac = data.get("vacuum", {})
    rows, cmaps, zlims, labels = [], {}, {}, {}
    for name, _, _ in SECTORS:
        if name == "vacuum":
            continue
        panels = {}
        for g in args.g_values:
            chi_b, sp_b, charges = data[name][g]
            chi_v, sp_v, _ = vac.get(g, (None, None, None))
            if sp_b is None or sp_v is None:
                panels[g] = (None, None, charges)
            else:
                lab = chi_b if chi_b == chi_v else f"{chi_b}/vac {chi_v}"
                panels[g] = (lab, sp_b - sp_v, charges)
        if all(v[1] is None for v in panels.values()):
            continue
        amp = max(np.nanmax(np.abs(v[1])) for v in panels.values() if v[1] is not None) or 1.0
        rows.append((name, panels))
        zlims[name] = (-1.08 * amp, 1.08 * amp)
        cmaps[name] = (plt.get_cmap("RdBu_r"), mcolors.Normalize(-amp, amp))
        labels[name] = r"$S_p - S_p^{\rm vac}$"
    if rows:
        grid_figure(rows, args.g_values, tris, floor_edges, xy, cmaps, zlims, labels,
                    args.elev, args.azim,
                    f"excess single-plaquette entropy over the vacuum -- {args.lx}x{args.ly} {args.shape}",
                    f"{out_dir}/plaquette_entropy_excess_3d_{tag}.png", args.style, args.zscale)


if __name__ == "__main__":
    main()
