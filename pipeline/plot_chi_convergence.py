"""
pipeline/plot_chi_convergence.py
--------------------------------
Convergence report for the baryons (and optionally the vacuum): one row per
sector, one line per g, four panels.

  (a) energy vs chi:   (E_chi - E_chimax) / |E_chimax|  (variational, so > 0)
  (b) entropy vs chi:  |S_chi - S_chimax| / S_chimax at the reference (central) bond
  (c) truncation error at the reference bond vs chi
  (d) sweep convergence: last sweep's max|dE/E| (solid) and max|dS| (dashed)
      vs chi, with the stopping thresholds as grey lines

(a)-(c) come from the last row of run_chi-*/basic.csv (the reference bond:
energy, entanglement, error); (d) from the last row of convergence.csv.
Filled markers = converged (status ok), hollow = prov/old, same statuses as
pipeline/plot_entropy_chis_vs_g.py. A chi run with no sweep history (e.g. a
SWEEPS_DESCEND=0 resume) has no (d) point.

Usage (on the cluster, from the TTNOpt root):
  python -m pipeline.plot_chi_convergence --lx 5 --ly 9 --shape hexagon \
      --drive-path /home/fradm/projects/5_Z3 --g-values 0.7 0.9 1.1 1.3 1.5
"""
import argparse
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from pipeline.plot_entropy_chis_vs_g import SECTORS, collect


def last_row(path):
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    return df.iloc[-1] if len(df) else None


def gather(folder, g_values, chis):
    """One row per (g, chi): E, S, eps from basic.csv, sweep criteria from convergence.csv."""
    status = collect(folder, chis).set_index(["g", "chi"])["status"]
    rows = []
    for g in g_values:
        gf = f"{folder}/g_{-abs(g):.3f}"
        for chi in chis:
            b = last_row(f"{gf}/run_chi-{chi}/basic.csv")
            c = last_row(f"{gf}/run_chi-{chi}/convergence.csv")
            rows.append({
                "g": abs(g), "chi": chi,
                "E": b["energy"] if b is not None else np.nan,
                "S": b["entanglement"] if b is not None else np.nan,
                "eps": b["error"] if b is not None else np.nan,
                "dE": c["max_energy_reldiff"] if c is not None else np.nan,
                "dS": c["max_ee_diff"] if c is not None else np.nan,
                "sweeps": c["sweep"] if c is not None else np.nan,
                "status": status.get((-abs(g), chi), "--"),
            })
    return pd.DataFrame(rows)


def draw(ax, x, y, ok, color, ls="-"):
    x, y, ok = np.asarray(x), np.asarray(y), np.asarray(ok)
    m = np.isfinite(y)
    ax.plot(x[m], y[m], ls, color=color, lw=1.4)
    ax.plot(x[m & ok], y[m & ok], "o", color=color, ms=5)
    ax.plot(x[m & ~ok], y[m & ~ok], "o", color=color, ms=5, mfc="white", mew=1.3)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--lx", type=int, required=True)
    p.add_argument("--ly", type=int, required=True)
    p.add_argument("--shape", required=True)
    p.add_argument("--drive-path", default="/home/fradm/projects/5_Z3")
    p.add_argument("--g-values", type=float, nargs="+", default=[0.7, 0.9, 1.1, 1.3, 1.5], help="|g|")
    p.add_argument("--chis", type=int, nargs="+", default=[9, 27, 50, 81])
    p.add_argument("--sectors", nargs="+", default=["on-axis R2", "off-axis custom1"],
                   help=f"any of: {', '.join(repr(s[0]) for s in SECTORS)}")
    p.add_argument("--energy-threshold", type=float, default=1e-10)
    p.add_argument("--entanglement-threshold", type=float, default=1e-8)
    p.add_argument("--out-dir", default=None)
    args = p.parse_args()

    root = f"{args.drive_path}/shape_{args.shape}/_Lx{args.lx}_Ly{args.ly}"
    chis = sorted(args.chis)
    chimax = chis[-1]
    sectors = [s for s in SECTORS if s[0] in args.sectors]
    gcol = plt.get_cmap("viridis")
    gs = sorted(abs(g) for g in args.g_values)
    color = {g: gcol(0.1 + 0.8 * k / max(len(gs) - 1, 1)) for k, g in enumerate(gs)}

    fig, axes = plt.subplots(len(sectors), 4, figsize=(19, 4.3 * len(sectors)), squeeze=False)
    for r, (name, rel, _) in enumerate(sectors):
        folder = f"{root}/{rel}"
        if not os.path.isdir(folder):
            print(f"WARNING: {name}: no folder {folder}")
            continue
        df = gather(folder, gs, chis)
        print(f"\n{name}")
        print(df.assign(E=df["E"].map("{:.10f}".format)).to_string(index=False))
        ax_e, ax_s, ax_t, ax_c = axes[r]
        for g in gs:
            d = df[df["g"] == g].sort_values("chi")
            ok = (d["status"] == "ok").values
            emax = d.loc[d["chi"] == chimax, "E"]
            if len(emax) and np.isfinite(emax.iloc[0]):
                lo = d["chi"] < chimax
                rel_e = (d["E"] - emax.iloc[0]) / abs(emax.iloc[0])
                draw(ax_e, d["chi"][lo], rel_e[lo].clip(lower=1e-16), ok[lo.values], color[g])
            smax = d.loc[d["chi"] == chimax, "S"]
            if len(smax) and np.isfinite(smax.iloc[0]) and smax.iloc[0] > 0:
                lo = d["chi"] < chimax
                rel_s = (d["S"] - smax.iloc[0]).abs() / smax.iloc[0]
                draw(ax_s, d["chi"][lo], rel_s[lo].clip(lower=1e-16), ok[lo.values], color[g])
            draw(ax_t, d["chi"], d["eps"].clip(lower=1e-16), ok, color[g])
            draw(ax_c, d["chi"], d["dE"].clip(lower=1e-18), ok, color[g], "-")
            draw(ax_c, d["chi"], d["dS"].clip(lower=1e-18), ok, color[g], "--")
        ax_c.axhline(args.energy_threshold, color="0.5", lw=0.8)
        ax_c.axhline(args.entanglement_threshold, color="0.5", lw=0.8, ls="--")

        ax_e.set_ylabel(f"{name}\n" + r"$(E_\chi - E_{%d})/|E_{%d}|$" % (chimax, chimax))
        ax_s.set_ylabel(r"$|S_\chi - S_{%d}|/S_{%d}$ (reference bond)" % (chimax, chimax))
        ax_t.set_ylabel("truncation error (reference bond)")
        ax_c.set_ylabel(r"last sweep: max$|\Delta E/E|$ (—), max$|\Delta S|$ (- -)")
        for ax in (ax_e, ax_s, ax_t, ax_c):
            ax.set_yscale("log")
        for ax in axes[r]:
            ax.set_xscale("log")
            ax.set_xticks(chis)
            ax.set_xticklabels([str(c) for c in chis])
            ax.minorticks_off()
            ax.grid(alpha=0.3)
            if r == len(sectors) - 1:
                ax.set_xlabel(r"bond dimension $\chi$")

    titles = ["(a) energy convergence in $\\chi$", "(b) entropy convergence in $\\chi$",
              "(c) truncation error", "(d) convergence over sweeps"]
    for ax, t in zip(axes[0], titles):
        ax.set_title(t)
    handles = [Line2D([], [], color=color[g], marker="o", label=f"g = {g:.1f}") for g in gs]
    handles += [Line2D([], [], color="0.3", marker="o", ls="", label="converged"),
                Line2D([], [], color="0.3", marker="o", mfc="white", ls="", label="not converged / old")]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False,
               bbox_to_anchor=(0.5, -0.01))
    fig.suptitle(f"convergence -- {args.lx}x{args.ly} {args.shape}", fontsize=13)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    out_dir = args.out_dir or f"{args.drive_path}/figures"
    os.makedirs(out_dir, exist_ok=True)
    tag = "_".join(s[0].split()[0] for s in sectors)
    out = f"{out_dir}/chi_convergence_{args.lx}x{args.ly}_{args.shape}_{tag}.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    print("\nsaved:", out)


if __name__ == "__main__":
    main()
