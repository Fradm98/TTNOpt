"""
pipeline/plot_chi_convergence.py
--------------------------------
Convergence in chi for the baryons: g on the x axis, one colour per chi.
One row per sector (default: on-axis R2, off-axis custom1, vacuum), three
columns:

  energy convergence   last sweep's max|dE/E| over all bonds
  entropy convergence  last sweep's max|dS| over all bonds
  truncation error     at the reference (central) bond

The first two are the sweep-to-sweep stopping criteria, from the last row
of run_chi-*/convergence.csv (grey lines: the thresholds); the truncation
error is the last row of run_chi-*/basic.csv. A run with no sweep history
(e.g. a SWEEPS_DESCEND=0 resume) has no point in the first two columns. Filled markers = converged (status ok), hollow = prov/old, the same
statuses as pipeline/plot_entropy_chis_vs_g.py. Every g_* folder of the
sector is used; --g-values restricts that.

Usage (on the cluster, from the TTNOpt root):
  python -m pipeline.plot_chi_convergence --lx 5 --ly 9 --shape hexagon \
      --drive-path /home/fradm/projects/5_Z3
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

CHI_COLORS = ["#4e79a7", "#59a14f", "#f28e2b", "#e15759", "#b07aa1", "#76b7b2"]


def gather(folder, chis):
    """One row per (g, chi): last-sweep max|dE/E|, max|dS|, sweeps, truncation error, status."""
    df = collect(folder, chis)
    cols = {"dE": [], "dS": [], "sweeps": [], "eps": []}
    for g, chi in zip(df["g"], df["chi"]):
        run = f"{folder}/g_{g:.3f}/run_chi-{chi}"
        c = _last(f"{run}/convergence.csv")
        b = _last(f"{run}/basic.csv")
        cols["dE"].append(c["max_energy_reldiff"] if c is not None else np.nan)
        cols["dS"].append(c["max_ee_diff"] if c is not None else np.nan)
        cols["sweeps"].append(c["sweep"] if c is not None else np.nan)
        cols["eps"].append(b["error"] if b is not None else np.nan)
    return df.assign(**cols)


def _last(path):
    if not os.path.exists(path):
        return None
    d = pd.read_csv(path)
    return d.iloc[-1] if len(d) else None


def draw(ax, d, col, color):
    d = d.dropna(subset=[col]).sort_values("g")
    if d.empty:
        return
    ok = (d["status"] == "ok").values
    ax.plot(d["g"], d[col], "-", color=color, lw=1.4)
    ax.plot(d["g"][ok], d[col][ok], "o", color=color, ms=5)
    ax.plot(d["g"][~ok], d[col][~ok], "o", color=color, ms=5, mfc="white", mew=1.3)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--lx", type=int, required=True)
    p.add_argument("--ly", type=int, required=True)
    p.add_argument("--shape", required=True)
    p.add_argument("--drive-path", default="/home/fradm/projects/5_Z3")
    p.add_argument("--chis", type=int, nargs="+", default=[9, 27, 50, 81])
    p.add_argument("--g-values", type=float, nargs="+", default=None,
                   help="|g| to keep (default: every g_* folder)")
    p.add_argument("--sectors", nargs="+", default=["on-axis R2", "off-axis custom1", "vacuum"],
                   help=f"any of: {', '.join(repr(s[0]) for s in SECTORS)}")
    p.add_argument("--energy-threshold", type=float, default=1e-10)
    p.add_argument("--entanglement-threshold", type=float, default=1e-8)
    p.add_argument("--out-dir", default=None)
    args = p.parse_args()

    root = f"{args.drive_path}/shape_{args.shape}/_Lx{args.lx}_Ly{args.ly}"
    chis = sorted(args.chis)
    color = {chi: CHI_COLORS[k % len(CHI_COLORS)] for k, chi in enumerate(chis)}
    by_name = {s[0]: s for s in SECTORS}
    sectors = [by_name[n] for n in args.sectors]  # rows in the order given

    fig, axes = plt.subplots(len(sectors), 3, figsize=(17, 4.6 * len(sectors)), squeeze=False)
    for r, (name, rel, _) in enumerate(sectors):
        folder = f"{root}/{rel}"
        if not os.path.isdir(folder):
            print(f"WARNING: {name}: no folder {folder}")
            continue
        df = gather(folder, chis)
        if args.g_values:
            keep = {round(-abs(g), 3) for g in args.g_values}
            df = df[df["g"].round(3).isin(keep)]
        print(f"\n{name}")
        print(df.sort_values(["g", "chi"], ascending=[False, True]).to_string(index=False))

        ax_e, ax_s, ax_t = axes[r]
        for chi in chis:
            d = df[df["chi"] == chi]
            draw(ax_e, d, "dE", color[chi])
            draw(ax_s, d, "dS", color[chi])
            draw(ax_t, d, "eps", color[chi])
        ax_e.axhline(args.energy_threshold, color="0.5", lw=0.9, ls="--")
        ax_s.axhline(args.entanglement_threshold, color="0.5", lw=0.9, ls="--")
        ax_e.set_ylabel(f"{name}\n" + r"last sweep: max$|\Delta E/E|$")
        ax_s.set_ylabel(r"last sweep: max$|\Delta S|$")
        ax_t.set_ylabel("truncation error (reference bond)")
        for ax in (ax_e, ax_s, ax_t):
            ax.set_yscale("log")
        for ax in axes[r]:
            ax.invert_xaxis()
            ax.grid(alpha=0.3)
            if r == len(sectors) - 1:
                ax.set_xlabel("$g$")

    for ax, t in zip(axes[0], ["energy convergence", "entropy convergence", "truncation error"]):
        ax.set_title(t)
    handles = [Line2D([], [], color=color[chi], marker="o", label=rf"$\chi={chi}$") for chi in chis]
    handles += [Line2D([], [], color="0.5", ls="--", label="threshold"),
                Line2D([], [], color="0.3", marker="o", ls="", label="converged"),
                Line2D([], [], color="0.3", marker="o", mfc="white", ls="", label="not converged / old")]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False,
               bbox_to_anchor=(0.5, -0.01))
    fig.suptitle(f"convergence -- {args.lx}x{args.ly} {args.shape}", fontsize=13)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    out_dir = args.out_dir or f"{args.drive_path}/figures"
    os.makedirs(out_dir, exist_ok=True)
    tag = "_".join(s[0].split()[0] for s in sectors)
    out = f"{out_dir}/chi_convergence_vs_g_{args.lx}x{args.ly}_{args.shape}_{tag}.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    print("\nsaved:", out)


if __name__ == "__main__":
    main()
