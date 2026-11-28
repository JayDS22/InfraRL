"""Render the online SLA adaptation figure.

Reads results/online_dual/online_dual_trace.csv (produced by
`python -m infrarl.online.online_dual`) and writes a two-panel figure in
the UMD editorial palette:

  top:    lambda(epoch) across seeds (crimson mean + +-1 std band)
  bottom: measured compliance(epoch) across seeds (graphite mean + band),
          gold rules at the before/after targets

A vertical dashed line at the shift epoch separates the two regimes.

Run: python scripts/render_online_dual.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# UMD palette (mirrors scripts/render_editorial_figures.py)
CRIMSON = "#E21833"
GOLD = "#FFD520"
INK = "#2C2A29"
GRAY_MED = "#6B6B6B"
GRID = "#E8E8E8"
WHITE = "#FFFFFF"

RC = {
    "figure.facecolor": WHITE,
    "axes.facecolor": WHITE,
    "savefig.facecolor": WHITE,
    "savefig.edgecolor": WHITE,
    "axes.edgecolor": INK,
    "axes.linewidth": 0.8,
    "axes.labelcolor": INK,
    "axes.titlecolor": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.alpha": 0.6,
    "grid.linewidth": 0.7,
    "xtick.color": INK,
    "ytick.color": INK,
    "text.color": INK,
    "font.family": "DejaVu Sans",
    "font.size": 13,
    "axes.titlesize": 16,
    "axes.labelsize": 14,
    "legend.frameon": False,
    "legend.fontsize": 11,
}


def _mean_std_over_seeds(df: pd.DataFrame, col: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    g = df.groupby("epoch")[col].agg(["mean", "std"]).fillna(0.0)
    return g.index.values, g["mean"].values, g["std"].values


def render(trace_csv: Path, out_paths: list[Path]) -> None:
    df = pd.read_csv(trace_csv)
    shift_at = int(df[df["target"] != df["target"].iloc[0]]["epoch"].min())
    target_before = float(df["target"].iloc[0])
    target_after = float(df[df["epoch"] == df["epoch"].max()]["target"].iloc[0])

    ep_l, m_l, s_l = _mean_std_over_seeds(df, "lambda")
    ep_c, m_c, s_c = _mean_std_over_seeds(df, "measured_compliance")

    with plt.rc_context(RC):
        fig, (ax_l, ax_c) = plt.subplots(2, 1, figsize=(10, 7.5), sharex=True)

        # Top: lambda
        ax_l.plot(ep_l, m_l, color=CRIMSON, lw=2.4, zorder=4, label="lambda mean")
        ax_l.fill_between(ep_l, m_l - s_l, m_l + s_l,
                          color=CRIMSON, alpha=0.18, zorder=2,
                          label="+-1 std across seeds")
        ax_l.axvline(shift_at, color=INK, lw=0.9, linestyle="--", alpha=0.7)
        ax_l.annotate(
            f"target: {target_before:.2f} -> {target_after:.2f}",
            xy=(shift_at, ax_l.get_ylim()[1] if False else m_l.max()),
            xytext=(shift_at + 0.6, m_l.max() * 1.02),
            fontsize=11, color=INK, style="italic",
        )
        ax_l.set_ylabel("Lagrange multiplier lambda", labelpad=8)
        ax_l.set_title("Dual variable re-adapts after SLA target shift",
                       pad=12, weight="bold", loc="left")
        ax_l.annotate("", xy=(0.0, 1.03), xytext=(0.15, 1.03),
                      xycoords="axes fraction",
                      arrowprops=dict(arrowstyle="-", color=GOLD, lw=2.6))
        ax_l.legend(loc="lower right")

        # Bottom: compliance with target rails in gold
        ax_c.plot(ep_c, m_c, color=INK, lw=2.4, zorder=4,
                  label="measured compliance mean")
        ax_c.fill_between(ep_c, m_c - s_c, m_c + s_c,
                          color=INK, alpha=0.14, zorder=2,
                          label="+-1 std across seeds")
        ax_c.axhline(target_before, color=GOLD, lw=1.8, alpha=0.95,
                     zorder=3, label=f"target before ({target_before:.2f})")
        ax_c.axhline(target_after, color=GOLD, lw=1.8, alpha=0.95,
                     linestyle="--", zorder=3,
                     label=f"target after ({target_after:.2f})")
        ax_c.axvline(shift_at, color=INK, lw=0.9, linestyle="--", alpha=0.7)
        ax_c.set_xlabel("Training epoch", labelpad=8)
        ax_c.set_ylabel("Measured compliance", labelpad=8)
        ax_c.set_ylim(0.0, 1.05)
        ax_c.legend(loc="lower right", ncol=2)

        fig.tight_layout()
        for out in out_paths:
            out.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out, dpi=200, bbox_inches="tight")
        plt.close(fig)


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    trace = root / "results" / "online_dual" / "online_dual_trace.csv"
    outs = [
        root / "docs" / "presentation" / "online_dual.png",
        root / "results_frozen_v2_test" / "figures" / "online_dual_editorial.png",
    ]
    render(trace, outs)
    for p in outs:
        print(f"wrote {p}")


if __name__ == "__main__":
    main()
