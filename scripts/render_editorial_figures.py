"""Re-render the deck's hero figures in UMD research-paper style.

Reads CSVs in `results_frozen_v2_test/`, `results_sensitivity_v1/`, and
`results/recalibrated_20261127/main_test/` and writes re-styled PNGs
alongside the originals as `*_editorial.png`. Deck references these paths.

Palette: UMD crimson for the headline agent (Lagrangian PPO), neutral grays
for everything else. Gold reserved for separator rules, never on data.

Run: `python scripts/render_editorial_figures.py`
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# UMD palette
CRIMSON = "#E21833"
GOLD = "#FFD520"  # separator rule only, never on data
INK = "#2C2A29"
GRAY_MED = "#6B6B6B"
GRAY_LIGHT = "#C4C4C4"
WHITE = "#FFFFFF"
GRID = "#E8E8E8"

HEADLINE = "lagrangian_ppo"

# Non-headline agents get varied grays so lines on multi-agent panels
# stay distinguishable without reading as editorial accents.
AGENT_COLORS = {
    "lagrangian_ppo": CRIMSON,
    "ppo": INK,
    "heuristic": "#3F3D3C",
    "bandit_contextual": "#5A5856",
    "bandit_context_free": GRAY_MED,
    "bandit_discounted": "#8A8886",
    "q_learning": "#A6A4A2",
    "random": GRAY_LIGHT,
}

AGENT_LABEL = {
    "lagrangian_ppo": "Lagrangian PPO",
    "ppo": "PPO",
    "heuristic": "Heuristic",
    "bandit_contextual": "Contextual bandit",
    "bandit_context_free": "Context-free bandit",
    "bandit_discounted": "Discounted bandit",
    "q_learning": "Q-learning",
    "random": "Random",
}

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
    "font.size": 14,
    "axes.titlesize": 18,
    "axes.labelsize": 16,
    "legend.frameon": False,
    "legend.fontsize": 12,
}


def _color(agent: str) -> str:
    return AGENT_COLORS.get(agent, GRAY_MED)


def _label(agent: str) -> str:
    return AGENT_LABEL.get(agent, agent)


def pareto_frontier(points):
    keep = []
    for i, (x, y) in enumerate(points):
        if not any(
            (x2 <= x and y2 >= y) and (x2 < x or y2 > y)
            for j, (x2, y2) in enumerate(points) if j != i
        ):
            keep.append(i)
    return keep


# ponytail: manual label offsets per agent for the Pareto (dx, dy pts, ha).
# Hand-tuned against the v2_test summary numbers so labels do not overlap
# dots or each other. Re-tune if cost/quality values shift.
PARETO_LABEL_OFFSETS: dict[str, tuple[float, float, str]] = {
    "random":              (-16,  18, "right"),
    "q_learning":          (16, -18, "left"),
    "bandit_context_free": (-18,  20, "right"),
    "bandit_contextual":   (16, -18, "left"),
    "bandit_discounted":   (16,  -6, "left"),
    "heuristic":           (16,  22, "left"),
    "ppo":                 (-18, -20, "right"),
    "lagrangian_ppo":      (-24,  -4, "right"),
}


def render_pareto(summary_path: Path, out: Path) -> None:
    summary = pd.read_csv(summary_path).copy()
    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=(10, 6.4))

        pts = list(zip(summary["mean_cost_usd_mean"], summary["avg_quality_mean"]))
        agents_in_order = summary["agent"].tolist()

        # Pareto frontier line underneath
        front_idx = sorted(pareto_frontier(pts), key=lambda i: pts[i][0])
        if len(front_idx) > 1:
            ax.plot(
                [pts[i][0] for i in front_idx],
                [pts[i][1] for i in front_idx],
                linestyle="--", color=GRAY_LIGHT, lw=1.0, alpha=0.9, zorder=1,
            )

        # Crimson "frontier gain" dashed segment from heuristic to lagrangian_ppo
        if "heuristic" in agents_in_order and HEADLINE in agents_in_order:
            h = summary[summary["agent"] == "heuristic"].iloc[0]
            l = summary[summary["agent"] == HEADLINE].iloc[0]
            ax.plot(
                [h["mean_cost_usd_mean"], l["mean_cost_usd_mean"]],
                [h["avg_quality_mean"], l["avg_quality_mean"]],
                linestyle="--", color=CRIMSON, lw=1.4, alpha=0.75, zorder=2,
            )
            # Label the gain segment off to the right of its midpoint, below
            # the line, so it doesn't collide with either endpoint marker.
            mx = (h["mean_cost_usd_mean"] + l["mean_cost_usd_mean"]) / 2
            my = (h["avg_quality_mean"] + l["avg_quality_mean"]) / 2
            ax.annotate(
                "Pareto frontier gain",
                (mx, my), xytext=(18, -18), textcoords="offset points",
                fontsize=11, color=CRIMSON, style="italic", zorder=6,
            )

        # Markers + error bars
        for _, row in summary.iterrows():
            agent = row["agent"]
            is_headline = agent == HEADLINE
            color = _color(agent)
            # Softer error bars at 0.4 alpha
            ax.errorbar(
                row["mean_cost_usd_mean"], row["avg_quality_mean"],
                xerr=row["mean_cost_usd_std"], yerr=row["avg_quality_std"],
                fmt="none", ecolor=color, elinewidth=1.0, capsize=3,
                alpha=0.4, zorder=3,
            )
            ax.scatter(
                row["mean_cost_usd_mean"], row["avg_quality_mean"],
                s=100 if is_headline else 55,
                color=color, edgecolor=color,
                zorder=6 if is_headline else 4,
            )

            dx, dy, ha = PARETO_LABEL_OFFSETS.get(agent, (12, 6, "left"))
            label_color = CRIMSON if is_headline else INK
            weight = "bold" if is_headline else "normal"
            ax.annotate(
                _label(agent),
                (row["mean_cost_usd_mean"], row["avg_quality_mean"]),
                xytext=(dx, dy), textcoords="offset points",
                fontsize=12 if is_headline else 11,
                color=label_color, weight=weight, ha=ha, va="center",
                zorder=7,
            )

        ax.set_xlabel("Mean monthly cost (USD)", labelpad=10)
        ax.set_ylabel("Mean recommended-stack quality", labelpad=10)
        ax.set_title("Quality vs cost across agents", pad=16,
                     fontsize=18, weight="bold", loc="left")

        # Thin gold separator rule under title (never on data)
        ax.annotate("", xy=(0.0, 1.02), xytext=(0.15, 1.02),
                    xycoords="axes fraction",
                    arrowprops=dict(arrowstyle="-", color=GOLD, lw=2.8))

        # Pad x-range so left-anchored labels don't clip
        xmin, xmax = ax.get_xlim()
        pad = (xmax - xmin) * 0.09
        ax.set_xlim(xmin - pad, xmax + pad)

        fig.savefig(out, dpi=200, bbox_inches="tight")
        plt.close(fig)


def render_learning_curves(curves_path: Path, out: Path) -> None:
    curves = pd.read_csv(curves_path)
    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=(10, 5.8))

        agents_sorted = sorted(
            curves["agent"].unique(),
            key=lambda a: (a == HEADLINE, a),
        )
        for agent in agents_sorted:
            sub = curves[curves["agent"] == agent]
            if "eval_reward" not in sub.columns or sub["eval_reward"].isna().all():
                continue
            g = sub.groupby("epoch")["eval_reward"].agg(["mean", "std"]).fillna(0)
            is_headline = agent == HEADLINE
            color = _color(agent)
            ax.plot(
                g.index, g["mean"],
                color=color,
                lw=2.4 if is_headline else 1.2,
                alpha=1.0 if is_headline else 0.85,
                label=_label(agent),
                zorder=5 if is_headline else 3,
            )
            if is_headline:
                ax.fill_between(
                    g.index, g["mean"] - g["std"], g["mean"] + g["std"],
                    color=color, alpha=0.12, zorder=1,
                )

        ax.set_xlabel("Epoch", labelpad=10)
        ax.set_ylabel("Mean eval reward", labelpad=10)
        ax.set_title("Learning curves (held-out eval, mean over seeds)",
                     pad=16, fontsize=18, weight="bold", loc="left")
        ax.annotate("", xy=(0.0, 1.02), xytext=(0.15, 1.02),
                    xycoords="axes fraction",
                    arrowprops=dict(arrowstyle="-", color=GOLD, lw=2.8))
        ax.legend(loc="lower right", ncol=2)
        fig.savefig(out, dpi=200, bbox_inches="tight")
        plt.close(fig)


def render_sensitivity(sens_path: Path, out: Path) -> None:
    sens = pd.read_csv(sens_path)
    with plt.rc_context(RC):
        axes_order = ("quality", "latency", "cost")
        fig, axes = plt.subplots(1, len(axes_order), figsize=(15, 5.2), sharey=True)
        nominal = sens[sens["perturbation"] == "nominal"].groupby("agent")["meets_all"].mean()
        for ax, axis in zip(axes, axes_order):
            mult_col = f"{axis}_mult"
            others = [f"{a}_mult" for a in axes_order if a != axis]
            sub = sens[(sens["perturbation"] == "nominal") |
                       ((sens[mult_col] != 1.0) & (sens[others[0]] == 1.0) & (sens[others[1]] == 1.0))]
            pivot = sub.groupby(["agent", mult_col])["meets_all"].mean().unstack(mult_col)
            if 1.0 not in pivot.columns:
                pivot[1.0] = pivot.index.map(nominal)
            pivot = pivot.reindex(sorted(pivot.columns), axis=1)
            agents_sorted = sorted(pivot.index, key=lambda a: (a == HEADLINE, a))
            for agent in agents_sorted:
                row = pivot.loc[agent]
                is_headline = agent == HEADLINE
                ax.plot(
                    row.index, row.values,
                    marker="o", markersize=7 if is_headline else 5,
                    color=_color(agent),
                    lw=2.4 if is_headline else 1.2,
                    alpha=1.0 if is_headline else 0.8,
                    label=_label(agent),
                    zorder=5 if is_headline else 3,
                )
            ax.axvline(1.0, color=GRAY_MED, lw=0.6, linestyle=":", alpha=0.7)
            ax.set_xlabel(f"{axis.capitalize()} multiplier", labelpad=10)
            ax.set_title(f"Perturb {axis}", fontsize=14, pad=10)
        axes[0].set_ylabel("Meets all constraints", labelpad=10)
        axes[-1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
        fig.suptitle("Sensitivity to profile re-calibration",
                     fontsize=18, weight="bold", x=0.02, ha="left", y=1.02)
        fig.savefig(out, dpi=200, bbox_inches="tight")
        plt.close(fig)


def render_compliance(summary_path: Path, out: Path) -> None:
    summary = pd.read_csv(summary_path).copy()
    axes_order = ("quality_compliance", "budget_compliance", "sla_compliance")
    axes_labels = ("Quality", "Budget", "SLA")
    agents = summary["agent"].tolist()
    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=(11, 5.8))
        n_agents = len(agents)
        bar_w = 0.26
        xs = np.arange(n_agents)
        metric_shades = (INK, GRAY_MED, GRAY_LIGHT)
        for i, (metric, lbl) in enumerate(zip(axes_order, axes_labels)):
            offset = (i - 1) * bar_w
            heights = summary[f"{metric}_mean"].values
            errs = summary[f"{metric}_std"].values
            colors = [
                CRIMSON if a == HEADLINE else metric_shades[i]
                for a in agents
            ]
            ax.bar(xs + offset, heights, bar_w, yerr=errs,
                   capsize=3,
                   error_kw={"elinewidth": 1.0, "ecolor": GRAY_MED, "alpha": 0.6},
                   color=colors, edgecolor="none", label=lbl)
        ax.set_xticks(xs)
        ax.set_xticklabels(
            [_label(a) for a in agents], rotation=22, ha="right", fontsize=11,
        )
        ax.set_ylabel("Compliance rate", labelpad=10)
        ax.set_ylim(0, 1.0)
        ax.axhline(0.85, color=GRAY_MED, lw=0.6, linestyle=":", alpha=0.7)
        ax.set_title("Operational compliance (mean over seeds)",
                     pad=16, fontsize=18, weight="bold", loc="left")
        ax.annotate("", xy=(0.0, 1.02), xytext=(0.15, 1.02),
                    xycoords="axes fraction",
                    arrowprops=dict(arrowstyle="-", color=GOLD, lw=2.8))
        ax.legend(loc="upper right", ncol=3)
        fig.savefig(out, dpi=200, bbox_inches="tight")
        plt.close(fig)


def render_ablations(abl_path: Path, out: Path) -> None:
    df = pd.read_csv(abl_path)
    agg = df.groupby("variant")[["meets_all", "mean_cost_usd"]].mean()
    base = agg.loc["full"]
    agg = agg.drop("full")
    delta_meets = (agg["meets_all"] - base["meets_all"]).sort_values()
    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=(9, 5))
        colors = [CRIMSON if v < -0.03 else GRAY_MED for v in delta_meets.values]
        ax.barh(range(len(delta_meets)), delta_meets.values,
                color=colors, edgecolor="none", alpha=0.95)
        ax.set_yticks(range(len(delta_meets)))
        ax.set_yticklabels(
            [v.replace("_", " ") for v in delta_meets.index], fontsize=12,
        )
        ax.axvline(0, color=INK, lw=0.8)
        ax.set_xlabel("Delta meets_all vs full baseline", labelpad=10)
        ax.set_title("Ablation deltas", pad=16, fontsize=18,
                     weight="bold", loc="left")
        ax.annotate("", xy=(0.0, 1.02), xytext=(0.15, 1.02),
                    xycoords="axes fraction",
                    arrowprops=dict(arrowstyle="-", color=GOLD, lw=2.8))
        fig.savefig(out, dpi=200, bbox_inches="tight")
        plt.close(fig)


def render_ranking_flip(pre_path: Path, post_path: Path, out: Path) -> None:
    """Slopegraph: meets_all per agent, pre- vs post-recalibration.

    lagrangian_ppo (was best) and bandit_contextual (new best) in crimson.
    Others in muted gray.
    """
    pre = pd.read_csv(pre_path).set_index("agent")["meets_all_mean"]
    post = pd.read_csv(post_path).set_index("agent")["meets_all_mean"]
    agents = sorted(pre.index.intersection(post.index), key=lambda a: -post[a])
    highlight = {"lagrangian_ppo", "bandit_contextual"}
    # ponytail: greedy vertical declump for the left/right label stacks.
    # Walk sorted-by-y, shove each label up by MIN_SEP from the previous
    # until no overlap. Chart has 8 agents in a y-range ~0 to 0.7, so
    # label-height collisions happen in two tight clusters.
    MIN_SEP = 0.045

    def _declump(series: pd.Series) -> dict[str, float]:
        # Build label-y positions bottom-up so the stack rises away from
        # each dot's actual y; preserve order matching the data y values.
        ordered = sorted(series.index, key=lambda a: series[a])
        placed: dict[str, float] = {}
        last_y = -1.0
        for agent in ordered:
            y = series[agent]
            if y - last_y < MIN_SEP:
                y = last_y + MIN_SEP
            placed[agent] = y
            last_y = y
        return placed

    pre_lbl_y = _declump(pre.reindex(agents))
    post_lbl_y = _declump(post.reindex(agents))
    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=(12, 7.5))
        x_left, x_right = 0.0, 1.0
        for agent in agents:
            y_l, y_r = pre[agent], post[agent]
            is_hi = agent in highlight
            color = CRIMSON if is_hi else GRAY_LIGHT
            lw = 2.4 if is_hi else 1.0
            alpha = 1.0 if is_hi else 0.6
            ax.plot(
                [x_left, x_right], [y_l, y_r],
                color=color, lw=lw, alpha=alpha,
                marker="o", markersize=10 if is_hi else 6,
                markerfacecolor=color, markeredgecolor=color,
                zorder=5 if is_hi else 3,
            )
            label_color = CRIMSON if is_hi else GRAY_MED
            weight = "bold" if is_hi else "normal"
            fontsize = 12 if is_hi else 10.5

            # Left label (declumped y)
            ly = pre_lbl_y[agent]
            ax.annotate(
                f"{_label(agent)}  {y_l:.3f}",
                xy=(x_left, y_l), xytext=(x_left - 0.05, ly),
                textcoords="data",
                ha="right", va="center",
                fontsize=fontsize, color=label_color, weight=weight,
            )
            # Thin connector if the label was nudged away from the dot
            if abs(ly - y_l) > MIN_SEP / 2:
                ax.plot([x_left - 0.045, x_left - 0.005],
                        [ly, y_l], color=label_color, lw=0.5, alpha=0.5,
                        zorder=1)

            # Right label (declumped y)
            ry = post_lbl_y[agent]
            ax.annotate(
                f"{y_r:.3f}  {_label(agent)}",
                xy=(x_right, y_r), xytext=(x_right + 0.05, ry),
                textcoords="data",
                ha="left", va="center",
                fontsize=fontsize, color=label_color, weight=weight,
            )
            if abs(ry - y_r) > MIN_SEP / 2:
                ax.plot([x_right + 0.005, x_right + 0.045],
                        [y_r, ry], color=label_color, lw=0.5, alpha=0.5,
                        zorder=1)

        # WAS BEST / NEW BEST tags go next to the LEFT (was best) and RIGHT
        # (new best) labels respectively, so they don't crowd the dense
        # post-recalibration cluster on the right.
        if "lagrangian_ppo" in pre.index:
            ax.annotate(
                "WAS BEST",
                (x_left - 0.05, pre_lbl_y["lagrangian_ppo"] + 0.04),
                ha="right", va="center",
                fontsize=10, color=CRIMSON, weight="bold",
            )
        if "bandit_contextual" in post.index:
            ax.annotate(
                "NEW BEST",
                (x_right + 0.05, post_lbl_y["bandit_contextual"] + 0.045),
                ha="left", va="center",
                fontsize=10, color=CRIMSON, weight="bold",
            )
        ax.set_xlim(-0.85, 2.05)
        ax.set_ylim(-0.05, max(max(pre_lbl_y.values()), max(post_lbl_y.values())) * 1.12)
        ax.set_xticks([x_left, x_right])
        ax.set_xticklabels(
            ["Pre-recalibration", "Post-recalibration"],
            fontsize=13, color=INK, weight="bold",
        )
        ax.set_ylabel("Meets all (3 constraints satisfied)", labelpad=12)
        ax.grid(False)
        for s in ("top", "right", "bottom"):
            ax.spines[s].set_visible(False)
        ax.spines["left"].set_color(INK)
        ax.tick_params(axis="x", length=0, pad=10)
        fig.savefig(out, dpi=200, bbox_inches="tight")
        plt.close(fig)


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    pre_summary = root / "results_frozen_v2_test" / "summary.csv"
    post_summary = root / "results" / "recalibrated_20261127" / "main_test" / "summary.csv"
    fig_dir = root / "results_frozen_v2_test" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    render_pareto(pre_summary, fig_dir / "pareto_quality_vs_cost_editorial.png")
    render_learning_curves(
        root / "results_frozen_v2_test" / "curves.csv",
        fig_dir / "learning_curves_editorial.png",
    )
    render_sensitivity(
        root / "results_sensitivity_v1" / "sensitivity.csv",
        root / "results_sensitivity_v1" / "sensitivity_editorial.png",
    )
    render_compliance(pre_summary, fig_dir / "compliance_editorial.png")
    render_ablations(
        root / "results_frozen_v2_test" / "ablations.csv",
        fig_dir / "ablations_editorial.png",
    )
    render_ranking_flip(
        pre_summary, post_summary,
        root / "docs" / "presentation" / "ranking_flip.png",
    )
    print("rendered 6 UMD-palette figures")


if __name__ == "__main__":
    main()
