import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from analysis.core.compare_rulesrepair_cart_dominance import DEFAULT_TOL
from analysis.rq1._common import (
    iter_front_pairs, DATASET_DISPLAY_NAMES, DATASET_COLUMN_ORDER, TABLE_ALGORITHMS, BASELINE_ALGORITHMS,
)


CATEGORIES = ["rr_only", "both", "neither", "mine_only"]
CATEGORY_LABELS = {
    "rr_only": "RulesRepair better",
    "both": "Both dominate",
    "neither": "Neither dominates",
    "mine_only": "Mine better",
}
CATEGORY_COLORS = {
    "rr_only": "#0072B2",
    "both": "#CC79A7",
    "neither": "#D9D9D9",
    "mine_only": "#D55E00",
}
CATEGORY_HATCH = {"rr_only": "", "both": "///", "neither": "", "mine_only": ""}

MINE_COLOR = "#D55E00"
RR_COLOR = "#0072B2"

GAP_METRICS = [("accuracy", "Accuracy gap"), ("simplicity", "Simplicity gap (1 - nodes / 31)"), ("similarity", "Similarity gap")]


def _set_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.6,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def _save(fig, out_dir, name):
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        path = out_dir / f"{name}.{ext}"
        fig.savefig(path, dpi=300, bbox_inches="tight")
        print(f"Saved {path}")
    plt.close(fig)


def _ordered_datasets(datasets):
    present = list(dict.fromkeys(datasets))
    return [d for d in DATASET_COLUMN_ORDER if d in present] + sorted(d for d in present if d not in DATASET_COLUMN_ORDER)


def _dataset_label(name):
    return DATASET_DISPLAY_NAMES.get(name, name)


def load_dom_cov_raw(quantitative_dir):
    paths = sorted(Path(quantitative_dir).glob("*/rq1/dominance_summary/dom_cov_raw.csv"))
    if not paths:
        raise SystemExit(f"No dom_cov_raw.csv files found under {quantitative_dir}/*/rq1/dominance_summary/.")
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    if "d_rr_i" not in df.columns:
        raise SystemExit("dom_cov_raw.csv has no d_rr_i column: rerun dominance-summary with the current code.")
    return df


def classify_trials(df):
    mine = df["d_i"] > 0
    rr = df["d_rr_i"] > 0
    category = pd.Series("neither", index=df.index)
    category[rr & ~mine] = "rr_only"
    category[mine & ~rr] = "mine_only"
    category[mine & rr] = "both"
    return df.assign(category=category)


def category_percentages(df, algorithm):
    sub = df[df["algorithm"] == algorithm]
    counts = sub.groupby(["dataset", "category"]).size().unstack(fill_value=0)
    for c in CATEGORIES:
        if c not in counts:
            counts[c] = 0
    counts = counts[CATEGORIES]
    return counts.div(counts.sum(axis=1), axis=0) * 100.0, counts.sum(axis=1)


def _draw_stacked(ax, pct, n_trials, datasets, partial):
    y = np.arange(len(datasets))
    left = np.zeros(len(datasets))
    for cat in CATEGORIES:
        vals = np.array([pct.loc[d, cat] if d in pct.index else 0.0 for d in datasets])
        ax.barh(y, vals, left=left, color=CATEGORY_COLORS[cat], hatch=CATEGORY_HATCH[cat],
                edgecolor="white", linewidth=0.5, height=0.7)
        for yi, (l, v) in enumerate(zip(left, vals)):
            if v >= 5:
                dark = cat in ("rr_only", "mine_only", "both")
                ax.text(l + v / 2, yi, f"{v:.0f}", ha="center", va="center", fontsize=7.5,
                        color="white" if dark else "black")
        left += vals
    labels = []
    for d in datasets:
        n = int(n_trials.get(d, 0))
        star = "*" if d in partial else ""
        labels.append(f"{_dataset_label(d)}{star}\n(n={n})")
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of trials (%)")


def figure_overview(df, out_dir, partial):
    datasets = _ordered_datasets(df["dataset"])
    pct, n_trials = category_percentages(df, "All")
    fig, ax = plt.subplots(figsize=(6.4, 0.55 * len(datasets) + 1.4))
    _draw_stacked(ax, pct, n_trials, datasets, partial)
    handles = [Patch(facecolor=CATEGORY_COLORS[c], hatch=CATEGORY_HATCH[c], edgecolor="white", label=CATEGORY_LABELS[c])
               for c in CATEGORIES]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=4, frameon=False, fontsize=8,
              handlelength=1.2, columnspacing=1.0)
    _save(fig, out_dir, "rq1_overview_all")

    algorithms = ["CART", "C4.5", "REPTree"]
    fig, axes = plt.subplots(1, len(algorithms), figsize=(11, 0.55 * len(datasets) + 1.4), sharey=True)
    for ax, algo in zip(axes, algorithms):
        pct, n_trials = category_percentages(df, algo)
        _draw_stacked(ax, pct, n_trials, datasets, partial)
        ax.set_title(algo, fontsize=10)
        if ax is not axes[0]:
            ax.set_ylabel("")
    handles = [Patch(facecolor=CATEGORY_COLORS[c], hatch=CATEGORY_HATCH[c], edgecolor="white", label=CATEGORY_LABELS[c])
               for c in CATEGORIES]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    _save(fig, out_dir, "rq1_overview_by_algorithm")


def load_gaps(quantitative_dir):
    mine_paths = sorted(Path(quantitative_dir).glob("*/rq1/dominance_advantage/dominance_advantage_by_dataset.csv"))
    rr_paths = sorted(Path(quantitative_dir).glob("*/rq1/dominance_advantage/rr_dominance_advantage_by_dataset.csv"))
    if not mine_paths or not rr_paths:
        raise SystemExit("Missing dominance_advantage_by_dataset.csv / rr_dominance_advantage_by_dataset.csv files: "
                         "rerun dominance-advantage with the current code.")
    mine = pd.concat([d for d in (pd.read_csv(p) for p in mine_paths) if not d.empty], ignore_index=True)
    rr = pd.concat([d for d in (pd.read_csv(p) for p in rr_paths) if not d.empty], ignore_index=True)
    return mine, rr


def figure_gaps(mine, rr, out_dir, partial, algorithm="All"):
    datasets = _ordered_datasets(list(mine["dataset"]) + list(rr["dataset"]))
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 0.5 * len(datasets) + 1.6), sharey=True)
    y = np.arange(len(datasets))
    for ax, (metric, title) in zip(axes, GAP_METRICS):
        for table, sign, color, shift in ((mine, -1.0, MINE_COLOR, -0.13), (rr, 1.0, RR_COLOR, 0.13)):
            sub = table[table["algorithm"] == algorithm].set_index("dataset")
            xs, lo, hi, ys = [], [], [], []
            for yi, d in enumerate(datasets):
                if d not in sub.index or pd.isna(sub.loc[d, f"median_delta_{metric}"]):
                    continue
                med = sub.loc[d, f"median_delta_{metric}"]
                q1 = sub.loc[d, f"q1_delta_{metric}"]
                q3 = sub.loc[d, f"q3_delta_{metric}"]
                xs.append(sign * med)
                lo.append(sign * (q3 if sign < 0 else q1))
                hi.append(sign * (q1 if sign < 0 else q3))
                ys.append(yi + shift)
            if xs:
                xs, lo, hi = np.array(xs), np.array(lo), np.array(hi)
                ax.errorbar(xs, ys, xerr=[xs - lo, hi - xs], fmt="o", color=color, ecolor=color, elinewidth=1.2,
                            capsize=2.5, markersize=4.5)
        ax.axvline(0, color="black", linewidth=0.6)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Median gap and quartiles\n\u2190 Mine | RulesRepair \u2192")
        ax.grid(axis="x", color="#EEEEEE", linewidth=0.6)
        ax.set_axisbelow(True)
        ticks = ax.get_xticks()
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{abs(t):.2f}".rstrip("0").rstrip(".") if t != 0 else "0" for t in ticks])
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([f"{_dataset_label(d)}{'*' if d in partial else ''}" for d in datasets])
    axes[0].invert_yaxis()
    handles = [
        Line2D([0], [0], marker="o", color=MINE_COLOR, linestyle="-", label="Mine dominates RulesRepair (leftwards)"),
        Line2D([0], [0], marker="o", color=RR_COLOR, linestyle="-", label="RulesRepair dominates Mine (rightwards)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    _save(fig, out_dir, "rq1_gaps")


def _pick_example_trials(dom, dataset, algorithm):
    sub = dom[(dom["dataset"] == dataset) & (dom["algorithm"] == algorithm)].sort_values(
        ["seed", "decision_point", "trial_id"]).reset_index(drop=True)
    picks = {}
    for cat, metric in (("rr_only", "d_rr_i"), ("neither", None), ("mine_only", "d_i")):
        pool = sub[sub["category"] == cat]
        if pool.empty:
            picks[cat] = None
            continue
        if metric is None:
            picks[cat] = pool.iloc[len(pool) // 2]
        else:
            med = pool[metric].median()
            picks[cat] = pool.iloc[(pool[metric] - med).abs().argmin()]
    return picks


def _example_pair(experiments_dir, dataset, row, algorithm):
    path = Path(experiments_dir) / dataset / "repair" / f"seed_{row['seed']}" / row["decision_point"] / "mutated" / "baseline_sweep.csv"
    if not path.exists():
        return None
    for pair in iter_front_pairs([str(path)], BASELINE_ALGORITHMS, DEFAULT_TOL):
        if pair["trial_id"] == row["trial_id"] and pair["algorithm"] == algorithm:
            return pair
    return None


def figure_examples(dom, experiments_dir, dataset, algorithm, out_dir):
    picks = _pick_example_trials(dom, dataset, algorithm)
    if all(v is None for v in picks.values()):
        print(f"No trials found for dataset={dataset}, algorithm={algorithm}: skipping examples.")
        return
    panels = [("rr_only", "RulesRepair better"), ("neither", "Neither dominates"), ("mine_only", "Mine better")]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.5), sharex=False)
    cmap = plt.get_cmap("viridis")
    mappable = None
    drawn = 0
    for ax, (cat, title) in zip(axes, panels):
        ax.set_title(title, fontsize=10)
        row = picks[cat]
        pair = _example_pair(experiments_dir, dataset, row, algorithm) if row is not None else None
        if pair is None:
            ax.text(0.5, 0.5, "No such trial" if row is None else "Data not available", ha="center", va="center",
                    transform=ax.transAxes, color="#777777")
            ax.set_xticks([])
            ax.set_yticks([])
            continue
        drawn += 1
        rr, mine = pair["rr_front"], pair["mine_front"]
        ax.scatter(rr[:, 0], rr[:, 1], c=rr[:, 2], cmap=cmap, vmin=0, vmax=1, s=26, marker="o", edgecolors="none",
                   alpha=0.9, zorder=2)
        sc = ax.scatter(mine[:, 0], mine[:, 1], c=mine[:, 2], cmap=cmap, vmin=0, vmax=1, s=50, marker="D",
                        edgecolors="black", linewidths=0.8, zorder=3)
        mappable = sc
        ax.invert_yaxis()
        ax.set_xlabel("Accuracy (test)")
        if ax is axes[0]:
            ax.set_ylabel("Total nodes (fewer is better)")
        ax.grid(color="#EEEEEE", linewidth=0.6)
        ax.set_axisbelow(True)
        note = f"{row['decision_point']}, seed {row['seed']}"
        ax.text(0.02, 0.02, note, transform=ax.transAxes, fontsize=7, color="#555555", va="bottom")
    if drawn == 0:
        print("No example could be drawn (baseline_sweep.csv / results.csv not found): "
              "run this on the machine that has the experiments/ folder.")
        plt.close(fig)
        return
    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#888888", markersize=6, label="RulesRepair front"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor="#888888", markeredgecolor="black", markersize=7,
               label="Mine front"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=8, bbox_to_anchor=(0.45, -0.05))
    fig.tight_layout(rect=(0, 0.04, 0.9, 1))
    if mappable is not None:
        cax = fig.add_axes([0.92, 0.2, 0.015, 0.6])
        cb = fig.colorbar(mappable, cax=cax)
        cb.set_label("Similarity to the normative tree (Jaccard)", fontsize=8)
    _save(fig, out_dir, f"rq1_examples_{dataset}")


def main_figures(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quantitative-dir", default="evaluation/quantitative")
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--figures", default="overview,gaps,examples",
                        help="Comma-separated subset of: overview, gaps, examples.")
    parser.add_argument("--partial", default="hospital_billing",
                        help="Comma-separated datasets marked with * because their runs are incomplete (empty for none).")
    parser.add_argument("--experiments-dir", default="experiments")
    parser.add_argument("--example-dataset", default="sepsis")
    parser.add_argument("--example-algorithm", default="All", choices=[a["display"] for a in TABLE_ALGORITHMS])
    args = parser.parse_args(argv)

    quantitative_dir = Path(args.quantitative_dir)
    out_dir = Path(args.out_dir) if args.out_dir else quantitative_dir / "rq1" / "figures"
    wanted = {f.strip() for f in args.figures.split(",") if f.strip()}
    partial = {d.strip() for d in args.partial.split(",") if d.strip()}
    _set_style()

    if wanted & {"overview", "examples"}:
        dom = classify_trials(load_dom_cov_raw(quantitative_dir))
    if "overview" in wanted:
        figure_overview(dom, out_dir, partial)
    if "gaps" in wanted:
        mine, rr = load_gaps(quantitative_dir)
        figure_gaps(mine, rr, out_dir, partial)
    if "examples" in wanted:
        figure_examples(dom, args.experiments_dir, args.example_dataset, args.example_algorithm, out_dir)


if __name__ == "__main__":
    main_figures()
