import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analysis.rq1.figures import load_dom_cov_raw, classify_trials, _ordered_datasets, _dataset_label

ORDER = ["rr_only", "both", "mine_only", "mine_in_rr", "rr_in_mine", "neither", "equal"]
LABELS = {
    "rr_only": "Only RulesRepair dominates",
    "both": "Both dominate",
    "mine_only": "Only Mine dominates",
    "mine_in_rr": "Mine front \u2282 RulesRepair front",
    "rr_in_mine": "RulesRepair front \u2282 Mine front",
    "neither": "Neither dominates (other)",
    "equal": "Identical fronts",
}
COLORS = {"rr_only": "#4C9F70", "both": "#F2C14E", "mine_only": "#D1495B", "mine_in_rr": "#9ECAE1", "rr_in_mine": "#FDAE6B", "neither": "#D9D9D9", "equal": "#7F7F7F"}


def split_equal(df):
    needed = ["fronts_identical", "n_mine_in_rr", "n_rr_in_mine"]
    if any(c not in df.columns for c in needed):
        raise SystemExit("dom_cov_raw.csv is missing " + ", ".join(needed) + ": rerun dominance-summary with the current code.")
    category = df["category"].copy()
    neither = category == "neither"
    identical = df["fronts_identical"].astype(bool)
    mine_in_rr = df["n_mine_in_rr"] == df["mine_front_size"]
    rr_in_mine = df["n_rr_in_mine"] == df["front_size"]
    category[neither & identical] = "equal"
    category[neither & ~identical & mine_in_rr] = "mine_in_rr"
    category[neither & ~identical & ~mine_in_rr & rr_in_mine] = "rr_in_mine"
    return df.assign(category=category)


def percentages(df, algorithm):
    sub = df[df["algorithm"] == algorithm]
    counts = sub.groupby(["dataset", "category"]).size().unstack(fill_value=0)
    for c in ORDER:
        if c not in counts:
            counts[c] = 0
    counts = counts[ORDER]
    return counts.div(counts.sum(axis=1), axis=0) * 100.0


def draw(ax, pct, datasets, partial, show_names=True):
    y = np.arange(len(datasets))
    left = np.zeros(len(datasets))
    for cat in ORDER:
        vals = np.array([pct.loc[d, cat] if d in pct.index else 0.0 for d in datasets])
        ax.barh(y, vals, left=left, color=COLORS[cat], label=LABELS[cat], height=0.65)
        for yi, (l, v) in enumerate(zip(left, vals)):
            if v >= 3:
                ax.text(l + v / 2, yi, f"{v:.0f}%", ha="center", va="center", fontsize=9)
        left += vals
    ax.set_yticks(y)
    ax.set_yticklabels([_dataset_label(d) + ("*" if d in partial else "") for d in datasets] if show_names else [], fontsize=10)
    ax.set_ylim(len(datasets) - 0.5, -0.5)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Trials (%)")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def save(fig, out, name):
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png",):
        p = out / f"{name}.{ext}"
        fig.savefig(p, dpi=300, bbox_inches="tight")
        print(f"Saved {p}")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quantitative-dir", default="evaluation/quantitative")
    ap.add_argument("--out-dir", default="evaluation/quantitative/rq1/figures")
    ap.add_argument("--partial", nargs="*", default=[])
    args = ap.parse_args()

    df = split_equal(classify_trials(load_dom_cov_raw(args.quantitative_dir)))
    datasets = _ordered_datasets(df["dataset"])
    out = Path(args.out_dir)

    for alg, name in [("All", "dominance_all"), ("CART", "dominance_cart"), ("C4.5", "dominance_c45"), ("REPTree", "dominance_reptree")]:
        pct = percentages(df, alg)
        fig, ax = plt.subplots(figsize=(9, 0.6 * len(datasets) + 1.5))
        draw(ax, pct, datasets, args.partial)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=False, fontsize=10)
        save(fig, out, name)


if __name__ == "__main__":
    main()
