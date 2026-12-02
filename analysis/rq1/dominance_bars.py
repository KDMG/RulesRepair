import argparse
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis.rq1.figures import load_dom_cov_raw, _ordered_datasets, _dataset_label

ORDER = ["rr_covers_mine", "complementary", "identical", "mine_covers_rr"]
LABELS = {
    "rr_covers_mine": "RulesRepair covers Mine",
    "complementary": "Complementary",
    "mine_covers_rr": "Mine covers RulesRepair",
    "identical": "Identical fronts",
}
COLORS = {"rr_covers_mine": "#4C9F70", "complementary": "#F2C14E", "mine_covers_rr": "#D1495B", "identical": "#BFBFBF"}
NEEDED = ["n_mine_in_rr", "n_mine_dominated", "mine_front_size", "n_rr_in_mine", "n_dominated", "front_size"]


def classify_adds(df):
    if any(c not in df.columns for c in NEEDED):
        raise SystemExit("dom_cov_raw.csv is missing " + ", ".join(NEEDED) + ": rerun dominance-summary with the current code.")
    mine_adds = (df["mine_front_size"] - df["n_mine_in_rr"] - df["n_mine_dominated"]) > 0
    rr_adds = (df["front_size"] - df["n_rr_in_mine"] - df["n_dominated"]) > 0
    category = pd.Series("identical", index=df.index)
    category[rr_adds & ~mine_adds] = "rr_covers_mine"
    category[mine_adds & rr_adds] = "complementary"
    category[mine_adds & ~rr_adds] = "mine_covers_rr"
    return df.assign(category=category)


def percentages(df, algorithm):
    sub = df[df["algorithm"] == algorithm]
    counts = sub.groupby(["dataset", "category"]).size().unstack(fill_value=0)
    for c in ORDER:
        if c not in counts:
            counts[c] = 0
    counts = counts[ORDER]
    return counts.div(counts.sum(axis=1), axis=0) * 100.0


def draw(ax, pct, datasets, partial):
    x = np.arange(len(datasets))
    width = 0.55
    bottom = np.zeros(len(datasets))
    small_labels = [[] for _ in datasets]
    for cat in ORDER:
        vals = np.array([pct.loc[d, cat] if d in pct.index else 0.0 for d in datasets])
        ax.bar(x, vals, bottom=bottom, color=COLORS[cat], label=LABELS[cat], width=width)
        for xi, (b, v) in enumerate(zip(bottom, vals)):
            if v >= 2.5:
                ax.text(xi, b + v / 2, f"{v:.0f}%", ha="center", va="center", fontsize=11,
                        color="white" if cat == "rr_covers_mine" else "black")
            elif v >= 0.05:
                small_labels[xi].append((cat, b + v / 2, v))
        bottom += vals
    for xi, items in enumerate(small_labels):
        for k, (cat, ymid, v) in enumerate(items):
            ax.annotate(f"{v:.1f}%", xy=(xi + width / 2, ymid), xytext=(xi + width / 2 + 0.18, ymid - 7 * k + (5 if cat == "mine_covers_rr" else 0)),
                        fontsize=10, ha="left", va="center", color=COLORS[cat] if cat != "identical" else "#555555",
                        fontweight="bold", arrowprops=dict(arrowstyle="-", color=COLORS[cat] if cat != "identical" else "#555555", lw=1))
    ax.set_xticks(x)
    ax.set_xticklabels([textwrap.fill(_dataset_label(d) + ("*" if d in partial else ""), 14) for d in datasets], fontsize=11)
    ax.set_ylim(0, 106)
    ax.set_yticks(range(0, 101, 20))
    ax.set_xlim(-0.6, len(datasets) - 0.1)
    ax.set_ylabel("Trials (%)")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quantitative-dir", default="evaluation/quantitative")
    ap.add_argument("--out-dir", default="evaluation/quantitative/rq1/figures")
    ap.add_argument("--partial", nargs="*", default=[])
    args = ap.parse_args()

    df = classify_adds(load_dom_cov_raw(args.quantitative_dir))
    datasets = _ordered_datasets(df["dataset"])
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    for alg, name in [("All", "dominance_all"), ("CART", "dominance_cart"), ("C4.5", "dominance_c45"), ("REPTree", "dominance_reptree")]:
        fig, ax = plt.subplots(figsize=(1.7 * len(datasets) + 1.5, 6))
        draw(ax, percentages(df, alg), datasets, args.partial)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=4, frameon=False, fontsize=10)
        path = out / f"{name}.png"
        fig.savefig(path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
