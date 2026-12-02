import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from analysis.rq1.figures import load_dom_cov_raw, _ordered_datasets, _dataset_label

RR_COLOR = "#2E75B6"
MINE_COLOR = "#E39B3B"
SAME_COLOR = "#BDBDBD"
BEATEN_COLOR = "#6E6E6E"
ALGORITHMS = [("All", "coverage_all"), ("CART", "coverage_cart"), ("C4.5", "coverage_c45"), ("REPTree", "coverage_reptree")]
NEEDED = ["n_mine_in_rr", "n_rr_in_mine", "n_mine_dominated", "n_dominated", "mine_front_size", "front_size"]


def trial_shares(sub):
    rows = {}
    for key, total_col, same_col, beaten_col in (("mine", "mine_front_size", "n_mine_in_rr", "n_mine_dominated"),
                                                  ("rr", "front_size", "n_rr_in_mine", "n_dominated")):
        total = sub[total_col]
        same = sub[same_col]
        beaten = sub[beaten_col]
        notshared = total - same
        unique = notshared - beaten
        frame = pd.DataFrame({
            "dataset": sub["dataset"],
            f"{key}_same": 100.0 * same / total,
            f"{key}_notshared": 100.0 * notshared / total,
            f"{key}_beaten": 100.0 * beaten / notshared.where(notshared > 0),
            f"{key}_unique": 100.0 * unique / notshared.where(notshared > 0),
        })
        rows[key] = frame
    out = pd.concat([rows["mine"], rows["rr"].drop(columns="dataset")], axis=1)
    return out.groupby("dataset").mean()


def _bar(ax, y, parts, colors, edge=None):
    left = np.zeros(len(y))
    for vals, color in zip(parts, colors):
        ax.barh(y, vals, left=left, color=color, height=0.62, edgecolor=edge or color, linewidth=0.8)
        for yi, (l, v) in enumerate(zip(left, vals)):
            if v >= 5:
                dark = color in (BEATEN_COLOR, RR_COLOR, MINE_COLOR)
                ax.text(l + v / 2, yi, f"{v:.0f}%", ha="center", va="center", fontsize=10, color="white" if dark else "black")
        left += vals


def draw(fig_axes, counts, datasets, partial):
    y = np.arange(len(datasets))
    for col, (key, own, title, other) in enumerate((
        ("mine", MINE_COLOR, "Mine's solutions", "RulesRepair"),
        ("rr", RR_COLOR, "RulesRepair's solutions", "Mine"),
    )):
        same = np.array([counts.loc[d, f"{key}_same"] for d in datasets], dtype=float)
        notshared = np.array([counts.loc[d, f"{key}_notshared"] for d in datasets], dtype=float)
        b = np.array([counts.loc[d, f"{key}_beaten"] for d in datasets], dtype=float)
        u = np.array([counts.loc[d, f"{key}_unique"] for d in datasets], dtype=float)

        ax = fig_axes[0][col]
        _bar(ax, y, [same, notshared], [SAME_COLOR, "white"], edge=SAME_COLOR)
        ax.set_title(f"{title}\n1. How many are shared with {other}?", fontsize=11)
        ax.legend(handles=[Patch(facecolor=SAME_COLOR, label=f"Identical to a solution of {other}"),
                           Patch(facecolor="white", edgecolor=SAME_COLOR, label="Not shared")],
                  loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=False, fontsize=9)

        ax = fig_axes[1][col]
        _bar(ax, y, [b, u], [BEATEN_COLOR, own])
        ax.set_title(f"2. Of the solutions not shared, who is better?", fontsize=11)
        ax.legend(handles=[Patch(facecolor=BEATEN_COLOR, label=f"Beaten by a solution of {other}"),
                           Patch(facecolor=own, label=f"Only found by {title.split(chr(39))[0]}")],
                  loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=False, fontsize=9)

    for row in fig_axes:
        for col, ax in enumerate(row):
            ax.set_yticks(y)
            ax.set_yticklabels([_dataset_label(d) + ("*" if d in partial else "") for d in datasets], fontsize=11)
            if col == 1:
                ax.tick_params(labelleft=False)
            ax.set_ylim(len(datasets) - 0.5, -0.5)
            ax.set_xlim(0, 100)
            ax.set_xlabel("% of solutions")
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quantitative-dir", default="evaluation/quantitative")
    ap.add_argument("--out-dir", default="evaluation/quantitative/rq1/figures")
    ap.add_argument("--partial", nargs="*", default=[])
    args = ap.parse_args()

    df = load_dom_cov_raw(args.quantitative_dir)
    if any(c not in df.columns for c in NEEDED):
        raise SystemExit("dom_cov_raw.csv is missing " + ", ".join(NEEDED) + ": rerun dominance-summary with the current code.")
    datasets = _ordered_datasets(df["dataset"])
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    for alg, name in ALGORITHMS:
        counts = trial_shares(df[df["algorithm"] == alg])
        fig, axes = plt.subplots(2, 2, figsize=(14, 2 * (0.7 * len(datasets) + 2.2)), sharey=True)
        draw(axes, counts, datasets, args.partial)
        fig.tight_layout(h_pad=3.0)
        path = out / f"{name}.png"
        fig.savefig(path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
