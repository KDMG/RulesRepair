import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.core.compare_rulesrepair_cart_dominance import DEFAULT_TOL
from analysis.rq1._common import DATASET_DISPLAY_NAMES
from analysis.rq1.figures import load_dom_cov_raw, _ordered_datasets
from analysis.rq1.dominance_bars import classify_adds

KEYS = ["dataset", "seed", "decision_point", "trial_id", "algorithm"]
METRICS = [("acc_test", "accuracy", 1), ("total_nodes", "nodes", -1), ("jaccard", "similarity", 1)]


def load_fronts(quantitative_dir):
    paths = sorted(Path(quantitative_dir).glob("*/rq1/dominance_summary/fronts.csv"))
    if not paths:
        raise SystemExit(f"No fronts.csv files found under {quantitative_dir}/*/rq1/dominance_summary/.")
    return pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)


def front_extremes(fronts):
    grouped = fronts.groupby(KEYS + ["approach"]).agg(
        acc_test=("acc_test", "max"), total_nodes=("total_nodes", "min"), jaccard=("jaccard", "max"),
    ).reset_index()
    wide = grouped.pivot(index=KEYS, columns="approach", values=["acc_test", "total_nodes", "jaccard"])
    wide.columns = [f"{m}_{a}" for m, a in wide.columns]
    return wide.reset_index()


def summarize(extremes, tol):
    rows = []
    for dataset, group in extremes.groupby("dataset"):
        row = {"dataset": dataset, "n_trials": len(group)}
        for col, name, sign in METRICS:
            delta = sign * (group[f"{col}_RulesRepair"] - group[f"{col}_Mine"])
            row[f"{name}_rr_better_pct"] = float((delta > tol).mean() * 100.0)
            row[f"{name}_tie_pct"] = float((delta.abs() <= tol).mean() * 100.0)
            row[f"{name}_mine_better_pct"] = float((delta < -tol).mean() * 100.0)
            row[f"{name}_median_delta"] = float(delta.median())
        rows.append(row)
    out = pd.DataFrame(rows)
    order = _ordered_datasets(out["dataset"])
    out["dataset"] = pd.Categorical(out["dataset"], categories=order, ordered=True)
    return out.sort_values("dataset").reset_index(drop=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--quantitative-dir", default="evaluation/quantitative")
    ap.add_argument("--out-dir", default="evaluation/quantitative/rq1/front_extremes")
    ap.add_argument("--algorithm", default="All")
    ap.add_argument("--category", default="complementary",
                    help="rr_covers_mine, complementary, mine_covers_rr or identical")
    ap.add_argument("--tol", type=float, default=DEFAULT_TOL)
    args = ap.parse_args(argv)

    dom = classify_adds(load_dom_cov_raw(args.quantitative_dir))
    dom = dom[(dom["algorithm"] == args.algorithm) & (dom["category"] == args.category)]
    extremes = front_extremes(load_fronts(args.quantitative_dir))
    extremes = extremes.merge(dom[KEYS], on=KEYS, how="inner")
    if extremes.empty:
        raise SystemExit("No trials for this algorithm/category.")

    table = summarize(extremes, args.tol)
    table["dataset"] = table["dataset"].astype(str).map(lambda d: DATASET_DISPLAY_NAMES.get(d, d))
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"front_extremes_{args.algorithm}_{args.category}.csv"
    table.to_csv(path, index=False)
    print(table.round(3).to_string(index=False))
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
