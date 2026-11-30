import re
from pathlib import Path
import glob as glob_module

import numpy as np
import pandas as pd

from analysis.core.compare_rulesrepair_cart_dominance import DEFAULT_TOL, _dominates
from keep_remine_prune.param_grid import GROW_CONFIGS


_DATASET_RE = re.compile(r"experiments[/\\]([^/\\]+)[/\\]repair[/\\]")

_SEED_RE = re.compile(r"seed_([^/\\]+)[/\\]")


def _quartile_row(vals, label):
    vals = pd.Series(vals).dropna()
    n = len(vals)
    if n == 0:
        return {
            "group": label, "n_trials": 0,
            "median": float("nan"), "q1": float("nan"), "q3": float("nan"),
            "iqr": float("nan"), "mean": float("nan"),
        }
    q1, med, q3 = vals.quantile([0.25, 0.5, 0.75])
    return {
        "group": label, "n_trials": n,
        "median": float(med), "q1": float(q1), "q3": float(q3),
        "iqr": float(q3 - q1), "mean": float(vals.mean()),
    }


def _load_merge_csvs(csv_paths, required_columns, missing_column_hint, empty_message):
    frames = []
    for raw_path in csv_paths:
        p = Path(raw_path)
        if not p.exists():
            print(f"  {p}: file not found")
            continue
        df = pd.read_csv(p)
        missing = [c for c in required_columns if c not in df.columns]
        if missing:
            raise SystemExit(f"{p}: missing column(s) {missing} -- {missing_column_hint}")
        frames.append(df)
    if not frames:
        raise SystemExit(empty_message)
    return pd.concat(frames, ignore_index=True)


def infer_dataset(csv_path):
    m = _DATASET_RE.search(str(csv_path))
    if m:
        return m.group(1)
    return None


def infer_seed(csv_path):
    m = _SEED_RE.search(str(csv_path))
    return m.group(1) if m else None


def _expand_and_label_paths(csv_paths, quiet=False):
    expanded_paths = []
    for raw_path in csv_paths:
        matches = sorted(glob_module.glob(str(raw_path)))
        if matches:
            expanded_paths.extend(matches)
        else:
            expanded_paths.append(raw_path)

    n_unmatched = 0
    for raw_path in expanded_paths:
        path = Path(raw_path)
        if not path.exists():
            if not quiet:
                print(f"  {path}: file not found")
            continue
        dataset = infer_dataset(path)
        seed = infer_seed(path)
        try:
            decision_point = path.parents[2].name
        except IndexError:
            decision_point = path.parent.name
        if dataset is None:
            n_unmatched += 1
            if not quiet:
                print(f"  Warning: could not infer dataset from path, leaving as 'unknown': {path}")
            dataset = "unknown"
        yield path, dataset, seed, decision_point

    if n_unmatched and not quiet:
        print(f"\n{n_unmatched} file(s) had an unexpected path, kept under dataset='unknown'.\n")


OPERATOR_ORDER = [
    "prune", "change_label", "branch_swap",
    "change_threshold", "change_feature",
    "regrow_leaf", "regrow_internal",
]


OPERATOR_DISPLAY_NAMES = {
    "prune": "Prune",
    "change_label": "Change label",
    "branch_swap": "Branch swap",
    "change_threshold": "Change threshold",
    "change_feature": "Change feature",
    "regrow_leaf": "Regrow leaf",
    "regrow_internal": "Regrow internal",
}


DATASET_DISPLAY_NAMES = {
    "sepsis": "Sepsis",
    "road_traffic": "Road Traffic Fine",
    "production": "Production",
    "prepaid_travel_costs": "Prepaid Travel Costs",
    "hospital_billing": "Hospital Billing",
    "international_declarations": "International Declarations",
}


def _dataset_display(name):
    return DATASET_DISPLAY_NAMES.get(name, str(name).replace("_", " ").title())


DATASET_COLUMN_ORDER = [
    "sepsis", "production", "hospital_billing", "road_traffic",
    "prepaid_travel_costs", "international_declarations",
]


BASELINE_ALGORITHMS = [
    {"key": "cart", "display": "CART",
     "mining_algorithm": "cart",
     "acc_col": "acc_cart_test", "nodes_col": "cart_total_nodes", "jaccard_col": "sim_old_cart_jaccard"},
    {"key": "c45", "display": "C4.5",
     "mining_algorithm": "j48",
     "acc_col": "acc_j48_test", "nodes_col": "j48_total_nodes", "jaccard_col": "sim_old_j48_jaccard"},
    {"key": "reptree", "display": "REPTree",
     "mining_algorithm": "reptree",
     "acc_col": "acc_reptree_test", "nodes_col": "reptree_total_nodes", "jaccard_col": "sim_old_reptree_jaccard"},
]


COMBINED_ALGORITHM = {"key": "all", "display": "All", "mining_algorithm": None}

TABLE_ALGORITHMS = BASELINE_ALGORITHMS + [COMBINED_ALGORITHM]


DOM_COV_RAW_COLUMNS = [
    "dataset", "seed", "decision_point", "trial_id", "operator", "algorithm",
    "front_size", "n_dominated", "d_i",
]


def load_dom_cov_raw(csv_paths):
    return _load_merge_csvs(
        csv_paths, DOM_COV_RAW_COLUMNS,
        missing_column_hint="is this really a --dom-cov-raw-out file from a previous run of this script?",
        empty_message="No usable --dom-cov-raw-out CSV files found among the given paths.",
    )


SWEEP_OBJECTIVES = ["acc_test", "total_nodes", "sim_old_jaccard"]

RULESREPAIR_OBJECTIVES = ["acc_new_test", "total_nodes", "sim_old_new_jaccard"]


def _pareto_points(points, tol=DEFAULT_TOL):
    unique = np.unique(np.round(np.asarray(points, dtype=float), 9), axis=0)
    acc, nodes, jac = unique[:, 0], unique[:, 1], unique[:, 2]
    keep = []
    for i, p in enumerate(unique):
        weakly_better = (acc >= p[0] - tol) & (nodes <= p[1] + tol) & (jac >= p[2] - tol)
        strictly_better = (acc > p[0] + tol) | (nodes < p[1] - tol) | (jac > p[2] + tol)
        if not np.any(weakly_better & strictly_better):
            keep.append(p)
    return np.array(keep)


def _count_dominated(dominators, targets, tol=DEFAULT_TOL):
    dominators = np.asarray(dominators, dtype=float)
    acc, nodes, jac = dominators[:, 0], dominators[:, 1], dominators[:, 2]
    count = 0
    for t in targets:
        weakly_better = (acc >= t[0] - tol) & (nodes <= t[1] + tol) & (jac >= t[2] - tol)
        strictly_better = (acc > t[0] + tol) | (nodes < t[1] - tol) | (jac > t[2] + tol)
        if np.any(weakly_better & strictly_better):
            count += 1
    return count


def _fronts_identical(front_a, front_b, tol=DEFAULT_TOL):
    a = np.asarray(front_a, dtype=float)
    b = np.asarray(front_b, dtype=float)
    if len(a) != len(b):
        return False
    close = np.all(np.abs(a[:, None, :] - b[None, :, :]) <= tol, axis=2)
    return bool(close.any(axis=1).all() and close.any(axis=0).all())


def _count_matched(front_a, front_b, tol=DEFAULT_TOL):
    a = np.asarray(front_a, dtype=float)
    b = np.asarray(front_b, dtype=float)
    close = np.all(np.abs(a[:, None, :] - b[None, :, :]) <= tol, axis=2)
    return int(close.any(axis=1).sum())


def _expected_config_names(mining_algorithm):
    return [c["name"] for c in GROW_CONFIGS if c["algorithm"] == mining_algorithm]


def _front_pairs_from(results, mine_all, label, dataset, seed, decision_point, tol):
    operators = results.groupby("trial_id")["operator"].first() if "operator" in results.columns else None
    for trial_id, rr_group in results.groupby("trial_id"):
        mine_group = mine_all[mine_all["trial_id"] == trial_id]
        if mine_group.empty:
            continue
        yield {
            "dataset": dataset, "seed": seed, "decision_point": decision_point,
            "trial_id": trial_id,
            "operator": operators[trial_id] if operators is not None else None,
            "algorithm": label,
            "rr_front": _pareto_points(rr_group[RULESREPAIR_OBJECTIVES].to_numpy(), tol),
            "mine_front": _pareto_points(mine_group[SWEEP_OBJECTIVES].to_numpy(), tol),
        }


def iter_front_pairs(csv_paths, algorithms=BASELINE_ALGORITHMS, tol=DEFAULT_TOL, combined=True):
    warned = set()
    for path, dataset, seed, _ in _expand_and_label_paths(csv_paths, quiet=True):
        decision_point = path.parents[1].name
        sweep = pd.read_csv(path)
        missing = [c for c in ["trial_id", "algorithm"] + SWEEP_OBJECTIVES if c not in sweep.columns]
        if missing:
            raise SystemExit(f"{path}: missing column(s) {missing} -- expected a baseline_sweep.csv file.")
        configs_dir = path.parent / "configs"

        results_by_algo = {}
        for algo in algorithms:
            mining_algorithm = algo["mining_algorithm"]
            config_names = _expected_config_names(mining_algorithm)
            absent = [n for n in config_names if not (configs_dir / n / "results.csv").exists()]
            if absent:
                if (str(path), mining_algorithm) not in warned:
                    print(f"  Warning: {path.parent}: missing RulesRepair results for {absent}, "
                          f"skipping {algo['display']}.")
                    warned.add((str(path), mining_algorithm))
                continue
            results = pd.concat(
                [pd.read_csv(configs_dir / name / "results.csv") for name in config_names], ignore_index=True
            )
            missing = [c for c in ["trial_id"] + RULESREPAIR_OBJECTIVES if c not in results.columns]
            if missing:
                raise SystemExit(f"{configs_dir}: missing column(s) {missing} in results.csv.")
            results_by_algo[algo["display"]] = results

            mine_all = sweep[sweep["algorithm"] == mining_algorithm]
            yield from _front_pairs_from(results, mine_all, algo["display"], dataset, seed, decision_point, tol)

        if combined and algorithms and len(results_by_algo) == len(algorithms):
            all_results = pd.concat(list(results_by_algo.values()), ignore_index=True)
            mine_all = sweep[sweep["algorithm"].isin([a["mining_algorithm"] for a in algorithms])]
            yield from _front_pairs_from(
                all_results, mine_all, COMBINED_ALGORITHM["display"], dataset, seed, decision_point, tol
            )


FRONT_COLUMNS = ["dataset", "seed", "decision_point", "trial_id", "operator", "algorithm", "approach",
                 "acc_test", "total_nodes", "jaccard"]


def _front_rows(pair):
    base = (pair["dataset"], pair["seed"], pair["decision_point"], pair["trial_id"], pair["operator"], pair["algorithm"])
    for approach, front in (("RulesRepair", pair["rr_front"]), ("Mine", pair["mine_front"])):
        for acc, nodes, jac in front:
            yield (*base, approach, float(acc), float(nodes), float(jac))


def collect_multi_algorithm_dominance(csv_paths, algorithms=BASELINE_ALGORITHMS, tol=DEFAULT_TOL, fronts_out=None):
    rows = []
    for pair in iter_front_pairs(csv_paths, algorithms, tol):
        if fronts_out is not None:
            fronts_out.extend(_front_rows(pair))
        rr_front, mine_front = pair["rr_front"], pair["mine_front"]
        n_dominated = _count_dominated(mine_front, rr_front, tol)
        n_mine_dominated = _count_dominated(rr_front, mine_front, tol)
        rows.append({
            "dataset": pair["dataset"], "seed": pair["seed"], "decision_point": pair["decision_point"],
            "trial_id": pair["trial_id"], "operator": pair["operator"], "algorithm": pair["algorithm"],
            "front_size": len(rr_front), "mine_front_size": len(mine_front),
            "n_dominated": n_dominated, "d_i": n_dominated / len(rr_front),
            "n_mine_dominated": n_mine_dominated, "d_rr_i": n_mine_dominated / len(mine_front),
            "fronts_identical": _fronts_identical(rr_front, mine_front, tol),
            "n_mine_in_rr": _count_matched(mine_front, rr_front, tol),
            "n_rr_in_mine": _count_matched(rr_front, mine_front, tol),
        })
    return pd.DataFrame(rows)
