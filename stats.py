"""
Tables and statistical tests from the final_seed*.json results.

Output files (in --out):
  results_mean_std.csv    test accuracy, mean ± std, dataset x model
  ranks.csv               rank per dataset and average rank
  pairwise.csv            Wilcoxon test over datasets, Holm-corrected
  per_dataset_vs_ref.csv  Welch t-test over seeds: --ref model vs each model
  cd_diagram.pdf          critical difference diagram
  published.csv           published UCR accuracies (needs internet)

Example:
python stats.py --results output/matched --out output/stats_matched
"""

import argparse, glob, json, os
import numpy as np
import pandas as pd
from scipy import stats


def load_results(root):
    rows = []
    for path in glob.glob(os.path.join(root, "*", "*", "final_seed*.json")):
        with open(path) as f:
            r = json.load(f)
        if "test_acc" in r:
            rows.append({"dataset": r["dataset"], "model": r["model"], "seed": r["seed"],
                         "test_acc": r["test_acc"], "params": r.get("params"),
                         "train_time": r.get("train_time")})
    return pd.DataFrame(rows)


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for i, idx in enumerate(order):
        running = max(running, (len(p) - i) * p[idx])
        adj[idx] = min(1.0, running)
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="output/ucr")
    ap.add_argument("--out", default="output/stats")
    ap.add_argument("--ref", default="sech_kan")
    ap.add_argument("--models", nargs="*", default=[], help="models to rank (default: all)")
    ap.add_argument("--published", nargs="*", default=[],
                    help="estimator names from timeseriesclassification.com (aeon results loader)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    df = load_results(args.results)
    if df.empty:
        raise SystemExit(f"No final_seed*.json under {args.results}")

    g = df.groupby(["dataset", "model"])
    summ = g.agg(mean=("test_acc", "mean"), std=("test_acc", "std"), n=("seed", "count"),
                 params=("params", "first"), time=("train_time", "mean")).reset_index()
    table = summ.assign(cell=lambda d: (d["mean"] * 100).map("{:.2f}".format) + " ± "
                        + (d["std"].fillna(0) * 100).map("{:.2f}".format))
    table.pivot(index="dataset", columns="model", values="cell").to_csv(
        os.path.join(args.out, "results_mean_std.csv"))

    acc = summ.pivot(index="dataset", columns="model", values="mean")
    if args.models:
        acc = acc[[m for m in args.models if m in acc.columns]]
    # keep models that have results on every dataset; if fewer than 2 remain,
    # fall back to datasets where every model has results
    full_cols = acc.columns[acc.notna().all()]
    if len(full_cols) >= 2:
        dropped = sorted(set(acc.columns) - set(full_cols))
        if dropped:
            print(f"[models dropped from ranking, missing on some datasets] {dropped}")
        complete = acc[full_cols]
    else:
        complete = acc.dropna()
    print(f"ranking: {len(complete)} datasets x {complete.shape[1]} models")

    if len(complete) >= 2:
        ranks = complete.rank(axis=1, ascending=False)
        ranks.loc["AVG_RANK"] = ranks.mean()
        ranks.to_csv(os.path.join(args.out, "ranks.csv"))
        print(ranks.loc["AVG_RANK"].sort_values().to_string())

        if complete.shape[1] >= 3:
            fr = stats.friedmanchisquare(*[complete[c].values for c in complete.columns])
            print(f"Friedman: chi2={fr.statistic:.3f}, p={fr.pvalue:.3g}")

        pairs, pv = [], []
        cols = list(complete.columns)
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                a, b = complete[cols[i]].values, complete[cols[j]].values
                p = stats.wilcoxon(a, b).pvalue if np.any(a != b) else 1.0
                pairs.append({"model_a": cols[i], "model_b": cols[j],
                              "wins_a": int((a > b).sum()), "ties": int((a == b).sum()),
                              "wins_b": int((a < b).sum()), "p": p})
                pv.append(p)
        pw = pd.DataFrame(pairs)
        pw["p_holm"] = holm(pv)
        pw.to_csv(os.path.join(args.out, "pairwise.csv"), index=False)

        try:
            import matplotlib
            matplotlib.use("Agg")
            from aeon.visualisation import plot_critical_difference
            fig, _ = plot_critical_difference(complete.values, list(complete.columns),
                                              test="wilcoxon", correction="holm")
            fig.savefig(os.path.join(args.out, "cd_diagram.pdf"), bbox_inches="tight")
        except Exception as e:
            print(f"[cd diagram skipped] {e}")

    # per-dataset, over seeds: reference model vs others
    if args.ref in df["model"].unique():
        rows = []
        for ds, d in df.groupby("dataset"):
            ref = d[d.model == args.ref]["test_acc"].values
            for m, dm in d.groupby("model"):
                if m == args.ref or len(ref) < 2 or len(dm) < 2:
                    continue
                t = stats.ttest_ind(ref, dm["test_acc"].values, equal_var=False)
                rows.append({"dataset": ds, "ref": args.ref, "model": m,
                             "ref_mean": ref.mean(), "model_mean": dm["test_acc"].mean(),
                             "diff": ref.mean() - dm["test_acc"].mean(), "p_welch": t.pvalue})
        pd.DataFrame(rows).to_csv(os.path.join(args.out, "per_dataset_vs_ref.csv"), index=False)

    # published results on the same UCR splits (external reference point)
    if args.published:
        try:
            from aeon.benchmarking.results_loaders import get_estimator_results
            res = get_estimator_results(estimators=args.published,
                                        datasets=list(acc.index), num_resamples=1)
            pub = pd.DataFrame(res)  # rows: dataset, columns: estimator
            pub.to_csv(os.path.join(args.out, "published.csv"))
            print(pub.to_string())
        except Exception as e:
            print(f"[published results skipped] {e}")


if __name__ == "__main__":
    main()
