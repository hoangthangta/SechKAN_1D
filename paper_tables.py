"""
Print the result tables of the paper (LaTeX rows) from the files in output/.

Reads:
  output/matched/<dataset>/<model>/final_seed*.json      (tune.py)        -> Table 2, Table 5 (tuned)
  output/standard/<dataset>/minirocket/final_seed*.json  (run_rocket.py)  -> Table 2 (reference row)
  output/sech_search/<dataset>/sech_kan/...              (search_sechkan) -> Tables 3 and 4

Example:
python paper_tables.py --out_dir output
"""

import argparse, glob, json, os
import numpy as np
import pandas as pd
from scipy import stats

DATASETS = ["UCIHAR", "ElectricDevices", "Crop"]
NAMES = {"sech_kan": "SechKAN", "efficient_kan": "EfficientKAN", "mlp": "MLP",
         "cnn_1d_matched": "CNN1D", "resnet_1d_matched": "ResNet1D", "ds_cnn_1d_matched": "DSCNN1D",
         "fcn": "FCN", "resnet": "ResNet", "inception": "InceptionTime", "minirocket": "MiniRocket"}
ORDER = ["SechKAN", "EfficientKAN", "MLP", "CNN1D", "ResNet1D", "DSCNN1D", "FCN", "ResNet", "InceptionTime"]

# Short protocol (Table 5): test accuracy of the preliminary runs, sh/run_*_ex.sh
# (20 epochs, 30 on ElectricDevices, OneCycleLR, fixed settings); order UCIHAR, ElectricDevices, Crop.
SHORT = {"SechKAN": (94.84, 62.75, 73.48), "EfficientKAN": (94.97, 65.69, 62.82), "MLP": (94.20, 56.30, 68.76),
         "CNN1D": (94.94, 58.66, 72.30), "ResNet1D": (94.05, 69.86, 72.48), "DSCNN1D": (94.03, 62.43, 73.03)}


def load_finals(pattern):
    rows = []
    for f in glob.glob(pattern):
        j = json.load(open(f))
        rows.append({"ds": j["dataset"], "model": NAMES.get(j["model"], j["model"]),
                     "acc": j["test_acc"] * 100, "params": j.get("params")})
    return pd.DataFrame(rows)


def fmt(m, s):
    return f"{m:.2f} $\\pm$ {s:.2f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="output")
    args = ap.parse_args()
    o = args.out_dir

    df = pd.concat([load_finals(f"{o}/matched/*/*/final_seed*.json"),
                    load_finals(f"{o}/standard/*/minirocket/final_seed*.json")])
    g = df.groupby(["ds", "model"]).agg(mean=("acc", "mean"), std=("acc", lambda a: np.std(a, ddof=1)),
                                        n=("acc", "size"), params=("params", "first"))

    # ---- Table 2: matched budgets, markers vs SechKAN (Welch, p < 0.05)
    print("% Table 2 (tab:main_results)")
    best = {ds: g.loc[ds].drop("MiniRocket", errors="ignore")["mean"].idxmax() for ds in DATASETS}
    for m in ORDER + ["MiniRocket"]:
        cells = []
        for ds in DATASETS:
            if (ds, m) not in g.index:
                cells += ["--", "--"]
                continue
            r = g.loc[(ds, m)]
            acc = fmt(r["mean"], r["std"])
            if m == best[ds]:
                acc = f"\\textbf{{{acc}}}"
            if m != "SechKAN":
                a = df[(df.ds == ds) & (df.model == "SechKAN")].acc
                b = df[(df.ds == ds) & (df.model == m)].acc
                p = stats.ttest_ind(b, a, equal_var=False).pvalue
                if p < 0.05:
                    acc += " $\\uparrow$" if b.mean() > a.mean() else " $\\downarrow$"
            par = "--" if m == "MiniRocket" else f"{int(r['params']):,}"
            cells += [par, acc]
        label = "MiniRocket (reference)" if m == "MiniRocket" else m
        print(f"{label} & " + " & ".join(cells) + " \\\\")

    acc = g["mean"].unstack(0)[DATASETS].drop(["MiniRocket", "InceptionTime"], errors="ignore").dropna()
    print("% mean rank (neural models with all datasets):",
          acc.rank(ascending=False).mean(axis=1).round(2).sort_values().to_dict())

    # ---- Tables 3 and 4: extended SechKAN search
    print("\n% Table 3 (tab:extended)")
    factor_means = {}
    for ds in DATASETS:
        d = f"{o}/sech_search/{ds}/sech_kan"
        if not os.path.exists(f"{d}/selection.json"):
            print(f"% {ds}: no extended search yet")
            continue
        sel = json.load(open(f"{d}/selection.json"))
        grid = pd.read_csv(f"{d}/grid.csv")
        t = [json.load(open(f))["test_acc"] * 100 for f in sorted(glob.glob(f"{d}/final_seed*.json"))]
        c = sel["selected"]
        n = lambda v: {"batch": "BatchNorm", "layer": "LayerNorm", "": "none"}[v]
        cfg = f"$G={c['num_grids']}$, Norm1 {n(c['norm1_type'])}, Norm2 {n(c['norm2_type'])}"
        params = int(grid.loc[grid.val_acc.idxmax(), "params"])
        mt, bt = g.loc[(ds, "SechKAN")], g.loc[(ds, best[ds])]
        print(f"{ds} & {cfg} & {params:,} & {sel['val_acc']*100:.2f} & {fmt(np.mean(t), np.std(t, ddof=1))} & "
              f"{fmt(mt['mean'], mt['std'])} & {fmt(bt['mean'], bt['std'])} \\\\")
        factor_means[ds] = {k: (grid.groupby(k).val_acc.mean() * 100).round(2).to_dict()
                            for k in ["num_grids", "norm1_type", "norm2_type"]}

    print("\n% Table 4 (tab:ablation): mean validation accuracy per setting")
    for k, vals in [("num_grids", [2, 4, 8]), ("norm1_type", ["batch", "layer", "none"]),
                    ("norm2_type", ["batch", "layer", "none"])]:
        for v in vals:
            row = [f"{factor_means[ds][k].get(v, float('nan')):.2f}" if ds in factor_means else "--" for ds in DATASETS]
            print(f"% {k}={v}: " + " & ".join(row))

    # ---- Table 5: short vs tuned protocol
    print("\n% Table 5 (tab:protocol)")
    six = list(SHORT)
    short = pd.DataFrame(SHORT, index=DATASETS).T
    tuned = g["mean"].unstack(0)[DATASETS].loc[six].round(2)
    rs, rt = short.rank(ascending=False).astype(int), tuned.rank(ascending=False).astype(int)
    for m in six:
        cells = []
        for ds in DATASETS:
            cells += [f"{short.loc[m, ds]:.2f} ({rs.loc[m, ds]})", f"{tuned.loc[m, ds]:.2f} ({rt.loc[m, ds]})"]
        cells += [f"{rs.loc[m].mean():.2f}", f"{rt.loc[m].mean():.2f}"]
        print(f"{m} & " + " & ".join(cells) + " \\\\")


if __name__ == "__main__":
    main()
