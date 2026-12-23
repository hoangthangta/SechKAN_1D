"""
SechKAN configuration search under the matched parameter budgets.

Grid: num_grids {2, 4, 8} x norm1_type {batch, layer, none} x norm2_type {batch, layer, none}
      = 27 configs, hidden 256, lr 1e-3, weight decay 1e-4 (other settings as run_ucr.py)
Each config: seeds 0 and 1, scored by mean validation accuracy (test not used).
Best config (tie -> fewer params): seeds 0-4, evaluated on test.

Output: <out_dir>/<dataset>/sech_kan/{grid.csv, selection.json, final_seed*.json}

Example:
python search_sechkan.py --datasets Crop ElectricDevices UCIHAR
"""

import argparse, csv, itertools, json, os
import numpy as np

from run_ucr import load_data, save_result, add_common_args
from tune import safe_run, n_params

BUDGET = {"Crop": 20000, "ElectricDevices": 28500, "UCIHAR": 155000}  # matched budgets

GRID = {
    "num_grids": [2, 4, 8],
    "norm1_type": ["batch", "layer", ""],  # "" = no normalization
    "norm2_type": ["batch", "layer", ""],
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", nargs="+", default=["Crop", "ElectricDevices", "UCIHAR"])
    p.add_argument("--hidden_layers", default="256")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--tune_seeds", type=int, nargs="+", default=[0, 1])
    p.add_argument("--final_seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    add_common_args(p)
    args = p.parse_args()
    if args.out_dir == "output/ucr":
        args.out_dir = "output/sech_search"
    args.model = "sech_kan"
    keys = list(GRID)

    for ds in args.datasets:
        args.dataset = ds
        out = os.path.join(args.out_dir, ds, "sech_kan")
        if os.path.exists(os.path.join(out, "selection.json")):
            print(f"[done] {out}")
            continue
        os.makedirs(out, exist_ok=True)
        data = load_data(ds, args.data_root, bool(args.znorm))
        d_in, n_cls = data[0].shape[1], int(max(data[1].max(), data[5].max()) + 1)

        # ---- search on validation only
        args.eval_test = 0
        rows = []
        for vals in itertools.product(*(GRID[k] for k in keys)):
            cfg = dict(zip(keys, vals), hidden_layers=args.hidden_layers,
                       lr=args.lr, weight_decay=args.weight_decay)
            n = n_params("sech_kan", cfg, d_in, n_cls, ds)
            if n > BUDGET.get(ds, float("inf")):
                print(f"  [{ds}] skip {dict(zip(keys, vals))}: {n:,} params > budget")
                continue
            accs, eps = [], []
            for s in args.tune_seeds:
                args.seed = s
                r = safe_run(args, cfg, data)
                accs.append(r["val_acc"])
                eps.append(r["best_epoch"])
            row = {**{k: cfg[k] or "none" for k in keys}, "params": n,
                   "val_acc": float(np.mean(accs)), "best_epochs": eps}
            rows.append(row)
            print(f"  [{ds}] {len(rows):2d}/27 val {row['val_acc']*100:.2f}% "
                  f"grids {cfg['num_grids']} norm1 {row['norm1_type']} norm2 {row['norm2_type']}")

        with open(os.path.join(out, "grid.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

        best = max(rows, key=lambda r: (r["val_acc"], -r["params"]))
        best_cfg = {k: ("" if best[k] == "none" else best[k]) for k in keys}
        best_cfg.update(hidden_layers=args.hidden_layers, lr=args.lr, weight_decay=args.weight_decay)

        # ---- final runs: test set read once per seed
        args.eval_test = 1
        tests = []
        for s in args.final_seeds:
            args.seed = s
            r = safe_run(args, best_cfg, data)
            save_result(r, args.out_dir, f"final_seed{s}")
            tests.append(r["test_acc"])
            print(f"  [{ds}] final seed {s}: test {r['test_acc']*100:.2f}%")

        with open(os.path.join(out, "selection.json"), "w") as f:
            json.dump({"dataset": ds, "budget": BUDGET.get(ds), "grid": GRID,
                       "n_configs": len(rows), "selected": best_cfg, "val_acc": best["val_acc"],
                       "test_acc_mean": float(np.mean(tests)),
                       "test_acc_std": float(np.std(tests, ddof=1))}, f, indent=2)


if __name__ == "__main__":
    main()
