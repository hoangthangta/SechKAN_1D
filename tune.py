"""
Same-budget hyperparameter selection for every model, then final runs.

For each (dataset, model):
  1. take up to --n_trials configs that fit --max_params (random, seed 0)
  2. train each with --tune_seeds; score = mean val accuracy (test not used)
  3. pick the best (tie -> fewer params)
  4. train it with --final_seeds and evaluate on test
Everything is saved in <out_dir>/<dataset>/<model>/selection.json.

Example:
python tune.py --datasets Crop --models sech_kan mlp --n_trials 12
"""

import argparse, itertools, json, os, random
import numpy as np

from run_ucr import run, load_data, save_result, add_common_args, build_model, count_used_params, NN_MODELS, MATCHED, DEFAULT_CFG


# optimizer axes shared by every model, so no model gets a richer search
OPT = {"lr": [3e-4, 1e-3, 3e-3], "weight_decay": [0.0, 1e-4, 1e-3]}

SEARCH_SPACES = {
    "sech_kan": {
        "hidden_layers": ["128", "256"],
        "num_grids": [2, 4, 8, 16, 32],
        "norm1_type": ["layer", "batch"],
        "use_width": [False, True],
        **OPT,
    },
    "efficient_kan": {
        "hidden_layers": ["26", "64", "128"],
        "grid_size": [3, 5, 8],
        **OPT,
    },
    "mlp": {
        "hidden_layers": ["128", "256", "512", "256,256"],
        "norm_type": ["layer", "batch"],
        **OPT,
    },
    "fcn":       {"width": [0.125, 0.25, 0.5, 1.0], **OPT},
    "resnet":    {"width": [0.125, 0.25, 0.5, 1.0], **OPT},
    "inception": {"width": [0.125, 0.25, 0.5, 1.0], **OPT},
    "cnn_1d_matched":    dict(OPT),
    "resnet_1d_matched": dict(OPT),
    "ds_cnn_1d_matched": dict(OPT),
}


def full_grid(space):
    keys = list(space)
    return [dict(zip(keys, v)) for v in itertools.product(*(space[k] for k in keys))]


_PARAM_CACHE = {}


def n_params(model, cfg, input_dim, num_classes, dataset):
    # lr / weight_decay do not change the size, so cache by architecture only
    arch = tuple(sorted((k, v) for k, v in cfg.items() if k not in OPT))
    key = (model, arch, input_dim, num_classes, dataset)
    if key not in _PARAM_CACHE:
        m = build_model(model, {**DEFAULT_CFG, **cfg}, input_dim, num_classes, dataset)
        _PARAM_CACHE[key] = count_used_params(m, input_dim)
    return _PARAM_CACHE[key]


def sample_configs(grid, n, seed=0):
    if len(grid) <= n:
        return grid
    return random.Random(seed).sample(grid, n)


def safe_run(args, cfg, data):
    """On GPU out-of-memory, retry with half the batch size (saved in the result)."""
    import torch
    bs = args.batch_size
    try:
        while True:
            try:
                return run(args, cfg, data, verbose=False)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if args.batch_size <= 4:
                    raise
                args.batch_size //= 2
                print(f"  [OOM] retry with batch_size={args.batch_size}")
    finally:
        args.batch_size = bs


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", nargs="+", default=["Crop"],
                   help="UCR names, UCIHAR, or 'univariate_equal_length' for the full aeon list")
    p.add_argument("--models", nargs="+", default=["sech_kan", "mlp", "efficient_kan", "fcn", "resnet", "inception"],
                   choices=NN_MODELS)
    p.add_argument("--n_trials", type=int, default=12, help="same budget for every model")
    p.add_argument("--tune_seeds", type=int, nargs="+", default=[0])
    p.add_argument("--final_seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--skip_done", type=int, default=1)
    return add_common_args(p).parse_args()


def expand_datasets(names):
    out = []
    for n in names:
        if n == "univariate_equal_length":
            from aeon.datasets.tsc_datasets import univariate_equal_length
            out += sorted(univariate_equal_length)
        else:
            out.append(n)
    return out


def main():
    args = get_args()
    for ds in expand_datasets(args.datasets):
        args.dataset = ds
        try:
            data = load_data(ds, args.data_root, bool(args.znorm))
        except Exception as e:  # missing / multivariate / download failure
            print(f"[skip dataset] {ds}: {e}")
            continue

        for model in args.models:
            if model.endswith("_matched") and ds not in MATCHED:
                continue
            args.model = model
            sel_dir = os.path.join(args.out_dir, ds, model)
            sel_path = os.path.join(sel_dir, "selection.json")
            if args.skip_done and os.path.exists(sel_path):
                print(f"[done] {sel_path}")
                continue

            # ---- 1-3: selection on validation only
            # budget filter is applied to the full grid BEFORE sampling, so every
            # model gets min(n_trials, #configs within budget) real trials
            args.eval_test = 0
            input_dim = data[0].shape[1]
            num_classes = int(max(data[1].max(), data[5].max()) + 1)
            grid = full_grid(SEARCH_SPACES[model])
            if args.max_params:
                grid = [c for c in grid
                        if n_params(model, c, input_dim, num_classes, ds) <= args.max_params]
            n_grid = len(grid)
            if 0 < n_grid < args.n_trials:
                print(f"[warn] {ds}/{model}: only {n_grid} configs within budget (< n_trials={args.n_trials})")
            trials = []
            for i, cfg in enumerate(sample_configs(grid, args.n_trials)):
                runs = []
                for s in args.tune_seeds:
                    args.seed = s
                    r = safe_run(args, cfg, data)
                    if r.get("skipped"):
                        break
                    runs.append(r)
                if not runs:
                    print(f"  trial {i}: skipped (params {r['params']:,} > {args.max_params:,})")
                    continue
                t = {"config": cfg, "params": runs[0]["params"],
                     "val_acc_mean": float(np.mean([r["val_acc"] for r in runs])),
                     "best_epochs": [r["best_epoch"] for r in runs]}
                trials.append(t)
                print(f"  [{ds}|{model}] trial {i}: val {t['val_acc_mean']*100:.2f}% "
                      f"params {t['params']:,} cfg {cfg}")

            if not trials:
                print(f"[skip] {ds}/{model}: no config within budget")
                continue
            best = max(trials, key=lambda t: (t["val_acc_mean"], -t["params"]))

            # ---- 4: final runs, test set read once per seed
            args.eval_test = 1
            finals = []
            for s in args.final_seeds:
                args.seed = s
                r = safe_run(args, best["config"], data)
                save_result(r, args.out_dir, f"final_seed{s}")
                finals.append(r)
                print(f"  [{ds}|{model}] final seed {s}: test {r['test_acc']*100:.2f}%")

            os.makedirs(sel_dir, exist_ok=True)
            with open(sel_path, "w") as f:
                json.dump({
                    "dataset": ds, "model": model,
                    "protocol": {
                        "n_trials": args.n_trials, "tune_seeds": args.tune_seeds,
                        "final_seeds": args.final_seeds, "max_epochs": args.epochs,
                        "patience": args.patience, "scheduler": args.scheduler,
                        "batch_size": args.batch_size, "max_params": args.max_params,
                        "znorm": bool(args.znorm), "selection_metric": "mean val acc",
                        "search_space": SEARCH_SPACES[model],
                        "n_configs_full_grid": len(full_grid(SEARCH_SPACES[model])),
                        "n_configs_within_budget": n_grid,
                    },
                    "trials": trials, "selected": best,
                    "test_acc_mean": float(np.mean([r["test_acc"] for r in finals])),
                    "test_acc_std": float(np.std([r["test_acc"] for r in finals])),
                }, f, indent=2)


if __name__ == "__main__":
    main()
