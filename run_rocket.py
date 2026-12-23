"""
MiniRocket / ROCKET / MultiRocket-Hydra (aeon, CPU) on the same test splits.
They are trained on the full official train set (standard UCR protocol).
Results use the same JSON format as run_ucr.py, so stats.py reads them too.
MultiRocket-Hydra needs much more RAM; lower --n_jobs if the process is killed.

Example:
python run_rocket.py --datasets Crop ElectricDevices UCIHAR
"""

import argparse, os, time
import numpy as np

from run_ucr import load_data, save_result, DATA_ROOT
from tune import expand_datasets


def build(name, seed, n_jobs=-1):
    from aeon.classification.convolution_based import (
        MiniRocketClassifier, RocketClassifier, MultiRocketHydraClassifier)
    if name == "minirocket":
        return MiniRocketClassifier(random_state=seed, n_jobs=n_jobs)
    if name == "rocket":
        return RocketClassifier(random_state=seed, n_jobs=n_jobs)
    if name == "multirocket_hydra":
        return MultiRocketHydraClassifier(random_state=seed, n_jobs=n_jobs)
    raise ValueError(name)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", nargs="+", default=["Crop"])
    p.add_argument("--models", nargs="+", default=["minirocket"],
                   choices=["minirocket", "rocket", "multirocket_hydra"])
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--data_root", default=DATA_ROOT)
    p.add_argument("--n_jobs", type=int, default=-1, help="CPU threads; lower it if RAM runs out")
    p.add_argument("--znorm", type=int, default=0)
    p.add_argument("--out_dir", default="output/ucr")
    args = p.parse_args()

    for ds in expand_datasets(args.datasets):
        try:
            Xtr, ytr, Xva, yva, Xte, yte = load_data(ds, args.data_root, bool(args.znorm))
        except Exception as e:
            print(f"[skip dataset] {ds}: {e}")
            continue
        X = np.concatenate([Xtr, Xva])[:, None, :].astype(np.float64)
        y = np.concatenate([ytr, yva])
        Xt = Xte[:, None, :].astype(np.float64)

        for m in args.models:
            for s in args.seeds:
                out = os.path.join(args.out_dir, ds, m, f"final_seed{s}.json")
                if os.path.exists(out):
                    continue
                clf = build(m, s, args.n_jobs)
                t0 = time.perf_counter()
                clf.fit(X, y)
                train_time = time.perf_counter() - t0
                acc = float((clf.predict(Xt) == yte).mean())
                save_result({"dataset": ds, "model": m, "seed": s, "config": {},
                             "params": None, "train_time": train_time,
                             "test_acc": acc, "znorm": bool(args.znorm)},
                            args.out_dir, f"final_seed{s}")
                print(f"[{ds}|{m}] seed {s}: test {acc*100:.2f}% ({train_time:.1f}s)")


if __name__ == "__main__":
    main()
