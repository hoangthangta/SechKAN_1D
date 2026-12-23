"""
Train/evaluate one model on a UCR dataset (via aeon) or UCI HAR.

Same protocol for every model:
  - train/val = stratified 80/20 split of the official train set (seed 42)
  - test set is read only with --eval_test 1
  - AdamW, same max epochs, early stopping on val accuracy
  - the best-val checkpoint is evaluated on test
All scripts read and download data in one folder: DATA_ROOT (./data).

Example:
python run_ucr.py --dataset Crop --model sech_kan \
    --config '{"hidden_layers": "256", "num_grids": 16, "norm1_type": "batch"}'
"""

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse, copy, json, time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from mlp import MLP
from sech_kan import SechKAN
from efficient_kan import EfficientKAN
from tsc_models import FCN, ResNetTSC, InceptionTimeNet
from cnn_1d import CNN1D_Crop, CNN1D_Ele_Dev, CNN1D_HAR
from resnet_1d import ResNet1D_Crop, ResNet1D_Ele_Dev, ResNet1D_HAR
from ds_cnn_1d import DSCNN1D_Crop, DSCNN1D_Ele_Dev, DSCNN1D_HAR
from schedulers import get_scheduler
from utils import set_seed, count_params, count_unused_params


DATA_ROOT = "./data"  # single data folder shared by all scripts

NN_MODELS = ["mlp", "sech_kan", "efficient_kan", "fcn", "resnet", "inception",
             "cnn_1d_matched", "resnet_1d_matched", "ds_cnn_1d_matched"]

# param-matched CNNs from the paper (defined for these 3 datasets only)
MATCHED = {
    "Crop":            {"cnn_1d_matched": CNN1D_Crop, "resnet_1d_matched": ResNet1D_Crop, "ds_cnn_1d_matched": DSCNN1D_Crop},
    "ElectricDevices": {"cnn_1d_matched": CNN1D_Ele_Dev, "resnet_1d_matched": ResNet1D_Ele_Dev, "ds_cnn_1d_matched": DSCNN1D_Ele_Dev},
    "UCIHAR":          {"cnn_1d_matched": CNN1D_HAR, "resnet_1d_matched": ResNet1D_HAR, "ds_cnn_1d_matched": DSCNN1D_HAR},
}

DEFAULT_CFG = {
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "hidden_layers": "256",
    # mlp
    "norm_type": "layer",
    "activation": "silu",
    # sech_kan
    "num_grids": 4,
    "norm1_type": "layer",
    "norm2_type": "",
    "norm_mode": "all",
    "use_width": False,
    # efficient_kan
    "grid_size": 5,
    "spline_order": 3,
    # fcn / resnet / inception: scale of the standard filter counts
    "width": 1.0,
}


# ----------------------------------------------------------------- data

def stratified_val_split(y, frac=0.2, seed=42):
    """Same split as run_crop.py; classes with < 2 samples stay in train."""
    rng = np.random.default_rng(seed)
    tr_idx, va_idx = [], []
    for c in np.unique(y):
        idx = np.flatnonzero(y == c)
        rng.shuffle(idx)
        n = int(np.ceil(len(idx) * frac)) if len(idx) >= 2 else 0
        n = min(n, len(idx) - 1)
        va_idx.extend(idx[:n])
        tr_idx.extend(idx[n:])
    tr_idx, va_idx = np.array(tr_idx), np.array(va_idx)
    rng.shuffle(tr_idx)
    rng.shuffle(va_idx)
    return tr_idx, va_idx


def znorm(X):
    mu = X.mean(axis=1, keepdims=True)
    sd = X.std(axis=1, keepdims=True)
    return (X - mu) / np.where(sd < 1e-8, 1.0, sd)


class _DataLock:
    """File lock per dataset: if two scripts start together, one downloads,
    the other waits, so nobody reads a half-written file."""

    def __init__(self, data_root, dataset):
        self.path = os.path.join(data_root or ".", f".lock_{dataset}")
        self.f = None

    def __enter__(self):
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        self.f = open(self.path, "w")
        try:
            import fcntl
            fcntl.flock(self.f, fcntl.LOCK_EX)
        except ImportError:  # native Windows has no fcntl; WSL/Linux do
            pass
        return self

    def __exit__(self, *exc):
        try:
            import fcntl
            fcntl.flock(self.f, fcntl.LOCK_UN)
        except ImportError:
            pass
        self.f.close()


def _load_ucr_raw(dataset, data_root):
    from aeon.datasets import load_classification
    kw = {"extract_path": data_root} if data_root else {}
    Xtr, ytr = load_classification(dataset, split="train", **kw)
    Xte, yte = load_classification(dataset, split="test", **kw)
    unseen = set(np.unique(yte.astype(str))) - set(np.unique(ytr.astype(str)))
    if unseen:
        folder = os.path.join(data_root or ".", dataset)
        raise RuntimeError(
            f"{dataset}: test labels {sorted(str(u) for u in unseen)} not in train labels; the files in "
            f"'{folder}' are probably incomplete (interrupted download). Delete that folder and rerun.")
    return Xtr, ytr, Xte, yte


def load_data(dataset, data_root=DATA_ROOT, use_znorm=False, val_frac=0.2):
    """Return numpy arrays Xtr, ytr, Xva, yva, Xte, yte (float32 / int64)."""
    if dataset == "UCIHAR":
        from run_har import load_har  # val split by subject, as in run_har.py
        with _DataLock(data_root, dataset):
            tx, ty, vx, vy, sx, sy, _, _ = load_har(data_root=data_root)
        return tx.numpy(), ty.numpy(), vx.numpy(), vy.numpy(), sx.numpy(), sy.numpy()

    with _DataLock(data_root, dataset):
        Xtr, ytr, Xte, yte = _load_ucr_raw(dataset, data_root)
    if Xtr.ndim == 3:
        if Xtr.shape[1] != 1:
            raise ValueError(f"{dataset} is multivariate; only univariate is supported.")
        Xtr, Xte = Xtr[:, 0, :], Xte[:, 0, :]
    Xtr, Xte = Xtr.astype(np.float32), Xte.astype(np.float32)
    Xtr, Xte = np.nan_to_num(Xtr), np.nan_to_num(Xte)
    if use_znorm:
        Xtr, Xte = znorm(Xtr), znorm(Xte)

    labels = sorted(np.unique(ytr.astype(str)))
    mapping = {v: i for i, v in enumerate(labels)}
    ytr = np.array([mapping[v] for v in ytr.astype(str)], dtype=np.int64)
    yte = np.array([mapping[v] for v in yte.astype(str)], dtype=np.int64)

    tr, va = stratified_val_split(ytr, val_frac, 42)
    return Xtr[tr], ytr[tr], Xtr[va], ytr[va], Xte, yte


def make_loader(X, y, batch_size, shuffle, num_workers=0):
    return DataLoader(TensorDataset(torch.from_numpy(X), torch.from_numpy(y)),
                      batch_size=batch_size, shuffle=shuffle,
                      num_workers=num_workers, pin_memory=torch.cuda.is_available(),
                      persistent_workers=num_workers > 0)


# ---------------------------------------------------------------- model

def _scale(filters, w):
    return tuple(max(4, int(round(f * w))) for f in filters)


def build_model(model, cfg, input_dim, num_classes, dataset=""):
    hidden = [int(h) for h in str(cfg["hidden_layers"]).split(",") if h.strip()]
    layers = [input_dim] + hidden + [num_classes]

    if model == "mlp":
        return MLP(layers, base_activation=cfg["activation"], norm_type=cfg["norm_type"])
    if model == "sech_kan":
        return SechKAN(layers, num_grids=int(cfg["num_grids"]), use_base_update=False,
                       base_activation="silu", norm1_type=cfg["norm1_type"],
                       norm2_type=cfg["norm2_type"], norm_mode=cfg["norm_mode"],
                       use_width=bool(cfg["use_width"]), net_type="standard")
    if model == "efficient_kan":
        return EfficientKAN(layers_hidden=layers, grid_size=int(cfg["grid_size"]),
                            spline_order=int(cfg["spline_order"]))
    w = float(cfg["width"])
    if model == "fcn":
        return FCN(1, num_classes, filters=_scale((128, 256, 128), w))
    if model == "resnet":
        return ResNetTSC(1, num_classes, filters=_scale((64, 128, 128), w))
    if model == "inception":
        return InceptionTimeNet(1, num_classes, nf=max(4, int(round(32 * w))))
    if model in ("cnn_1d_matched", "resnet_1d_matched", "ds_cnn_1d_matched"):
        if dataset not in MATCHED:
            raise ValueError(f"{model} is only defined for {list(MATCHED)}")
        return MATCHED[dataset][model](num_classes=num_classes)
    raise ValueError(model)


def count_used_params(model, input_dim):
    """Count only parameters that get a gradient (same number as in the paper).
    SechKAN keeps weights of its disabled base branch; they are not counted."""
    m = copy.deepcopy(model).cpu().train()
    m(torch.randn(4, input_dim)).sum().backward()
    return count_params(m, display=False) - count_unused_params(m)[1]


# ------------------------------------------------------------- training

def run_epoch(model, loader, criterion, device, optimizer=None, scaler=None, sched=None):
    train = optimizer is not None
    model.train(train)
    loss_sum = correct = total = 0
    # inference_mode: no autograd bookkeeping during evaluation
    with (torch.enable_grad() if train else torch.inference_mode()):
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, enabled=device.type == "cuda"):
                out = model(x)
                loss = criterion(out, y)
            if train:
                optimizer.zero_grad(set_to_none=True)
                old = scaler.get_scale()
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                if sched is not None and scaler.get_scale() >= old:
                    sched.step()
            n = y.size(0)
            loss_sum += loss.item() * n
            correct += (out.argmax(1) == y).sum().item()
            total += n
    return loss_sum / total, correct / total


def run(args, cfg, data=None, verbose=True):
    """Train one model (one config, one seed) and return a result dict."""
    device = torch.device("cuda" if args.device == "cuda" and torch.cuda.is_available() else "cpu")
    set_seed(args.seed, device)
    cfg = {**DEFAULT_CFG, **cfg}

    if data is None:
        data = load_data(args.dataset, args.data_root, bool(args.znorm))
    Xtr, ytr, Xva, yva, Xte, yte = data
    num_classes = int(max(ytr.max(), yva.max() if len(yva) else 0, yte.max()) + 1)
    input_dim = Xtr.shape[1]

    bs = min(args.batch_size, max(8, len(Xtr) // 10))  # smaller batch for tiny train sets
    tr_ld = make_loader(Xtr, ytr, bs, True, args.num_workers)
    va_ld = make_loader(Xva, yva, args.batch_size, False, args.num_workers)
    te_ld = make_loader(Xte, yte, args.batch_size, False, args.num_workers)

    model = build_model(args.model, cfg, input_dim, num_classes, args.dataset)
    params = count_used_params(model, input_dim)
    model = model.to(device)
    if args.max_params and params > args.max_params:
        return {"skipped": True, "params": params, "config": cfg}

    criterion = nn.CrossEntropyLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    batch_sched, epoch_sched, plateau = None, None, None
    if args.scheduler == "cosine":
        epoch_sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    elif args.scheduler == "plateau":
        plateau = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=max(5, args.patience // 2))
    elif args.scheduler == "OneCycleLR":  # paper's old setting; max_lr is fixed at 1e-3
        batch_sched = get_scheduler(opt, name="OneCycleLR", step_size=len(tr_ld) * args.epochs)

    best = {"val_acc": -1.0, "val_loss": float("inf"), "epoch": 0}
    best_state, wait = None, 0
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for ep in range(1, args.epochs + 1):
        tl, ta = run_epoch(model, tr_ld, criterion, device, opt, scaler, batch_sched)
        vl, va = run_epoch(model, va_ld, criterion, device) if len(Xva) else (tl, ta)
        if epoch_sched is not None:
            epoch_sched.step()
        if plateau is not None:
            plateau.step(vl)

        if va > best["val_acc"] or (va == best["val_acc"] and vl < best["val_loss"]):
            best = {"val_acc": va, "val_loss": vl, "epoch": ep}
            # keep the best weights on CPU (saves GPU memory)
            best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1

        if verbose and (ep == 1 or ep % 10 == 0):
            print(f"[{args.dataset}|{args.model}|s{args.seed}] ep {ep:4d} "
                  f"train {tl:.4f}/{ta*100:.2f}% val {vl:.4f}/{va*100:.2f}% "
                  f"best {best['val_acc']*100:.2f}%@{best['epoch']}")
        if args.patience and wait >= args.patience:
            break

    if device.type == "cuda":
        torch.cuda.synchronize()
    train_time = time.perf_counter() - t0

    res = {
        "dataset": args.dataset, "model": args.model, "seed": args.seed,
        "config": cfg, "params": params, "epochs_run": ep,
        "best_epoch": best["epoch"], "val_acc": best["val_acc"],
        "val_loss": best["val_loss"], "train_time": train_time,
        "batch_size": bs, "max_epochs": args.epochs, "patience": args.patience,
        "scheduler": args.scheduler, "znorm": bool(args.znorm),
    }

    if args.eval_test:
        model.load_state_dict(best_state)
        te_loss, te_acc = run_epoch(model, te_ld, criterion, device)
        res.update({"test_acc": te_acc, "test_loss": te_loss})

    del model, opt
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return res


def save_result(res, out_dir, tag):
    d = os.path.join(out_dir, res["dataset"], res["model"])
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f"{tag}.json")
    with open(path, "w") as f:
        json.dump(res, f, indent=2)
    return path


def add_common_args(p):
    p.add_argument("--dataset", default="Crop", help="UCR name (aeon) or UCIHAR")
    p.add_argument("--data_root", default=DATA_ROOT)
    p.add_argument("--znorm", type=int, default=0, help="per-series z-normalization (UCR only)")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--epochs", type=int, default=300, help="max epochs (same for all models)")
    p.add_argument("--patience", type=int, default=50, help="early stopping on val acc; 0 = off")
    p.add_argument("--scheduler", default="cosine", choices=["cosine", "plateau", "OneCycleLR", "none"])
    p.add_argument("--max_params", type=int, default=0, help="skip configs above this budget; 0 = no limit")
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out_dir", default="output/ucr")
    return p


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="sech_kan", choices=NN_MODELS)
    p.add_argument("--config", default="{}", help="JSON dict overriding DEFAULT_CFG")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--eval_test", type=int, default=1)
    p.add_argument("--tag", default="")
    return add_common_args(p).parse_args()


def main():
    args = get_args()
    res = run(args, json.loads(args.config))
    tag = args.tag or f"seed{args.seed}"
    print(json.dumps({k: v for k, v in res.items() if k != "config"}, indent=2))
    print("saved:", save_result(res, args.out_dir, tag))


if __name__ == "__main__":
    main()
