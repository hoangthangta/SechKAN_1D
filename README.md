# SechKAN_1D

Official implementation for the paper:

> **Evaluating the Effectiveness of SechKAN on 1D Data**

This repository evaluates **[SechKAN](https://github.com/hoangthangta/All-KAN/tree/main/SechKAN)** on three one-dimensional classification datasets (UCI HAR, ElectricDevices, Crop). Every model has the same parameter budget on each dataset and is tuned with the same validation-based procedure; MiniRocket is a non-neural reference.

## Models

* **SechKAN**: KAN with hyperbolic secant basis functions and a grid projection (`sech_kan.py`)
* **EfficientKAN** (`efficient_kan.py`), **MLP** (`mlp.py`)
* **CNN1D, ResNet1D, DSCNN1D**: parameter-matched 1D CNNs (`cnn_1d.py`, `resnet_1d.py`, `ds_cnn_1d.py`)
* **FCN, ResNet, InceptionTime**: standard TSC architectures, scaled to the budget (`tsc_models.py`)
* **MiniRocket**: reference, via aeon (`run_rocket.py`)

## Repository structure

```text
SechKAN_1D/
├── run_paper.sh          # reproduces all experiments of the paper, then prints the tables
├── paper_tables.py       # LaTeX rows of Tables 2-5 from output/
│
├── run_ucr.py            # one training run (any model, any dataset); data loading; DATA_ROOT = ./data
├── tune.py               # same-budget tuning on validation (8 configs x 2 seeds) + 5 final seeds
├── search_sechkan.py     # extended SechKAN search (27 configs) for Tables 3-4
├── run_rocket.py         # MiniRocket reference
├── stats.py              # ranks, Friedman / Wilcoxon tests, CD diagram
│
├── sech_kan.py  efficient_kan.py  mlp.py  cnn_1d.py  resnet_1d.py  ds_cnn_1d.py  tsc_models.py
├── utils.py  schedulers.py  data_norm.py
│
├── run_har.py  run_crop.py  run_ele_dev.py   # short-protocol runners (Table 5); run_har.py also loads UCI HAR
├── sh/
│   ├── run_har_ex.sh  run_crop_ex.sh  run_ele_dev_ex.sh   # short protocol (Table 5, "Short" columns)
│   └── smoke_test.sh                                       # quick pipeline check
│
├── data/                 # datasets (downloaded automatically, not in git)
└── output/               # results (not in git)
```

## Which file produces which table

| Paper | Command | Output |
|---|---|---|
| Table 2 (matched budgets) | `tune.py` (3 calls in `run_paper.sh`) | `output/matched/<dataset>/<model>/` |
| Table 2, MiniRocket row | `run_rocket.py` | `output/standard/<dataset>/minirocket/` |
| Tables 3 and 4 (extended SechKAN search) | `search_sechkan.py` | `output/sech_search/<dataset>/sech_kan/` |
| Table 5, "Tuned" columns | same as Table 2 | `output/matched/` |
| Table 5, "Short" columns | `bash sh/run_<dataset>_ex.sh` | logs of the short-protocol runs |

Each tuning run saves `selection.json` (search space, all trials, selected configuration) and `final_seed0..4.json` (test results).

## Evaluation protocol

* Split: official test set unchanged; 80/20 train/validation split of the official training set (seed 42; subject-disjoint for UCI HAR).
* Budgets: Crop 20,000, ElectricDevices 28,500, UCI HAR 155,000 parameters (only parameters that receive gradients are counted).
* Tuning: 8 configurations per model within the budget, each trained with seeds 0 and 1; the best mean validation accuracy is selected and retrained with seeds 0-4; the test set is read only in this last step.
* Training: AdamW, batch size 64, cosine learning-rate decay, at most 300 epochs, early stopping with patience 50 on validation accuracy.

## Usage

```bash
pip install torch aeon scipy pandas prettytable tqdm

bash sh/smoke_test.sh     # quick check (a few minutes)
bash run_paper.sh         # all experiments of the paper (about 1-2 days on one RTX 3060 Ti)
```

Single run:

```bash
python run_ucr.py --dataset Crop --model sech_kan \
  --config '{"hidden_layers": "256", "num_grids": 2, "norm1_type": "batch", "norm2_type": "batch"}' \
  --epochs 300 --patience 50 --seed 0 --eval_test 1
```

### Datasets

Crop and ElectricDevices are downloaded automatically from the UCR archive into `data/`. If the automatic UCI HAR download fails (the UCI file now contains a nested zip), download it manually:

```bash
wget -O data/har.zip "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip"
unzip -o -q data/har.zip -d data && unzip -o -q "data/UCI HAR Dataset.zip" -d data
```
