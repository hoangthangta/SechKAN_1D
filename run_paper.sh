#!/usr/bin/env bash
# Reproduce all experiments of the paper (Tables 2-5), then print the tables.
# Run from the repository root:  bash run_paper.sh
# Finished (dataset, model) pairs are skipped, so the script can be stopped and restarted.
set -e
MODELS="sech_kan mlp efficient_kan cnn_1d_matched resnet_1d_matched ds_cnn_1d_matched fcn resnet inception"
COMMON="--models $MODELS --n_trials 8 --tune_seeds 0 1 --final_seeds 0 1 2 3 4 --epochs 300 --patience 50 --out_dir output/matched"

# Table 2: every model tuned the same way under the matched parameter budgets
python tune.py --datasets Crop            --max_params 20000  $COMMON
python tune.py --datasets ElectricDevices --max_params 28500  $COMMON
python tune.py --datasets UCIHAR          --max_params 155000 $COMMON

# Tables 3-4: extended SechKAN search (27 configurations, selected on validation)
python search_sechkan.py --datasets Crop ElectricDevices UCIHAR

# Table 2, reference row: MiniRocket (CPU)
python run_rocket.py --datasets Crop ElectricDevices UCIHAR --models minirocket --out_dir output/standard

# Print the LaTeX rows of Tables 2-5
python paper_tables.py --out_dir output
