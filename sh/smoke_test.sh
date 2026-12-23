#!/usr/bin/env bash
# Quick check of the whole pipeline: tiny datasets, few epochs, small batch.
set -e
python tune.py --datasets GunPoint ItalyPowerDemand \
  --models sech_kan mlp efficient_kan fcn resnet inception \
  --n_trials 2 --final_seeds 0 1 --epochs 5 --patience 3 --batch_size 16 \
  --out_dir output/smoke
python run_rocket.py --datasets GunPoint ItalyPowerDemand \
  --models minirocket --seeds 0 1 --out_dir output/smoke
python stats.py --results output/smoke --out output/smoke_stats
