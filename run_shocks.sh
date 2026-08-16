#!/bin/bash
cd /root/autodl-tmp/supply-chains-improved
LOG_DIR="logs"
TS=$(date +%Y%m%d_%H%M%S)

echo "================================================"
echo "Starting shocks experiments at $(date)"
echo "================================================"

# ===== #6 GraphMixer + Inventory =====
echo "[$(date)] Starting #6 GraphMixer+Inventory on shocks..."
/root/autodl-tmp/anaconda3/envs/py310/bin/python -c "
import sys
sys.path.insert(0, 'TGB')
from modules.model_experiments import run_experiment, parse_args
sys.argv = ['model_experiments.py',
    '--dataset', 'tgbl-hypergraph_synthetic_shocks',
    '--model', 'graphmixer',
    '--use_inventory',
    '--num_neighbors', '10',
    '--time_gap', '10',
    '--num_layers', '2',
    '--dropout', '0.1',
    '--train_with_fixed_samples',
    '--num_run', '3',
    '--num_epoch', '100',
    '--bs', '100',
    '--lr', '1e-4',
]
args, _, _ = parse_args()
run_experiment(args)
" 2>&1 | tee "${LOG_DIR}/shocks_graphmixer_${TS}.log"

echo "[$(date)] #6 GraphMixer done!"

# ===== #7 Static baseline =====
echo "[$(date)] Starting #7 Static baseline on shocks..."
/root/autodl-tmp/anaconda3/envs/py310/bin/python -c "
import sys
sys.path.insert(0, 'TGB')
from modules.model_experiments import run_experiment, parse_args
sys.argv = ['model_experiments.py',
    '--dataset', 'tgbl-hypergraph_synthetic_shocks',
    '--model', 'tgnpl',
    '--memory_name', 'static',
    '--emb_name', 'id',
    '--train_with_fixed_samples',
    '--num_run', '3',
    '--num_epoch', '100',
    '--bs', '100',
    '--lr', '1e-4',
]
args, _, _ = parse_args()
run_experiment(args)
" 2>&1 | tee "${LOG_DIR}/shocks_static_${TS}.log"

echo "[$(date)] #7 Static baseline done!"
echo "================================================"
echo "All shocks experiments completed at $(date)"
echo "================================================"
