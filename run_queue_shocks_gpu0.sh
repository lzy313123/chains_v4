#!/bin/bash
cd /root/autodl-tmp/supply-chains-improved
LOG_DIR="logs"
PYTHON="/root/autodl-tmp/anaconda3/envs/py310/bin/python"

run_exp() {
    local name=$1
    local ts=$(date +%Y%m%d_%H%M%S)
    local logfile="${LOG_DIR}/${name}_gpu0_${ts}.log"
    echo "[$(date)] Starting: $name (GPU 0)"
    $PYTHON -c "
import os, sys
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
sys.path.insert(0, 'TGB')
from modules.model_experiments import run_experiment, parse_args
sys.argv = ${2}
args, _, _ = parse_args()
run_experiment(args)
" > "$logfile" 2>&1
    echo "[$(date)] Finished: $name"
    sleep 5
}

echo "[$(date)] ===== GPU0: SHOCKS ablation experiments ====="

# Exp 2: SC-TGN + Inventory (baseline, no RDM/TSC)
run_exp "shocks_inv" '["model_experiments.py","--dataset","tgbl-hypergraph_synthetic_shocks","--model","tgnpl","--memory_name","tgnpl","--emb_name","attn","--use_inventory","--train_with_fixed_samples","--num_run","3","--num_epoch","100","--bs","100","--lr","1e-4"]'

# Exp 4: SC-TGN + Inventory + RDM + TSC
run_exp "shocks_tsc" '["model_experiments_tsc.py","--dataset","tgbl-hypergraph_synthetic_shocks","--model","tgnpl","--memory_name","tgnpl","--emb_name","attn","--use_inventory","--use_role_memory","--use_tsc","--tsc_scale","0.5","--role_mem_alpha","0.9","--role_mem_tau","10.0","--role_mem_dropout","0.1","--role_mem_scale","0.05","--train_with_fixed_samples","--num_run","3","--num_epoch","100","--bs","100","--lr","1e-4"]'

echo "[$(date)] ===== GPU0 SHOCKS ALL DONE ====="
echo "CHECK_GPU0_DONE"

