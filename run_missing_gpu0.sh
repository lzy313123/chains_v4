#!/bin/bash
cd /root/autodl-tmp/supply-chains-improved
LOG_DIR="logs"
PYTHON="/root/autodl-tmp/anaconda3/envs/py310/bin/python"

run_exp() {
    local gpu=$1
    local name=$2
    local ts=$(date +%Y%m%d_%H%M%S)
    local logfile="${LOG_DIR}/${name}_gpu${gpu}_${ts}.log"
    echo "[$(date)] Starting: $name on GPU $gpu"
    $PYTHON -c "
import os,sys; os.environ['CUDA_VISIBLE_DEVICES']='$gpu'; sys.path.insert(0,'TGB')
from modules.model_experiments import run_experiment, parse_args
sys.argv = $3
args,_,_=parse_args(); run_experiment(args)
" > "$logfile" 2>&1
    echo "[$(date)] Finished: $name (GPU $gpu)"
    sleep 5
}

# ============ GPU 0: missing dataset ============
echo "[$(date)] ===== GPU0: missing experiments ====="

# 补跑 Exp 3: SC-TGN + Inventory + RDM
run_exp 0 "missing_rdm" '["model_experiments.py","--dataset","tgbl-hypergraph_synthetic_missing","--model","tgnpl","--memory_name","tgnpl","--emb_name","attn","--use_inventory","--use_role_memory","--role_mem_alpha","0.9","--role_mem_tau","10.0","--role_mem_dropout","0.1","--role_mem_scale","0.05","--train_with_fixed_samples","--num_run","3","--num_epoch","100","--bs","100","--lr","1e-4"]'

# Exp 4: SC-TGN + Inventory + RDM + TSC
run_exp 0 "missing_tsc" '["model_experiments.py","--dataset","tgbl-hypergraph_synthetic_missing","--model","tgnpl","--memory_name","tgnpl","--emb_name","attn","--use_inventory","--use_role_memory","--use_tsc","--tsc_scale","0.5","--role_mem_alpha","0.9","--role_mem_tau","10.0","--role_mem_dropout","0.1","--role_mem_scale","0.05","--train_with_fixed_samples","--num_run","3","--num_epoch","100","--bs","100","--lr","1e-4"]'

# Exp 6: SC-GraphMixer + Inventory
run_exp 0 "missing_graphmixer" '["model_experiments.py","--dataset","tgbl-hypergraph_synthetic_missing","--model","graphmixer","--use_inventory","--num_neighbors","10","--time_gap","10","--num_layers","2","--dropout","0.1","--train_with_fixed_samples","--num_run","3","--num_epoch","100","--bs","100","--lr","1e-4"]'

# Exp 7: Static baseline
run_exp 0 "missing_static" '["model_experiments.py","--dataset","tgbl-hypergraph_synthetic_missing","--model","tgnpl","--memory_name","static","--emb_name","id","--train_with_fixed_samples","--num_run","3","--num_epoch","100","--bs","100","--lr","1e-4"]'

echo "[$(date)] ===== GPU0 MISSING ALL DONE ====="
echo "DONE_GPU0"
