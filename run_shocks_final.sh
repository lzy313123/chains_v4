#!/bin/bash
cd /root/autodl-tmp/supply-chains-improved
LOG_DIR="logs"
PYTHON="/root/autodl-tmp/anaconda3/envs/py310/bin/python"

echo "[$(date)] ===== Starting remaining shocks experiments ====="

# Exp 2: SC-TGN + Inventory on GPU0
echo "[$(date)] Starting Exp2: SC-TGN+Inventory on GPU0"
nohup $PYTHON -c "
import os,sys; os.environ['CUDA_VISIBLE_DEVICES']='0'; sys.path.insert(0,'TGB')
from modules.model_experiments import run_experiment, parse_args
sys.argv = ['model_experiments.py','--dataset','tgbl-hypergraph_synthetic_shocks','--model','tgnpl','--memory_name','tgnpl','--emb_name','attn','--use_inventory','--train_with_fixed_samples','--num_run','3','--num_epoch','100','--bs','100','--lr','1e-4']
args,_,_=parse_args(); run_experiment(args)
" > ${LOG_DIR}/shocks_inv_gpu0_$(date +%Y%m%d_%H%M%S).log 2>&1 &
PID0=$!
echo "Exp2 PID: $PID0"

sleep 5

# Exp 3: SC-TGN + Inventory + RDM on GPU1
echo "[$(date)] Starting Exp3: SC-TGN+Inventory+RDM on GPU1"
nohup $PYTHON -c "
import os,sys; os.environ['CUDA_VISIBLE_DEVICES']='1'; sys.path.insert(0,'TGB')
from modules.model_experiments import run_experiment, parse_args
sys.argv = ['model_experiments_tsc.py','--dataset','tgbl-hypergraph_synthetic_shocks','--model','tgnpl','--memory_name','tgnpl','--emb_name','attn','--use_inventory','--use_role_memory','--role_mem_alpha','0.9','--role_mem_tau','10.0','--role_mem_dropout','0.1','--role_mem_scale','0.05','--train_with_fixed_samples','--num_run','3','--num_epoch','100','--bs','100','--lr','1e-4']
args,_,_=parse_args(); run_experiment(args)
" > ${LOG_DIR}/shocks_rdm_gpu1_$(date +%Y%m%d_%H%M%S).log 2>&1 &
PID1=$!
echo "Exp3 PID: $PID1"

echo "[$(date)] Both experiments launched! GPU0=$PID0 GPU1=$PID1"

# Wait for both
echo "[$(date)] Waiting for Exp2 (PID $PID0)..."
while kill -0 $PID0 2>/dev/null; do sleep 60; done
echo "[$(date)] Exp2 done!"

echo "[$(date)] Waiting for Exp3 (PID $PID1)..."
while kill -0 $PID1 2>/dev/null; do sleep 60; done
echo "[$(date)] Exp3 done!"

# Final check
sleep 30
if pgrep -f "model_experiments" | grep -v grep > /dev/null 2>&1; then
    echo "[$(date)] WARNING: experiments still running, waiting 5 more min..."
    sleep 300
fi

echo "[$(date)] ===== ALL DONE! Shutting down... ====="
poweroff
