 #!/bin/bash
  set -e
  cd "$(dirname "$0")"
  echo "工业链部署"
  echo "CUDA:"
  nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo "无卡"
  source "$(conda info --base)/etc/profile.d/conda.sh" 2>/dev/null && conda activate
  py310 2>/dev/null || true
  pip install -r requirements.txt -q 2>/dev/null || pip install -r requirements.txt
  pip install -e ./TGB/ -q 2>/dev/null || pip install -e ./TGB/
  echo "1-改进 2-原始 o-对比"
  read -p "选: " c
  mkdir -p logs
  TS=$(date +%Y%m%d_%H%M%S)
  cd TGB/examples/linkproppred/general
  run() { local n=$1; shift; nohup python model_experiments.py "$@" >
  ../../../../logs/${n}_${TS}.log 2>&1 & echo "$! $n"; sleep 1; }
  case $c in
  1) run improved --dataset tgbl-hypergraph_synthetic_shocks --model tgnpl
  --memory_name tgnpl --emb_name attn --decoder_name role_gated --message_name
  product_aware --decoder_dropout 0.1 --rank_loss_weight 0.1 --use_inventory
  --train_with_fixed_samples --num_run 3 --num_epoch 100 --gpu 0 ;;
  2) run original --dataset tgbl-hypergraph_synthetic_shocks --model tgnpl
  --memory_name tgnpl --emb_name attn --decoder_name mlp --message_name tgnpl
  --use_inventory --train_with_fixed_samples --num_run 3 --num_epoch 100 --gpu 0 ;;
  o|O) run A_improved --dataset tgbl-hypergraph_synthetic_shocks --model tgnpl
  --memory_name tgnpl --emb_name attn --decoder_name role_gated --message_name
  product_aware --decoder_dropout 0.1 --rank_loss_weight 0.1 --use_inventory
  --train_with_fixed_samples --num_run 3 --num_epoch 100 --gpu 0; run B_original
  --dataset tgbl-hypergraph_synthetic_shocks --model tgnpl --memory_name tgnpl
  --emb_name attn --decoder_name mlp --message_name tgnpl --use_inventory
  --train_with_fixed_samples --num_run 3 --num_epoch 100 --gpu 0 ;;
  esac
  echo "日志: tail -f logs/*.log"