#!/bin/bash
echo "[GPU0 waiter] Started at $(date)"
echo "[GPU0 waiter] Waiting for GraphMixer (launch_graphmixer) to finish..."
while pgrep -f "launch_graphmixer" > /dev/null 2>&1; do
    sleep 60
done
echo "[GPU0 waiter] GraphMixer done at $(date)! Starting GPU0 queue..."
cd /root/autodl-tmp/supply-chains-improved
nohup bash run_queue_gpu0.sh > logs/queue_gpu0_master.log 2>&1 &
echo "[GPU0 waiter] Queue launched!"
