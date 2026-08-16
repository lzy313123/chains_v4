#!/bin/bash
cd /root/autodl-tmp/supply-chains-improved
echo "[$(date)] Waiting for current Static (PID:$(pgrep -f launch_static)) to finish..."
while pgrep -f launch_static > /dev/null; do sleep 30; done
echo "[$(date)] Static done! Starting queue on GPU 1..."
nohup bash run_queue_gpu1.sh > logs/queue_gpu1_master.log 2>&1 &
echo "Queue PID: $!"
