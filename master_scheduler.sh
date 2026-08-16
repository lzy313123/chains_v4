#!/bin/bash
LOG_DIR="/root/autodl-tmp/supply-chains-improved/logs"
QUEUE_DIR="/root/autodl-tmp/supply-chains-improved"
MASTER_LOG="${LOG_DIR}/master_scheduler.log"

echo "[$(date)] ==== Master Scheduler: Launching missing & std queues ====" >> "$MASTER_LOG"

# Launch GPU0 queue (missing) in background
nohup bash "${QUEUE_DIR}/run_missing_gpu0.sh" > "${LOG_DIR}/queue_missing_gpu0.log" 2>&1 &
GPU0_PID=$!
echo "[$(date)] GPU0 (missing) started, PID=$GPU0_PID" >> "$MASTER_LOG"

sleep 10

# Launch GPU1 queue (std) in background
nohup bash "${QUEUE_DIR}/run_std_gpu1.sh" > "${LOG_DIR}/queue_std_gpu1.log" 2>&1 &
GPU1_PID=$!
echo "[$(date)] GPU1 (std) started, PID=$GPU1_PID" >> "$MASTER_LOG"

# Wait for both queues to finish
echo "[$(date)] Waiting for GPU0 (missing)..." >> "$MASTER_LOG"
while kill -0 $GPU0_PID 2>/dev/null; do sleep 60; done
echo "[$(date)] GPU0 queue done!" >> "$MASTER_LOG"

echo "[$(date)] Waiting for GPU1 (std)..." >> "$MASTER_LOG"
while kill -0 $GPU1_PID 2>/dev/null; do sleep 60; done
echo "[$(date)] GPU1 queue done!" >> "$MASTER_LOG"

sleep 30

# Final check
if pgrep -f "model_experiments" | grep -v grep > /dev/null 2>&1; then
    echo "[$(date)] WARNING: still have running experiments, waiting..." >> "$MASTER_LOG"
    sleep 300
fi

echo "[$(date)] ===== ALL DONE! SHUTTING DOWN... =====" >> "$MASTER_LOG"
poweroff

