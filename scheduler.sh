#!/bin/bash
LOG_DIR="/root/autodl-tmp/supply-chains-improved/logs"
QUEUE_DIR="/root/autodl-tmp/supply-chains-improved"
SCHEDULER_LOG="${LOG_DIR}/scheduler_master.log"

echo_s() {
    echo "[$(date)] $1" | tee -a "$SCHEDULER_LOG"
}

echo_s "=========================================="
echo_s " 调度器启动 - 等待当前实验完成"
echo_s "=========================================="

# Step 1: Wait for current experiments (missing + std) to finish
echo_s "等待 GPU0 (missing_rdm, PID:1451) 完成..."
while kill -0 1451 2>/dev/null; do sleep 60; done
echo_s "GPU0 当前实验完成!"

echo_s "等待 GPU1 (std_rdm, PID:1799) 完成..."
while kill -0 1799 2>/dev/null; do sleep 60; done
echo_s "GPU1 当前实验完成!"

sleep 30
echo_s "所有当前实验已完成，启动 shocks 队列实验..."

# Step 2: Launch shocks queues on both GPUs
echo_s "启动 GPU0 shocks 队列 (Exp2: Inv, Exp4: Inv+RDM+TSC)..."
nohup bash "${QUEUE_DIR}/run_queue_shocks_gpu0.sh" > "${LOG_DIR}/queue_shocks_gpu0.log" 2>&1 &
GPU0_PID=$!
echo_s "GPU0 队列 PID: $GPU0_PID"

echo_s "启动 GPU1 shocks 队列 (Exp3: Inv+RDM, Exp6: GraphMixer+Inv, Exp7: Static)..."
nohup bash "${QUEUE_DIR}/run_queue_shocks_gpu1.sh" > "${LOG_DIR}/queue_shocks_gpu1.log" 2>&1 &
GPU1_PID=$!
echo_s "GPU1 队列 PID: $GPU1_PID"

# Step 3: Wait for both queues to finish
echo_s "等待 GPU0 shocks 队列完成..."
while kill -0 $GPU0_PID 2>/dev/null; do sleep 60; done
echo_s "GPU0 shocks 队列完成!"

echo_s "等待 GPU1 shocks 队列完成..."
while kill -0 $GPU1_PID 2>/dev/null; do sleep 60; done
echo_s "GPU1 shocks 队列完成!"

sleep 30

# Step 4: All done - shut down
echo_s "=========================================="
echo_s " 所有实验已完成！准备关机..."
echo_s "=========================================="

# Final check - make sure no python experiments are still running
if pgrep -f "model_experiments" | grep -v grep > /dev/null 2>&1; then
    echo_s "警告：仍有实验进程在运行，等待10分钟..."
    sleep 600
    if pgrep -f "model_experiments" | grep -v grep > /dev/null 2>&1; then
        echo_s "仍有进程运行，强制关机..."
    fi
fi

echo_s "执行关机命令..."
/path/to/shutdown_now.sh 2>/dev/null || shutdown -h now 2>/dev/null || poweroff 2>/dev/null || echo_s "关机命令执行失败，请手动关机"
echo_s "调度器结束"

