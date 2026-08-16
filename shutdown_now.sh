#!/bin/bash
LOG_DIR="/root/autodl-tmp/supply-chains-improved/logs"
echo "[$(date)] 准备关机..." >> "${LOG_DIR}/shutdown.log"
# AutoDL shutdown via API or direct poweroff
shutdown -h now 2>&1 | tee -a "${LOG_DIR}/shutdown.log"

