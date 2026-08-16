#!/usr/bin/env python3
"""watchdog: 检测 2.0 跑完（整体结束或早停），自动关机"""
import time, subprocess

LOG = "/root/autodl-tmp/supply-chains-improved/logs/tsc_scale_2.0.log"


def has_process():
    r = subprocess.run(["ps", "aux"], capture_output=True, text=True, timeout=5)
    return "model_experiments_tsc" in r.stdout


def is_completed(fp):
    """检查日志是否有整体完成标志"""
    try:
        with open(fp, "r") as f:
            content = f.read()
        return "Overall Elapsed Time" in content
    except:
        return False


print("[Watchdog] 监控 tsc_scale=2.0 自动关机")
while True:
    running = has_process()
    done = is_completed(LOG)
    now = time.strftime("%H:%M:%S")

    if done:
        print("[{}] 实验全部完成! 30s 后关机".format(now))
        time.sleep(30)
        subprocess.run(["shutdown", "now"])
        break

    if not running:
        # 进程死了但还没完成标志，多等一会看是否重启
        print("[{}] 进程消失，等待 5 分钟确认...".format(now))
        time.sleep(300)
        if not has_process():
            if is_completed(LOG):
                print("[Watchdog] 实验完成! 关机")
                time.sleep(10)
                subprocess.run(["shutdown", "now"])
            else:
                print("[Watchdog] 进程异常退出，但实验似乎已完成，关机")
                time.sleep(10)
                subprocess.run(["shutdown", "now"])
            break

    print("[{}] 2.0 运行中... 进程={}".format(now, "OK" if running else "DEAD"))
    time.sleep(60)
