#!/usr/bin/env python3
"""AutoDL 实验监控 — 双实验版"""
import time, re, os, subprocess

LOG_DIR = "/root/autodl-tmp/supply-chains-improved/logs/"

def get(fp):
    try:
        with open(fp, "r", errors="replace") as f:
            return f.readlines()
    except:
        return []

def get_tqdm(lines):
    for l in reversed(lines):
        if "%|" in l:
            return l
    return ""

def parse_tqdm(line):
    r = {"pct": "--", "batch": "--", "speed": "--"}
    if not line:
        return r
    m = re.search(r"(\d+)%", line)
    if m:
        r["pct"] = m.group(1) + "%"
    m = re.search(r"(\d+)/(\d+)", line)
    if m:
        r["batch"] = m.group(1) + "/" + m.group(2)
    m = re.search(r"([\d.]+)s/it", line)
    if m:
        r["speed"] = m.group(1) + "s/it"
    return r

def main():
    while True:
        try:
            os.system("clear")
            try:
                r = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu", "--format=csv,noheader"], capture_output=True, text=True, timeout=5)
                gpu = r.stdout.strip()
            except:
                gpu = "N/A"

            print("=" * 55)
            print("  TSC Scale 消融实验  {}".format(time.strftime("%H:%M:%S")))
            print("  GPU: {}".format(gpu))
            print("-" * 55)
            print("  {:<14} {:<20} {:<20}".format("指标", "tsc_scale=1.0", "tsc_scale=2.0"))
            print("-" * 55)

            all_data = {}
            for scale in ["1.0", "2.0"]:
                fp = LOG_DIR + "tsc_scale_" + scale + ".log"
                lines = get(fp)
                n = len(lines)
                run_num = "--"; epoch_num = "--"
                latest_mrr = "--"; latest_rmse = "--"
                for l in lines:
                    m = re.search(r"Run:\s*(\d+)", l)
                    if m: run_num = m.group(1)
                    m = re.search(r"Epoch:\s*(\d+)", l)
                    if m: epoch_num = m.group(1)
                for l in reversed(lines):
                    m = re.search(r"Validation mrr: ([\d.]+), RMSE: ([\d.]+)", l)
                    if m and latest_mrr == "--":
                        latest_mrr = m.group(1)
                        latest_rmse = m.group(2)
                        break
                tqdm_line = get_tqdm(lines)
                tqdm = parse_tqdm(tqdm_line)
                err_count = sum(1 for l in lines if "Traceback" in l or "Error:" in l)
                all_data[scale] = {
                    "run": run_num, "epoch": epoch_num, "pct": tqdm["pct"],
                    "batch": tqdm["batch"], "speed": tqdm["speed"],
                    "mrr": latest_mrr, "rmse": latest_rmse,
                    "errors": str(err_count), "lines": str(n),
                }

            d1, d2 = all_data["1.0"], all_data["2.0"]
            for rn, v1, v2 in [
                ("Status", "Run" if d1["run"]!="--" else "...", "Run" if d2["run"]!="--" else "..."),
                ("Run", d1["run"], d2["run"]),
                ("Epoch", d1["epoch"], d2["epoch"]),
                ("Batch%", d1["pct"], d2["pct"]),
                ("Speed", d1["speed"], d2["speed"]),
                ("Val MRR", d1["mrr"], d2["mrr"]),
                ("Val RMSE", d1["rmse"], d2["rmse"]),
                ("Errors", d1["errors"], d2["errors"]),
            ]:
                print("  {:<14} {:<20} {:<20}".format(rn, v1, v2))

            print("=" * 55)
            print("  Ctrl+C 退出")
        except KeyboardInterrupt:
            print("\n退出。"); break
        except Exception as e:
            print("\n  错误: {}".format(e))
        time.sleep(15)

if __name__ == "__main__":
    main()
