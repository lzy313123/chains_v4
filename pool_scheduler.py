
import subprocess, time, os

PROJECT_DIR = "/root/autodl-tmp/supply-chains-improved"
LOG_DIR = os.path.join(PROJECT_DIR, "logs")
PYTHON = "/root/autodl-tmp/anaconda3/envs/py310/bin/python"

os.chdir(PROJECT_DIR)

def log(msg):
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(os.path.join(LOG_DIR, "pool_scheduler.log"), "a") as f:
        f.write("[%s] %s\n" % (ts, msg))
    print("[%s] %s" % (ts, msg))

def get_pids():
    r = subprocess.run(["pgrep", "-f", "model_experiments"], capture_output=True, text=True)
    return [p for p in r.stdout.strip().split() if p.strip()]

def launch(name, args_list, gpu):
    ts = time.strftime("%Y%m%d_%H%M%S")
    logfile = os.path.join(LOG_DIR, "%s_gpu%d_%s.log" % (name, gpu, ts))
    is_tsc = "--use_tsc" in args_list
    mod = "modules.model_experiments_tsc" if is_tsc else "modules.model_experiments"
    code = ('import os,sys; os.environ["CUDA_VISIBLE_DEVICES"]="%d"; sys.path.insert(0,"TGB"); from %s import run_experiment, parse_args; sys.argv = %s; args,_,_=parse_args(); run_experiment(args)') % (gpu, mod, str(args_list))
    with open(logfile, "w") as lf:
        proc = subprocess.Popen([PYTHON, "-c", code], stdout=lf, stderr=subprocess.STDOUT, cwd=PROJECT_DIR)
    log("  [GPU%d] Launched %s (PID %d)" % (gpu, name, proc.pid))
    return proc

TASKS = [
    ("std_graphmixer", ["model_experiments.py", "--dataset", "tgbl-hypergraph_synthetic_std", "--model", "graphmixer", "--use_inventory", "--num_neighbors", "10", "--time_gap", "10", "--num_layers", "2", "--dropout", "0.1", "--train_with_fixed_samples", "--num_run", "3", "--num_epoch", "100", "--bs", "100", "--lr", "1e-4"]),
]

log("=" * 60)
log("SCHEDULER - waiting for existing, then 1 task left (std_graphmixer)")
log("=" * 60)

log("Existing PIDs: %s" % ",".join(get_pids()) if get_pids() else "none")

# Wait for existing experiments
while True:
    pids = get_pids()
    if not pids:
        break
    log("Waiting for %d experiment(s)..." % len(pids))
    time.sleep(60)

log("All experiments done! Starting final task...")
time.sleep(10)

pending = list(TASKS)
running = {}
while pending or running:
    for gpu in [0, 1]:
        if gpu not in running and pending:
            name, args_list = pending.pop(0)
            proc = launch(name, args_list, gpu)
            running[gpu] = {"name": name, "proc": proc, "start": time.time()}
    for gpu in list(running.keys()):
        e = running[gpu]
        ret = e["proc"].poll()
        if ret is not None:
            el = time.time() - e["start"]
            log("  [GPU%d] %s finished (%.1f min)" % (gpu, e["name"], el/60.0))
            del running[gpu]
    if pending or running:
        time.sleep(30)

log("ALL DONE! Shutting down...")
time.sleep(30)
subprocess.run(["poweroff"], timeout=10)
subprocess.run(["shutdown", "-h", "now"], timeout=10)
