
import subprocess, time, os

PYTHON = "/root/autodl-tmp/anaconda3/envs/py310/bin/python"
LOG_DIR = "/root/autodl-tmp/supply-chains-improved/logs"
PROJECT_DIR = "/root/autodl-tmp/supply-chains-improved"

ts = time.strftime("%Y%m%d_%H%M%S")
logfile = os.path.join(LOG_DIR, "std_tsc_gpu0_%s.log" % ts)

code = (
    'import os,sys; '
    'os.environ["CUDA_VISIBLE_DEVICES"]="0"; '
    'sys.path.insert(0,"TGB"); '
    'from modules.model_experiments_tsc import run_experiment, parse_args; '
    'sys.argv = ["model_experiments.py","--dataset","tgbl-hypergraph_synthetic_std",'
    '"--model","tgnpl","--memory_name","tgnpl","--emb_name","attn",'
    '"--use_inventory","--use_role_memory","--use_tsc","--tsc_scale","0.5",'
    '"--role_mem_alpha","0.9","--role_mem_tau","10.0",'
    '"--role_mem_dropout","0.1","--role_mem_scale","0.05",'
    '"--train_with_fixed_samples","--num_run","3","--num_epoch","100",'
    '"--bs","100","--lr","1e-4"]; '
    'args,_,_=parse_args(); run_experiment(args)'
)

with open(logfile, "w") as lf:
    proc = subprocess.Popen([PYTHON, "-c", code], stdout=lf, stderr=subprocess.STDOUT, cwd=PROJECT_DIR)

print("Launched std_tsc on GPU0, PID: %d" % proc.pid)
print("Log: %s" % logfile)
