#!/root/autodl-tmp/anaconda3/envs/py310/bin/python
import subprocess,time,os
L="/root/autodl-tmp/supply-chains-improved/logs"
V="/root/autodl-tmp/supply-chains-improved/TGB/examples/linkproppred/general/visualize_results.py"
P="/root/autodl-tmp/anaconda3/envs/py310/bin/python"
S="/root/autodl-tmp/supply-chains-improved/TGB/modules/saved_results"
O="/root/autodl-tmp/supply-chains-improved/viz_results"
def log(m):
  with open(L+"/viz_monitor.log","a") as lf:
    lf.write(time.strftime("[%Y-%m-%d %H:%M:%S] ")+m+"\n")
  print(m)
log("Started, waiting for experiments...")
while True:
  r=subprocess.run(["pgrep","-f","model_experiments"],capture_output=True,text=True)
  p=[p for p in r.stdout.strip().split() if p.strip()]
  if not p: break
  log("Running: "+",".join(p))
  time.sleep(60)
log("Done! Running viz...")
time.sleep(30)
for label,ds in [("shocks","tgbl-hypergraph_synthetic_shocks"),("missing","tgbl-hypergraph_synthetic_missing"),("std","tgbl-hypergraph_synthetic_std")]:
  log("Viz: "+label)
  tmp=S+"_tmp_"+label
  subprocess.run(["rm","-rf",tmp])
  subprocess.run(["mkdir","-p",tmp])
  for f in os.listdir(S):
    if ds in f: subprocess.run(["cp",S+"/"+f,tmp+"/"])
  out=O+"/"+label
  subprocess.run(P+" "+V+" --input_dir "+tmp+" --out_dir "+out+" --baseline SC-TGN-Plus-Inventory",shell=True,timeout=300)
  subprocess.run(["rm","-rf",tmp])
log("Combined viz...")
subprocess.run(P+" "+V+" --input_dir "+S+" --out_dir "+O+"/combined --baseline SC-TGN-Plus-Inventory",shell=True,timeout=300)
log("ALL DONE! Shutdown...")
subprocess.run(["poweroff"],timeout=10)
