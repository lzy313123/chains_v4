
import json, os, glob
srcdir = "/root/autodl-tmp/supply-chains-improved/TGB/modules/saved_results"
counts = {}
for f in glob.glob(srcdir + "/*.json"):
    d = json.load(open(f))
    model = d.get("model","")
    rm = d.get("use_role_memory",False)
    tsc = d.get("use_tsc",False)
    mem = d.get("memory_name","")
    if model == "GRAPHMIXER": key = "GraphMixer"
    elif mem == "static": key = "Static"
    elif tsc: key = "TSC(RDM+TSC)"
    elif rm: key = "RDM(no TSC)"
    else: key = "baseline(Inv)"
    data = d.get("data","").replace("tgbl-hypergraph_synthetic_","")
    ds = data or "unknown"
    if ds not in counts: counts[ds] = {}
    counts[ds][key] = counts[ds].get(key, 0) + 1
for ds in sorted(counts.keys()):
    print(ds + ":")
    for k, v in sorted(counts[ds].items()):
        print("  %s: %d runs" % (k, v))
