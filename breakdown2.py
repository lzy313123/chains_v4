
import json, os, glob
results = {}
for f in glob.glob("/root/autodl-tmp/supply-chains-improved/TGB/modules/saved_results/*.json"):
    d = json.load(open(f))
    rm = d.get("use_role_memory", False) or ("rolemem-True" in f and "rolemem-False" not in f)
    tsc = d.get("use_tsc", False) or "tsc-True" in f
    model = d.get("model", "")
    mem = d.get("memory_name", "")
    data = d.get("data", "").replace("tgbl-hypergraph_synthetic_", "")
    mrr = d.get("test mrr")
    if mrr is None: continue
    if model == "GRAPHMIXER": key = "GraphMixer+Inv"
    elif mem == "static": key = "Static"
    elif tsc: key = "Inv+RDM+TSC"
    elif rm: key = "Inv+RDM"
    else: key = "Inv(baseline)"
    k = (key, data)
    if k not in results: results[k] = []
    results[k].append(mrr)

for key in ["Inv(baseline)", "Inv+RDM", "Inv+RDM+TSC", "GraphMixer+Inv", "Static"]:
    row = [key]
    for ds in ["shocks", "missing", "std"]:
        vals = results.get((key, ds), [])
        if vals:
            avg = sum(vals) / len(vals)
            row.append("%druns %.3f" % (len(vals), avg))
        else:
            row.append("-")
    print("%-20s %-15s %-15s %-15s" % tuple(row))
