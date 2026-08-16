
import json, os, glob
from collections import defaultdict
srcdir = "/root/autodl-tmp/supply-chains-improved/TGB/modules/saved_results"
results = defaultdict(lambda: defaultdict(list))
for f in glob.glob(srcdir + "/*.json"):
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
    results[key][data].append(mrr)

print("%-20s %-18s %-18s %-18s" % ("Experiment", "shocks", "missing", "std"))
print("-" * 78)
for key in ["Inv(baseline)", "Inv+RDM", "Inv+RDM+TSC", "GraphMixer+Inv", "Static"]:
    vs = results[key].get("shocks", [])
    vm = results[key].get("missing", [])
    vd = results[key].get("std", [])
    sv = "%druns avg=%.3f" % (len(vs), sum(vs)/len(vs)) if vs else "-"
    mv = "%druns avg=%.3f" % (len(vm), sum(vm)/len(vm)) if vm else "-"
    dv = "%druns avg=%.3f" % (len(vd), sum(vd)/len(vd)) if vd else "-"
    print("%-20s %-18s %-18s %-18s" % (key, sv, mv, dv))
