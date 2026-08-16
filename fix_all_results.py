
import json, os, glob

for srcdir in [
    "/root/autodl-tmp/supply-chains-improved/TGB/modules/saved_results",
    "/root/autodl-tmp/supply-chains-improved/TGB/examples/linkproppred/general/saved_results_bak",
    "/root/autodl-tmp/supply-chains-improved/TGB/examples/linkproppred/general/saved_results_old",
]:
    for fpath in glob.glob(os.path.join(srcdir, "*.json")):
        if not fpath.endswith(".json"): continue
        fname = os.path.basename(fpath)
        with open(fpath) as f:
            d = json.load(f)
        changed = False
        has_rolemem = "rolemem-True" in fname and "rolemem-False" not in fname
        has_tsc = "tsc-True" in fname
        has_inventory = "_True_" in fname and "False_" not in fname
        
        if "decoder_name" not in d:
            d["decoder_name"] = d.get("decoder_name", "mlp")
            d["message_name"] = d.get("message_name", "tgnpl")
            d["emb_name"] = d.get("emb_name", "attn")
            d["memory_name"] = d.get("memory_name", "tgnpl")
            d["use_inventory"] = has_inventory
            d["rank_loss_weight"] = d.get("rank_loss_weight", 0.0)
            changed = True
        if has_rolemem and "use_role_memory" not in d:
            d["use_role_memory"] = True
            changed = True
        if has_tsc and "use_tsc" not in d:
            d["use_tsc"] = True
            changed = True
        if changed:
            with open(fpath, "w") as f:
                json.dump(d, f, indent=2)
            print("Fixed %s" % fpath.split("/")[-1][:60])
