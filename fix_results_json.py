#!/root/autodl-tmp/anaconda3/envs/py310/bin/python
"""Fix: inject corrected labels into results.json files based on filename patterns"""
import json, os, glob

srcdir = "/root/autodl-tmp/supply-chains-improved/TGB/modules/saved_results"

for fpath in glob.glob(os.path.join(srcdir, "*.json")):
    fname = os.path.basename(fpath)
    with open(fpath) as f:
        d = json.load(f)

    changed = False

    # Detect from filename
    has_rolemem = "rolemem-True" in fname and "rolemem-False" not in fname
    has_tsc = "tsc-True" in fname
    has_inventory = "_True_" in fname and "False_" not in fname

    # Check if JSON is from model_experiments_tsc.py (missing decoder fields)
    if "decoder_name" not in d:
        # Fill in defaults for TSC module
        d["decoder_name"] = "mlp"
        d["message_name"] = "tgnpl"
        d["emb_name"] = "attn"
        d["memory_name"] = "tgnpl"
        d["use_inventory"] = has_inventory
        d["rank_loss_weight"] = 0.0
        changed = True

    # Add use_role_memory if detectable from filename but missing in JSON
    if has_rolemem and "use_role_memory" not in d:
        d["use_role_memory"] = True
        changed = True

    # Add use_tsc if detectable from filename but missing in JSON
    if has_tsc and "use_tsc" not in d:
        d["use_tsc"] = True
        changed = True

    if changed:
        with open(fpath, "w") as f:
            json.dump(d, f, indent=2)
        print("Fixed: %s" % fname)

print("\nDone fixing results.json files")
