import os, sys
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
sys.path.insert(0, "TGB")
from modules.model_experiments import run_experiment, parse_args
sys.argv = ["model_experiments.py",
    "--dataset", "tgbl-hypergraph_synthetic_shocks",
    "--model", "tgnpl",
    "--memory_name", "static",
    "--emb_name", "id",
    "--train_with_fixed_samples",
    "--num_run", "3",
    "--num_epoch", "100",
    "--bs", "100",
    "--lr", "1e-4",
]
args, _, _ = parse_args()
run_experiment(args)
