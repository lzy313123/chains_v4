# run_sim.py 放在项目根目录
from TGB.modules.synthetic_data import *
import os

dataset_name = "ss-std"
num_timesteps = 200

# 1. 生成静态产品/厂商网络
firms, products, prod_graph, firm2prods, prod2firms, inputs2supplier = generate_static_graphs(seed=0)
firm2idx = {f:i for i,f in enumerate(firms)}
prod2idx = {p:i for i,p in enumerate(products)}

# 2. 生成供需时序
demand_schedule = generate_demand_schedule(num_timesteps, prod_graph, prod2firms, seed=0)
exog_schedule = generate_exog_schedule_with_shocks(num_timesteps, prod_graph, prod2firms, seed=0)

# 3. 初始化库存订单
inventories, curr_orders, exog_supp = generate_initial_conditions(firms, products, prod_graph, prod2firms)

# 4. 仿真交易
tx_df = generate_transactions(
    num_timesteps, inventories, curr_orders, exog_supp,
    firms, products, firm2idx, prod2idx,
    prod_graph, firm2prods, prod2firms, inputs2supplier,
    exog_schedule=exog_schedule, demand_schedule=demand_schedule,
    gamma=0.8, seed=0, debug=False
)

# 【核心修复】重命名列匹配register_hypergraph读取规范
tx_df = tx_df.rename(columns={
    "supplier_id": "supplier_t",
    "buyer_id": "buyer_t",
    "product_id": "product_hs",
    "time": "ts"
})

# 保存标准文件
out_path = f"./TGB/tgb/datasets/{dataset_name}/{dataset_name}_transactions.csv"
os.makedirs(f"./TGB/tgb/datasets/{dataset_name}", exist_ok=True)
tx_df.to_csv(out_path, index=False)
print(f"仿真数据生成完成：{out_path}")
print("CSV字段：", list(tx_df.columns))