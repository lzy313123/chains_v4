# chains_v4 — 供应链超边链路预测（改进三元关系特异性校准 TSC v4）

供应链交易链路预测与规模预测：将供应商—采购商—产品—时间建模为时序超边，采用
SC-TGN + 库存模块（Inventory）+ 角色感知双记忆（RDM）+ 改进的三元关系特异性校准（TSC v4）。

基于 AAAI 2025 论文 *Learning Production Functions for Supply Chains with Graph
Neural Networks*（Chang et al.）的代码框架（含 TGB / TGB_Baselines），并在此之上扩展。

## 改进的 TSC（v4）

针对原 TSC 仅用成对关系差值、且特征恒非正的缺陷，v4 从四个互补角度刻画完整三元关系
相对成对分解与网络边际结构的特异性（实现见 `TGB/modules/role_memory_tsc_v4.py`）：

| 特征 | 公式 | 作用 |
|------|------|------|
| 关系专属度 | e = max(c_sbp/c_sb, c_sbp/c_sp, c_sbp/c_bp) | 产品在该供需关系中的主导份额 |
| 相对新鲜度 | f = r_sbp / max(r_sb, r_sp, r_bp) | 三元关系相对成对关系的活跃程度 |
| 时间衰减金额份额 | a = w_sbp / w_sb（EMA 平滑） | 近期金额占比，避免冲击订单永久污染 |
| 超期望共现 | p = log(1+c_sbp) − log(1+deg_s·deg_d·deg_p/T²) | 是否显著超出随机共现 |

## 运行

### 标准 / 冲击 / 缺失数据集（v4）

```bash
cd TGB/modules
export WANDB_MODE=offline
python model_experiments_tsc_v4.py \
  --dataset tgbl-hypergraph_synthetic_shocks \
  --model tgnpl --memory_name tgnpl --emb_name attn \
  --use_inventory --use_role_memory --use_tsc --tsc_scale 0.5 \
  --role_mem_alpha 0.9 --role_mem_tau 10.0 --role_mem_dropout 0.1 --role_mem_scale 0.05 \
  --train_with_fixed_samples --num_run 3 --num_epoch 100 --bs 100 --lr 1e-4
```

`--dataset` 可替换为 `tgbl-hypergraph_synthetic_std` / `tgbl-hypergraph_synthetic_missing`。

## 结果（3 次运行，均值±标准差）

| 模型 | std MRR | std RMSE | missing MRR | missing RMSE | shocks MRR | shocks RMSE |
|---|---|---|---|---|---|---|
| SC-TGN + Inv | 0.382±0.012 | 0.462±0.032 | 0.368±0.024 | 0.472±0.076 | 0.430±0.010 | 0.356±0.003 |
| + RDM | 0.541±0.003 | 0.366±0.016 | 0.499±0.008 | 0.397±0.010 | 0.493±0.009 | 0.453±0.017 |
| + RDM + TSC v4 | **0.544±0.002** | **0.364±0.007** | **0.501±0.007** | **0.400±0.009** | **0.510±0.010** | 0.431±0.019 |
| GraphMixer + Inv | 0.383±0.010 | 0.573±0.019 | 0.350±0.018 | 0.608±0.008 | 0.346±0.026 | 0.665±0.099 |
| Static Memory | 0.440±0.000 | 0.661±0.015 | 0.442±0.001 | 0.616±0.039 | 0.409±0.001 | 0.674±0.054 |

## 主要代码

- `TGB/modules/role_memory_tsc_v4.py` — RDM + 改进 TSC 四特征实现
- `TGB/modules/model_experiments_tsc_v4.py` — v4 训练 / 评估入口
- `TGB/modules/role_memory.py` — RDM 基础版
- `synthetic_data/` — SupplySim 合成数据集

## 引用

```bibtex
@inproceedings{chang2025supplychain,
  author  = {Serina Chang and Zhiyin Lin and Benjamin Yan and Swapnil Bembde and Qi Xiu and Chi Heem Wong and Yu Qin and Frank Kloster and Alex Luo and Raj Palleti and Jure Leskovec},
  title   = {Learning Production Functions for Supply Chains with Graph Neural Networks},
  booktitle = {Proceedings of the 39th Annual AAAI Conference on Artificial Intelligence},
  year    = {2025},
}
```

