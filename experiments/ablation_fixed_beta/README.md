# 固定感染率 β 消融实验

## 实验目标
- 验证节点级 SIRS 模型中「β 由坐标与图消息动态预测」这一设计是否真的有必要。
- 将感染率改成全局常数，只保留图结构与可学习的恢复/免疫丢失参数，观察模型拟合能力的下降幅度。

## 核心逻辑
1. `run.py` 通过 `src/experiments/sirs_variant.run_sirs_variant` 统一入口加载 `RichmondFullData.CSV`，构建逐节点逐年的事件张量。
2. 使用 `src/node_sirs.data.build_radius_graph` 以内半径 `--radius`（默认 120 米）的圆邻域生成无向图，作为感染压力的传播路径。
3. 训练阶段调用 `train_node_sirs`，但在配置中将
   - `beta_mode="global_fixed"`
   - `fixed_beta=--beta`
   从而把所有节点、所有时间步的感染率都锁定为同一个标量，仅靠图结构带来的感染压力总和来驱动流行。
4. 训练 600 轮（可调），loss 为事件概率与观测二元标签的 BCE。训练完毕后使用 `export_training_artifacts` 写出概率表、边流量以及模型权重。

## 运行方式
```bash
cd experiments/ablation_fixed_beta
python run.py \
  --csv_path ../../RichmondFullData.CSV \
  --radius 120 \
  --beta 0.2 \
  --epochs 600
```
关键参数：
- `--beta`：设定常数感染强度。
- `--radius`：控制半径图的连边密度。
- 其余超参（学习率、权重衰减、阈值）与主干实验保持一致，便于公平对比。

## 输出说明
- `out/node_infection_probabilities.csv`：每个节点各年度的事件概率/潜在感染概率、首次超过阈值的年份等核心指标。
- `out/top_transmission_edges.csv`：根据感染概率乘积估计的高流量边，仅用于半径图版本。
- `out/loss_history.json` 与 `out/model_metadata.json`：记录了固定 β 的取值、γ/ω 估计、半径及训练轮次。
- `out/node_sirs_model.pt`：可复现推理的模型权重及图结构。
- `out/figures/*.png`：若需要可使用仓库根目录的 `Richmond-node-visualize.py` 基于 `node_infection_probabilities.csv` 重新渲染。
