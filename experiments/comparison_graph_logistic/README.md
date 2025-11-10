# 图逻辑回归基线

## 实验目标
- 提供一个完全线性的判别式模型：利用上一年的观测事件及邻居统计来预测下一年是否会发生清除事件，以衡量神经 SIRS 的建模优势。

## 核心逻辑
1. 数据准备：`run.py` 读取 `RichmondFullData.CSV`，根据 `--radius` 构建无向图，再把事件矩阵转置为 `[T, N]`。
2. 特征拼接：
   - 归一化后的坐标 `(Easting, Northing)`；
   - 前一年该节点是否发生事件；
   - 邻居事件占比（mean）与总数（sum），通过 `_aggregate` 对邻边求和后除以度得到。
3. 把 `T-1` 个时间步 × `N` 个节点展平为一个大样本集合，对每个样本使用单层 `Linear` + Sigmoid 预测下一年的事件概率。
4. 训练 2,000 轮 BCE 损失，优化器为 Adam；训练过程中仅打印阶段性 loss，不保存中间梯度。
5. 结束后把概率按 `(year, node)` 重新排列，输出预测表、元数据以及线性权重 (`graph_logistic.pt`)。

## 运行方式
```bash
cd experiments/comparison_graph_logistic
python run.py \
  --csv_path ../../RichmondFullData.CSV \
  --radius 120 \
  --epochs 2000 \
  --lr 0.05
```
`--min_total_count` 可剔除从未出现的节点，以减少样本规模。

## 输出说明
- `out/logistic_predictions.csv`：逐节点逐年的预测概率、真实观测，可直接画 ROC 或时间曲线。
- `out/logistic_meta.json`：记录半径、超参以及完整 `loss_history`，便于复现实验。
- `out/graph_logistic.pt`：仅包含线性层权重，可在 Python 中 `torch.load` 后继续分析。
