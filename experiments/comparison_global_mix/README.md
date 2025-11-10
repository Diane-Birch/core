# 全局混合基线实验

## 实验目标
- 构造一个不使用空间图、只依赖全局感染均值的对照，验证局部传播结构是否带来额外信息增益。

## 核心逻辑
1. `run.py` 使用 `NodeSIRSConfig(message_mode="global_mean")`，因此 `_infection_pressure` 始终返回当前时间步所有节点感染率的平均值。
2. 因为没有空间半径，`radius=None`，训练时不会建立边集，模型只需要坐标编码 + 全局混合输入即可运行。
3. 其余组件（β 节点头、事件头、γ/ω 学习）保持与主实验一致，保证对比公平。

## 运行方式
```bash
cd experiments/comparison_global_mix
python run.py \
  --csv_path ../../RichmondFullData.CSV \
  --epochs 600
```
可通过 `--hidden` 或 `--lr` 调整容量，但关键在于 `message_mode` 的改变。

## 输出说明
- `node_infection_probabilities.csv` 仍提供逐节点统计，不过由于所有节点收到相同感染压力，概率空间分布更受坐标编码影响。
- `model_metadata.json` 中 `message_mode="global_mean"`，而 `top_transmission_edges.csv` 不再生成（没有实际边）。
- `node_sirs_model.pt` 可用于同样的可视化脚本，只是 `edge_index` 为空。
