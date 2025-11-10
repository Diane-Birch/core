# 去除图消息传递的消融实验

## 实验目标
- 评估空间图结构对扩散建模的重要性：如果完全不借助邻居信息，仅凭坐标先验和全局偏置，模型还能否复现观测事件？

## 核心逻辑
1. `run.py` 把 `NodeSIRSConfig(message_mode="none")` 传入训练流程，并且把 `radius=None`，即不构建任何边。
2. 在 `NodeSIRSModel` 内，感染压力 `_infection_pressure` 恒为 0，β 头只能依赖节点坐标编码，因此学习到的是一个“静态风险热力图”。
3. 由于没有图结构，脚本不会生成 `top_transmission_edges.csv`，输出聚焦于节点时间序列本身。

## 运行方式
```bash
cd experiments/ablation_no_message
python run.py \
  --csv_path ../../RichmondFullData.CSV \
  --epochs 600
```
可调节 `--hidden` 观察纯坐标先验的容量影响。

## 输出说明
- `out/node_infection_probabilities.csv`：仍包含每年的 `prob_*` 列，但第一超过阈值年份往往更集中，适合与图版本对照。
- `out/loss_history.json`：通常会在较高损失处收敛，可作为定量对比。
- 由于没有边，`node_sirs_model.pt` 中的 `edge_index` 为空矩阵，载入时需注意。
