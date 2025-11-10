# 移除事件头的消融实验

## 实验目标
- 主模型将潜在感染概率（S→I 转移）与观测事件（人工清除记录）解耦，本实验检验若直接把感染概率当作事件概率会造成多大性能损失。

## 核心逻辑
1. `run.py` 构造 `NodeSIRSConfig(use_event_head=False)`，从而跳过 `NodeSIRSModel.event_head`，事件概率直接等于感染概率 `infection_prob`。
2. 仍然使用基于坐标 + 图消息的节点级 β 头、可学习 γ/ω 以及标准半径图（默认 120m）。
3. 由于缺少事件头，模型只能通过调节 β 来逼近观测标签，因此若性能明显下降，说明事件头成功捕捉了观测延迟或统计偏移。

## 运行方式
```bash
cd experiments/ablation_no_event_head
python run.py \
  --csv_path ../../RichmondFullData.CSV \
  --radius 120 \
  --epochs 600
```
可以额外调整 `--threshold` 观察首次概率年份的稳定性。

## 输出说明
- `out/node_infection_probabilities.csv` 中 `prob_*` 与 `infection_*` 列完全一致，可与基线对照。
- `model_metadata.json` 会标记 `use_event_head=false`，便于后续脚本自动聚合。
- 其它 artefact（损失记录、top 边、模型快照、可视化）沿用统一格式。
