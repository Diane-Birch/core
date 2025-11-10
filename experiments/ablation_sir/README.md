# 退化为 SIR 动力学的消融实验

## 实验目标
- 主模型允许 R→S（丢失免疫）通道，形成 SIRS。该实验通过设置 `allow_return=False` 退化为经典 SIR，评估免疫丢失对多年扩散的必要性。

## 核心逻辑
1. `run.py` 创建 `NodeSIRSConfig(allow_return=False)`，因此在 `NodeSIRSModel` 的时间循环中 `return_s` 恒为 0。
2. 其它组件（图消息、β 头、事件头、γ/ω 学习）保持一致，仅去掉 R→S 流动，强迫模型一次感染后永久免疫。
3. 当观测序列跨越多个十年时，该限制通常会降低对复燃节点的拟合度，从而体现免疫丢失的重要性。

## 运行方式
```bash
cd experiments/ablation_sir
python run.py \
  --csv_path ../../RichmondFullData.CSV \
  --radius 120 \
  --epochs 600
```

## 输出说明
- `model_metadata.json` 中 `allow_return=false` 便于后续统计。
- 当节点存在多次观测时，`node_infection_probabilities.csv` 的 `first_prob_year` 往往早于 `first_obs_year`，可据此分析免疫假设的影响。
- 其它输出与主实验一致，可直接并排比较损失曲线与传播边。
