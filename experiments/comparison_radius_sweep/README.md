# 半径敏感性扫描实验

## 实验目标
- 量化节点级 SIRS 在不同空间邻域半径下的表现差异，帮助确定连接阈值对传播推断的影响。

## 核心逻辑
1. `run.py` 接收 `--radii` 列表（默认 `[80, 120, 160]`），为每个半径依次运行一次完整的 `run_sirs_variant` 训练流程。
2. 每次运行都会使用默认配置（包含图消息、可学习 β/γ/ω、事件头），唯一变化是 `build_radius_graph` 的连边长度。
3. 结果分别写入 `out_dir/radius_{value}/`，可直接对比损失、概率、top 边、以及图像，便于挑选最稳定的半径。

## 运行方式
```bash
cd experiments/comparison_radius_sweep
python run.py \
  --csv_path ../../RichmondFullData.CSV \
  --radii 60 80 100 120 140 \
  --epochs 600
```
若只想复现单个半径，可把列表缩成一个值，例如 `--radii 120`。

## 输出说明
每个 `radius_xxx/` 目录都包含：
- `node_infection_probabilities.csv`：节点时间序列，可观察半径变化对首次超过阈值年份的影响。
- `top_transmission_edges.csv`：不同半径下的高流量路径，便于肉眼比较。
- `loss_history.json`、`model_metadata.json`、`node_sirs_model.pt`、`figures/`：与主实验一致，只是 `model_metadata` 中的 `radius` 字段不同。
