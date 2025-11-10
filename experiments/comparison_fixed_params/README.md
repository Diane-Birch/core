# 固定参数的经典 SIRS 对比实验

## 实验目标
- 构建一个不依赖可学习 β/γ/ω 的“传统” SIRS 基线，用于与神经消息传递模型量化差距。
- 通过可选的年度 β 日程，模拟手工设定流行强度的场景。

## 核心逻辑
1. `run.py` 会解析 `--beta_schedule`（逗号分隔的浮点数）。若提供，则设置 `beta_mode="per_year"` 并按年份索引该序列；否则退化为单一 `fixed_beta`。
2. 事件概率与感染概率完全一致（`use_event_head=False`），γ/ω 通过 `--gamma/--omega` 固定，编码宽度减半为 32，使其更接近传统 ODE。
3. 依旧使用半径 `--radius`（默认 120m）的空间图，以便单独考察“参数可学习性”而非“图 vs. 全局”。
4. 因为没有可学习 γ/ω，训练过程只会更新编码器与 β 头（若未固定），loss 记录在 `loss_history.json`。

## 运行方式
```bash
cd experiments/comparison_fixed_params
python run.py \
  --csv_path ../../RichmondFullData.CSV \
  --radius 120 \
  --beta 0.3 \
  --gamma 0.2 \
  --omega 0.05
# 或者
python run.py --beta_schedule "0.25,0.28,0.3,0.32"
```
注意：若 `beta_schedule` 的长度与年份数不符会抛出异常。

## 输出说明
- `model_metadata.json` 清楚地记录了 `beta_mode`、`fixed_beta` 或日程长度，可直接与其它基线对比。
- `node_infection_probabilities.csv` 与 `top_transmission_edges.csv` 的格式完全兼容，可用于绘制相同的扩散网格。
- `node_sirs_model.pt` 仍包含训练后的编码器权重，可在分析脚本中重放。
