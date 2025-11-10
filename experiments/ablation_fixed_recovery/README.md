# 固定恢复 / 免疫流失率消融实验

## 实验目标
- 评估让 γ（感染者恢复率）与 ω（恢复者重新易感率）保持常数对模型表现的影响。
- 对比主模型中学习到的时间与空间自适应 γ/ω，判断这些可学习参数是否为解释力提升的关键。

## 核心逻辑
1. `run.py` 同样调用 `run_sirs_variant`，首先加载节点级时间序列并依据 `--radius` 构建空间邻接图。
2. 训练时创建 `NodeSIRSConfig`，把
   - `learnable_gamma=False`, `fixed_gamma=--gamma`
   - `learnable_omega=False`, `fixed_omega=--omega`
   其余保持默认，使得恢复与免疫流失率在整个训练期间保持常数。
3. β 仍由节点感知头预测，因而该实验聚焦于「恢复过程是否需要学习」这一单一因素。
4. 训练输出通过 `export_training_artifacts` 写入 `out/`，与其它实验可以直接对齐比较。

## 运行方式
```bash
cd experiments/ablation_fixed_recovery
python run.py \
  --csv_path ../../RichmondFullData.CSV \
  --radius 120 \
  --gamma 0.25 \
  --omega 0.05 \
  --epochs 600
```
建议配合主实验记录的 γ/ω 观测值设定常数，便于衡量性能差距。

## 输出说明
- `out/node_infection_probabilities.csv`：事件概率时间序列，可与可学习 γ/ω 结果逐列对比。
- `out/model_metadata.json`：标记 `learnable_gamma/omega=false` 及常数取值，方便追踪实验配置。
- 其余文件（损失曲线、最强传播边、模型权重、可视化图）与标准管线完全一致。
