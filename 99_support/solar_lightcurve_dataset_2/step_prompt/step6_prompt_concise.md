# 步骤 6：光变曲线可视化与统计报告（脚本 `4_visualize_lightcurves.py`）

## 角色与背景

解析 `flux_sequences.npz`，绘制各段光变曲线可视化图，输出统计对比表，用于数据质量检查与报告。

> 注：本脚本与步骤 3 的 `4_flux_extraction.py` 使用同一 `04_processed_data` 目录，图片输出到该目录下。数据集2 的段标签沿用数据集1 的年份/活动周说明（01: 2013 峰、02: 2015 下降、03: 2019-2020 极小、04: 2023 上升、05: 2026 峰-验证）。

---

## 输入

- `04_processed_data/flux_sequences.npz`（15 键：每段 T_REC / F_raw / F_norm）

---

## 处理流程

- 解析 `T_REC`（格式 `2013.06.01_00:00:00.000_TAI`）为 datetime
- 图 1 `lightcurves_F_raw_by_segment.png`：各段 F_raw 时间序列（统一 y 轴，03_data 偏移居中）
- 图 2 `lightcurves_F_norm_by_segment.png`：各段 F_norm 时间序列（同一子图）
- 图 3 `lightcurves_F_raw_all.png`：全部 F_raw 叠加
- 图 4 `lightcurves_F_raw_histogram.png`：F_raw 直方图
- 图 5 `lightcurves_F_norm_histogram.png`：F_norm 直方图
- 图 6 `lightcurves_stats_comparison.png`：各段统计对比
- 控制台输出统计表（段、split、n、F_raw_mean/std/min/max、F_norm_mean/std）

---

## 输出

`04_processed_data/` 下 6 张 PNG 图 + 控制台统计表。

---

## 实际执行结果（数据集2）

- 6 张图全部生成（0.07~0.31 MB）
- 统计表：各段 n=702/707/716/717/353，F_raw_mean ≈ 1.137e7，F_norm 均值 ~0 标准差 ~1
- 图与数据集1 风格、命名完全一致
