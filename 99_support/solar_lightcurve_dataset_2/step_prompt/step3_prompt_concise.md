# 步骤 3：光变曲线提取与标准化（脚本 `4_flux_extraction.py`）

## 角色与背景

对清洗后的图像做物理定标，提取每帧总亮度 F(t)，对各段时间序列做 z-score 标准化，产出供模型训练使用的光变曲线数据。

> ⚠️ **数据集2 重要差异**：帧间跨度为 **24 小时**（数据集1 为 8 小时），各段帧数更多（01~04 为 train，05 为 validate）。

---

## 输入

- `03_preprocessed_fits/{01_data ~ 05_data}/` 清洗后 FITS（RICE 压缩，`float32 (4096, 4096)`，坏点 NaN，单位 DN/s）
- `03_preprocessed_fits/metadata.csv`（含 `T_REC`、`segment_id`、`split`、`DSUN_OBS` 等）

---

## 处理流程

**4.1 日地距离平方反比修正**
对图像乘以 `(DSUN_OBS / AU)²`，归算到 1 AU（AU = 1.495978707e11 m）。NaN 保持 NaN。

**4.2 全盘积分提取总亮度 F(t)**
对所有非 NaN 像素求和得标量 F(t)（float64，单位 DN·pixel/s）。不除以有效像素数（避免引入假信号）。

**4.3 按段 z-score 标准化**
每段独立做 z-score（总体标准差 ddof=0）。验证集用自身统计量，**不得用训练集统计量**。帧数 < 5 的段跳过并警告。

---

## 输出

- `04_processed_data/flux_sequences.npz`：每段 3 键 `{段}_T_REC`（字符串）、`{段}_F_raw`（float64）、`{段}_F_norm`（float64），共 15 键
- `04_processed_data/normalization_stats.json`：每段 split、n_frames、F_raw 均值/标准差/min/max、归一化方法、AU 常数
- `04_processed_data/valid_files.csv`：追加 `F_raw`、`F_norm` 两列

---

## 验证（脚本内置 5 项）

1. 各段处理帧数与 metadata 一致
2. F_norm 均值 ≈ 0、标准差 ≈ 1（z-score 后，实测 -8e-14 ~ 1.37e-15 / 1.000000）
3. F_raw 无 NaN/Inf
4. npz 键数 = 15
5. normalization_stats.json 抽查合理

---

## 实际执行结果（数据集2）

- 3195 帧全部完成；各段 n_frames：01:702 / 02:707 / 03:716 / 04:717 / 05:353
- F_raw 均值约 1.137e7 DN·pixel/s（与数据集1 的 1.137e7 一致，物理量级吻合）
- F_norm 全部 z-score 后均值 ~0、标准差 ~1
