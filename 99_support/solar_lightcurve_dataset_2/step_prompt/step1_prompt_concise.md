# 步骤 1：FITS 帧级质量过滤（脚本 `2_process_fits_files.py`）

## 角色与背景

对 SDO/HMI 连续谱 FITS 文件做帧级质量检查，基于**头关键字 + 图像数据双重校验**，筛除坏帧，产出合格文件列表。本数据集帧间跨度为 **24 小时**（数据集1 为 8 小时），全年逐日采样，共 5 段。

---

## 输入

- `01_raw_fits/{01_data, 02_data, 03_data, 04_data, 05_data}/` 下的 `.fits` 文件（每文件含 PrimaryHDU + CompImageHDU 两个 HDU，数据在 HDU[1]）

---

## 处理流程

**第 1 层：头关键字检查（不加载数据，极快）**

从 `HDU[1].header` 读取（缺失时回退）：`DATE-OBS`、`T_OBS`、`CADENCE`（回退 `EXPTIME`）、`DSUN_OBS`（回退 `SOLAR_DIST`）、`DSUN_REF`、`QUALITY`、`SATVALS`、`MISSVALS`、`TOTVALS`、`DATAMIN`、`DATAMAX`、`DATAMEAN`、`DATARMS`、`NAXIS1`、`NAXIS2`。

判定规则（严格模式，任一不满足即拒绝）：
- 关键信息缺失（`DATE-OBS`/`CADENCE`/`DSUN_OBS` 任一为 None）
- `QUALITY != 0`（HMI 数据质量标志）
- `CADENCE <= 1.0` 秒
- `DSUN_OBS` 越界 `[1.4e11, 1.6e11]` 米（约 0.94~1.07 AU）
- `SATVALS/TOTVALS > 5%` 或 `MISSVALS/TOTVALS > 5%`

**第 2 层：像素级二次校验（头检查通过后延迟加载数据）**

- 数据加载失败 / HDU 结构不完整 → 拒绝
- 全黑（最大值 ≤ 0）→ 拒绝
- NaN 比例 > 60% → 拒绝

---

## 输出

- `02_falut_point_processed/valid_files.csv`：合格帧，字段 `filename, filepath, DATE-OBS, T_OBS, CADENCE, DSUN_OBS, QUALITY, SATVALS, MISSVALS, TOTVALS, DATAMIN, DATAMAX, DATAMEAN, DATARMS, NAXIS1, NAXIS2, status`
- `02_falut_point_processed/bad_files.csv`：不合格帧，字段 `filename, filepath, DATE-OBS, CADENCE, DSUN_OBS, QUALITY, reason`（附剔除原因）

---

## 实际执行结果（数据集2）

- 输入 3275 帧 → **有效 3195**（通过率 **97.6%**）/ 无效 80
- 各段分布：01_data 24、02_data 20、03_data 14、04_data 11、05_data 11 个坏帧
- 与数据集1 格式完全一致（含 `reason` 列，覆盖 5 段）
