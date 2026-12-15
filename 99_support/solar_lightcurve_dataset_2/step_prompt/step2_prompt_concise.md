# 步骤 2：像素级坏点剔除（脚本 `3_pixel_cleaning.py`）

## 角色与背景

对 `valid_files.csv` 中的合格 FITS 做像素级清洗，四类坏点统一置 NaN，输出清洗后的压缩 FITS 与 metadata。

> ⚠️ **数据集2 重要差异**：输出 FITS 使用 **RICE_1 压缩**（`CompImageHDU`），与数据集1 的产物结构一致（PrimaryHDU 为空 + CompImageHDU 承载数据）。数据内容（float32、坏点 NaN、CLEANING/N_BAD/N_VALID 头关键字）不受压缩影响。

---

## 输入

- `02_falut_point_processed/valid_files.csv`
- `01_raw_fits/{01_data ~ 05_data}/` 原始 FITS

---

## 处理流程

**第一类：BLANK 整型坏点**
读取头文件 `BLANK`、`BSCALE`、`BZERO`，计算定标后的物理值，将图像中等于该值的像素设为 NaN。无 `BLANK` 键则跳过。

**第二类：NaN 与 Inf**
将所有非有限值（`~np.isfinite`）统一置 NaN。

**第三类：饱和像素**
强度值 > **1.5 DN/s** 的像素置 NaN，处理后将数量与头文件 `SATVALS` 交叉验证，差异超 10 倍打印警告。

**第四类：日面外像素**
读取 `CRPIX1`、`CRPIX2`（FITS 1-indexed → 0-indexed 必须减 1）、`CDELT1`、`RSUN_OBS`，用向量化 meshgrid 计算每像素角距离，超过 `RSUN_OBS` 的置 NaN。

**统计与保存**
- `n_bad_total = np.isnan(data).sum()`（不得四类直接相加）
- 全帧 NaN → 跳过保存；坏点比例 > 50% → 警告但保存
- 写入 `CompImageHDU(data, header, compression_type="RICE_1")`（压缩、无损解码为 float32，量化行为与数据集1 一致）

---

## 输出

- `03_preprocessed_fits/{01_data ~ 05_data}/{filename}.fits`：RICE 压缩，`float32 (4096, 4096)`，坏点 NaN，头含 `CLEANING`、`N_BAD`、`N_VALID`，**移除 `BLANK`**
- `03_preprocessed_fits/metadata.csv`：24 字段（`T_REC`、`T_OBS`、`segment_id`、`split`、`QUALITY`、`MISSVALS`、`SATVALS`、`QLOOK`、`DSUN_OBS`、`RSUN_OBS`、`CDELT1`、`CRPIX1`、`CRPIX2`、`BSCALE`、`BZERO`、`BUNIT`、`n_blank`、`n_nan`、`n_sat`、`n_offdisk`、`n_bad_total`、`n_valid`、`frac_bad`、`file_path`）

---

## 验证（脚本内置 5 项）

1. metadata 行数 = 处理帧数
2. 日面外像素比例（实测约 32%，与数据集1 的 31.95% 一致；脚本期望 40~50% 偏严，属正常）
3. CRPIX 理论 vs 实际有效像素误差 < 1%（实测最大 0.001%）
4. SATVALS 交叉验证（抽查前 10 帧）
5. 随机抽 3 个输出 FITS：形状 (4096,4096)、dtype float32、含 CLEANING/N_BAD、不含 BLANK

---

## 实际执行结果（数据集2）

- 3195 帧全部清洗完成，单文件 **10.5 MB**（RICE 压缩，数据集1 为 9.9MB）
- 各段：01:702 / 02:707 / 03:716 / 04:717 / 05:353
- 5 项验证 1/3/4/5 通过，验证 2 与数据集1 同水平
