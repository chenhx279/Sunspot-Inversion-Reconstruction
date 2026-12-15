# 步骤 4：图像裁切、缩放与归一化（脚本 `5_preprocess_images.py`）

## 角色与背景

将清洗后的全分辨率 FITS 裁切日面区域、缩放到 512×512，并以**固定物理范围**线性映射到 [0,1]，产出可直接送入训练流程的图像文件。

> 与数据集1 完全一致：固定范围 [vmin, vmax] = [0.0, 1.5] DN/s（饱和阈值），全库统一，不按帧归一化。

---

## 输入

- `03_preprocessed_fits/{01_data ~ 05_data}/` 清洗后 FITS（RICE 压缩，float32 4096×4096）
- `03_preprocessed_fits/metadata.csv`（`CRPIX1`、`CRPIX2`、`CDELT1`、`RSUN_OBS`、`split` 等）
- `04_processed_data/valid_files.csv`（提供 `split` 划分）

---

## 处理流程

**5.1 日面中心裁切**
以 `CRPIX1-1`、`CRPIX2-1`（0-indexed）为中心，裁切边长 `2 × RSUN_OBS / CDELT1` 的正方形。越界区域用 NaN 填充，不跳过。

**5.2 NaN 感知缩放至 512×512**
NaN 临时填 0 → `cv2.resize` 双线性插值 → 按 NaN 占比（均值池化模拟）恢复：目标像素对应原始区域 NaN 占比 > 50% 则置 NaN。

**5.3 固定范围归一化**
`img = clip(data, 0.0, 1.5)` 后 `(x - 0.0) / (1.5 - 0.0)`。全库共用同一组参数，保留跨帧绝对亮度差异，可逆反演（×1.5 复原 DN/s）。记录 `fixed_vmin`、`fixed_vmax` 到 metadata。

**5.4 保存**
`float32 (512, 512)` 的 `.npy` 至 `05_preprocessed_image/{段}/`，同时保存同名 `_mask.npy`（bool，True 为无效像素）。

---

## 输出

- `05_preprocessed_image/{段}/{stem}.npy`：float32 (512,512)，有效像素 [0,1]
- `05_preprocessed_image/{段}/{stem}_mask.npy`：bool (512,512)
- `05_preprocessed_image/metadata.csv`：17 字段，追加 `crop_x0`、`crop_y0`、`crop_size`、`fixed_vmin`、`fixed_vmax`、`processed_path`、`mask_path`

---

## 验证（脚本内置 5 项）

1. 随机 3 帧 shape=(512,512) float32，值域 [0,1]
2. mask shape=(512,512) bool 且与图像 NaN 一致
3. 全部 3195 行 fixed_vmin=0.0 / fixed_vmax=1.5
4. 裁切中心偏差 ≤ 1 像素（实测 dx=0, dy=0）
5. 处理帧数 3195→3195 一致

---

## 实际执行结果（数据集2）

- 3195 帧全部完成，train 2842 / validate 353
- 每帧生成图像 + mask 共 6390 个 .npy
- 5 项验证全部通过，输出与数据集1 格式完全一致
