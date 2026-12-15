# 步骤 5：训练数据对构建（脚本 `6_build_index.py`）

## 角色与背景

将光变曲线序列与预处理图像按时间对齐，构建 `(光变曲线窗口, 图像)` 数据对，产出供模型直接读取的轻量索引文件。

> ⚠️ **数据集2 关键差异（用户决策，2026-08-07）**：本数据集帧间跨度为 **24 小时**，因此滑动窗口 **`WINDOW_SIZE = 16`**（= 16 天物理跨度）；数据集1 帧间 8 小时才用 32。**不得盲目照搬数据集1 的窗口，须从训练效果出发。** 此决策已记入项目记忆。

---

## 输入

- `05_preprocessed_image/{01_data ~ 05_data}/`：`float32 (512,512)` 图像 `.npy` + `_mask.npy`
- `04_processed_data/flux_sequences.npz`：各段 `T_REC`、`F_raw`、`F_norm`
- `03_preprocessed_fits/metadata.csv` + `04_processed_data/valid_files.csv`（提供 `split`）

---

## 处理流程

**6.1 时间对齐校验**
每段 npz 的 `T_REC` 与 metadata 的 `T_REC` 一一比对，顺序和数量必须完全一致，不匹配则打印并终止。

**6.2 滑动窗口构建光变曲线输入**
以 `N = 16` 滑动窗口截取 `F_norm`：第 i 个样本的 `flux_window = F_norm[i-N+1 : i+1]`，图像为第 i 帧。前 N-1 帧（窗口不足）跳过，不补零。

**6.3 跨段边界处理**
每段独立滑动，不跨段拼接；各段前 N-1 帧跳过。

**6.4 写出样本索引**
只写轻量索引 `dataset_index.jsonl`（不复制图像），每行一个样本：
```json
{
  "sample_id": "01_data_0032", "segment_id": "01_data", "split": "train",
  "target_T_REC": "...", "image_path": "05_preprocessed_image/01_data/....npy",
  "mask_path": "..._mask.npy", "flux_window": [...16个浮点数...],
  "flux_T_REC": [...], "window_size": 16
}
```

---

## 输出

- `06_dataset_index/dataset_index.jsonl`：每行一个样本，train/val 混合，按 `split` 区分
- `06_dataset_index/dataset_stats.json`：各段样本数/跳过帧数、train/val 总数、窗口 N、F_norm 全局均值和标准差（仅 train）

---

## 验证（脚本内置 5 项）

1. jsonl 样本数 = 统计值（实测 3120 = 3120）
2. 随机 5 样本 image/mask 路径存在
3. flux_window 长度 = 16，last_T_REC 与 target_T_REC 匹配
4. train + val = 总样本数（2782 + 338 = 3120）
5. sample_id 全局唯一

---

## 实际执行结果（数据集2）

- 窗口 **N = 16**（16 天物理跨度）
- **训练 2782 / 验证 338 = 3120 样本**（数据集1 为 881/201，样本量约为 3.2 倍）
- 各段跳过 15 帧（窗口边缘）
- 5 项验证全部通过
