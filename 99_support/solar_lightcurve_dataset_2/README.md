# solar_lightcurve_dataset_2（工程包说明）

原位置：`E:\project_2026\solar_lightcurve_dataset_2`

## 项目做什么

构建第二套“光变曲线 → 太阳图像”数据集：对 5 个活动周分段的 HMI FITS 做质量过滤、坏点清洗、通量提取、图像预处理和 32 帧窗口索引。数据覆盖 2013–2026，按 24 小时采样。

## 本目录保留了什么

- `2_process_fits_files.py`：FITS 质量过滤；
- `3_pixel_cleaning.py`：坏点清洗；
- `4_flux_extraction.py`、`4_visualize_lightcurves.py`：通量提取与可视化；
- `5_preprocess_images.py`：512×512 图像预处理；
- `6_build_index.py`：构建索引；
- `2_diagnose_fits.py`、`2_regenerate_bad_csv.py`、`1cuda_test.py`：诊断/辅助；
- `step_prompt/`：各步骤的设计文档；
- `data_validation/`：训练前检查报告与检查图；
- `FliterReport.pdf`：过滤报告（原文件名如此）。

没有复制：`03_preprocessed_fits/`、`05_preprocessed_image/`、`06_dataset_index/`、`04_processed_data/`、`02_falut_point_processed/` 这些数据产物。

## 数据位置与规模

- 4096 FITS：`E:\project_2026\solar_lightcurve_dataset_2\03_preprocessed_fits\`（约 30.9 GB，3,195 帧）
- 512 图 + mask：`E:\project_2026\solar_lightcurve_dataset_2\05_preprocessed_image\`（约 4.0 GB）
- 窗口索引：`E:\project_2026\solar_lightcurve_dataset_2\06_dataset_index\dataset_index.jsonl`（3,040 个 32×24 h 窗口；train 2,718 / validate 322）
- 轻量中间产物：`04_processed_data\`、`02_falut_point_processed\`

各段日期：01_data 2013–2015，02_data 2016–2018，03_data 2019–2021，04_data 2022–2024，05_data 2025–2026。

## 谁在用

- `recognition`：读取 `03_preprocessed_fits`。
- `trainingDiffusion`：读取 `05_preprocessed_image` + `06_dataset_index`。
- `spot_count`：d2 profile 读取索引，并用 `d2_truth` 评估。

具体映射见 [`../../../01_dataset_guide/README.md`](../../../01_dataset_guide/README.md)。

## 怎么跑

从项目根目录按数据管线顺序执行：

```powershell
python 2_process_fits_files.py
python 3_pixel_cleaning.py
python 4_flux_extraction.py
python 5_preprocess_images.py
python 6_build_index.py
```

完整说明在 `step_prompt/` 和 `data_validation/step7_training_check_report.md`。

## 注意

- 原始数据约有 3,275 帧进入过滤，最终有效 3,195 帧；索引当前为 3,040 个 32 帧窗口，和早期报告里的 3,120 个 16 帧窗口不是同一版。
- 旧文档中的 `F:` 路径需要改成 `E:\project_2026`。
