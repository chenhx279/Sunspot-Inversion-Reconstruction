# recognition（工程包说明）

原位置：`E:\project_2026\recognition`

## 项目做什么

从 SDO/HMI 连续谱图像中识别太阳黑子，并输出：

- 黑子群内每颗黑子的 Stonyhurst 经纬度；
- 本影、半影、黑子总面积（去投影后的 MSH）；
- 黑子群倾角（单黑子群为 `NULL`）。

阈值基于相对光度 `ΔI/I₀`，因此不依赖绝对 DN/s 的定标。

## 本目录保留了什么

- `sunspot_detect.py`、`sunspot_group.py`：检测、聚类与参数化；
- `coordinate.py`：HMI WCS/几何到 HGS 坐标；
- `load_data.py`、`config.py`、`run_pipeline.py`：数据加载、配置与主入口；
- `visualize.py`、`plot_samples.py`：检查与出图；
- `data_validation/`：标定/验证图与小表；
- 原文 `README_FULL.md`（很详细，建议看）。

没有复制 `solar_lightcurve_dataset_2` 的 FITS 数据。

## 数据

数据源是 dataset_2 的 4096×4096 FITS：

- `E:\project_2026\solar_lightcurve_dataset_2\03_preprocessed_fits\`
- 5 段、3,195 帧；每段格式一致，坏点已置 NaN。
- `solar_dataset\1_RawData` 也可作为更长的历史数据，但默认配置指向 dataset_2。

详见 [`../../../01_dataset_guide/README.md`](../../../01_dataset_guide/README.md) 第 2 节。

## 怎么跑

```powershell
python run_pipeline.py --help
python run_pipeline.py
```

原项目使用的环境是 `E:\miniForge\envs\sunpy\python.exe`（sunpy/astropy/scipy），和 GPU 训练用的 `opensora12` 环境不同。

## 注意

- 当前默认阈值：本影 `ΔI/I₀ < -0.40`、半影 `-0.40 ≤ ΔI/I₀ < -0.15`；`MIN_GROUP_AREA_MSH = 20`。
- 不要把旧版 Carrington 经度与现在的 Stonyhurst 经度混用。
- 原 README 引用的 `F:` 路径需要改成 `E:\project_2026`。
