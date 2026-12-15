# SunspotsReconstruct（工程包说明）

原位置：`E:\project_2026\SunspotsReconstruct`

## 项目做什么

端到端链路：

```
光变曲线窗口 → PINN 反演黑子参数 → 黑子掩膜 → U-Net 渲染 240×240 图像
```

它**不修改**上游 `pinn_lc` 与 `unet_delivery`，只做调用、传递与报告；上游代码通过 `sr_paths.py` 的相对路径导入。

## 本目录保留了什么

- `sr_paths.py`、`sr_config.py`、`sr_window.py`：路径、预设与输入对象；
- `sr_pinn.py`、`sr_unet.py`、`sr_pipeline.py`：两段推理与串联；
- `sr_report.py`、`sr_plot.py`、`sr_cli.py`：报告、画图、命令行；
- `sr_cache.py`：原始数据缺失时读取 DDPM 缓存；
- `oracle_check.py`、`sens_sweep.py`、`eval_fg.py`：控制实验、敏感性与前景指标；
- `out/` 的**紧凑结果**：`figures*` 图集、summary、gallery、oracle/sensitivity JSON；没有复制 `batch10/`、单窗 75 MB 结果和 `metrics_fg/windows/`。

## 依赖与数据

- 上游代码：`../solar_dataset/pinn_lc`、`../spot_count`、`../unet_delivery`，本包都保留在同级目录。
- 权重：`../unet_delivery/evaluation/out/spot_unet.pt` 与 `../solar_dataset/pinn_lc/out/amortized_v3.pt`，已包含。
- 数据：优先 `dataset_report_v2`；如果没恢复，原报告使用的缓存位于 `E:\project_2026\DDPM\evaluation\out\cache`（本包未复制，可复制到本项目下的 `DDPM/evaluation/out/cache` 或 `SunspotsReconstruct_DDPM/DDPM/evaluation/out/cache` 后使用）。
- 数据位置见 [`../../../01_dataset_guide/README.md`](../../../01_dataset_guide/README.md)。

## 怎么跑

在 `02_projects\02_renderer_a_unet` 目录下使用 `-m`：

```powershell
python -m SunspotsReconstruct --dataset report_v2 --split validation --window 20240214_120000 --n-frames 4
python -m SunspotsReconstruct --values "0.41,0.37,0.28,0.16,0.02,0.13,0.11,0.08,-0.04,-0.08,-0.12,-0.20,-0.19,-0.09,-0.11,-0.26" --unit z --start 20240711_120000
```

批量与图集：

```powershell
python -m SunspotsReconstruct --dataset report_v2 --split validation --batch --limit 10
python -m SunspotsReconstruct.viz_30 --n 30
```

## 注意

- 当前原始 `dataset_report_v2` 不在工作区；`--dataset report_v2` 会依赖缓存回退或外部数据。
- 引用精度时只能使用 `contrast_matched`、`iou_best`、`corr_flat − corr_null`；不要用上游 `frame_metrics` 的 IoU/contrast。
- PINN 的标定域与 U-Net 的数据域不同，报告里应保留 `amplitude_out_of_domain` 等有效性标记。
