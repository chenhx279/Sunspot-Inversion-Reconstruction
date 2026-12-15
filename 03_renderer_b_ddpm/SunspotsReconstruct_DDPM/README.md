# SunspotsReconstruct_DDPM（工程包说明）

原位置：`E:\project_2026\SunspotsReconstruct_DDPM`

## 项目做什么

`SunspotsReconstruct` 的 DDPM 版本：同一条光变曲线仍先经过 PINN 得到黑子 token，但第二段渲染器从 `unet_delivery` 的 U-Net 换成 `DDPM` 工程的像素空间扩散模型。

## 本目录保留了什么

- 顶层 `sr_*.py`：与 U-Net 版共享的输入/报告模块，以及新的 `sr_render.py`（DDPM 渲染器）；
- `verify_parity.py`：证明本包渲染器与 DDPM 工程逐像素相等；
- `DDPM/`：DDPM 项目的副本，保留代码与 `evaluation/out/ddpm.pt`；
- `solar_dataset/pinn_lc/`：PINN 副本，保留代码与 `out/amortized_v3.pt`；
- `spot_count/`、`sora_bridge/`：副本代码；
- `out/figures30/`：30 窗紧凑结果图；
- 原文 `README_FULL.md`。

没有复制：完整 `dataset_report_v2`、`DDPM/evaluation/out/cache`、`spot_count/d2_truth`、`out/cmp3*`（每窗约 75 MB 的完整结果）等数据/大输出。

## 数据

- 优先 `dataset_report_v2`；如果没恢复，可把原工作区的 `DDPM/evaluation/out/cache` 恢复到本包内对应路径后读取（本包未复制缓存）。数据路径见 [`../../../01_dataset_guide/README.md`](../../../01_dataset_guide/README.md) 第 4 节。
- PINN 的 Φ 标定还依赖 `solar_dataset/processed/08_lightcurve/phi_calib.json`；本包没有复制该数据目录。
- 权重在本目录的 `DDPM/evaluation/out/ddpm.pt` 与 `solar_dataset/pinn_lc/out/amortized_v3.pt`。

## 怎么跑

在 `02_projects\03_renderer_b_ddpm` 目录下：

```powershell
python -m SunspotsReconstruct_DDPM --dataset report_v2 --split validation --window 20240816_120000 --n-frames 4
python -m SunspotsReconstruct_DDPM.verify_parity --window 20240816_120000
```

## 注意

- 最终生成图 `out/figures30/` 是结果文件；完整逐窗输出没有放进包内。
- 该项目的 DDPM 副项目只保留了 `ddpm.pt` 这个实际使用的权重；其它消融权重在独立的 `../DDPM` 工程中。
- `solar_dataset/processed/08_lightcurve` 是运行期依赖，不能在数据恢复前完整启动推理。
