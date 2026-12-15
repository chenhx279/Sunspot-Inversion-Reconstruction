# pinn_lc（工程包说明）

原位置：`E:\project_2026\pinn_lc`

## 项目做什么

用 PINN 从一维光变曲线反演黑子参数。N=1 时目标是 `(lon, lat, A_u, A_p)`；代码还支持已知 N 的多源反演、摊销网络初值、Fisher 可辨识性分析和端到端 pipeline。

## 本目录保留了什么

- `config_lc.py`、`geometry_lc.py`、`phi_lc.py`：路径、几何与 Φ(μ) 标定；
- `model_lc.py`、`losses_lc.py`、`forward_lc.py`：模型、损失与可微正演；
- `train_lc.py`、`evaluate_lc.py`：逐窗反演与评估；
- `amortized.py`、`pipeline.py`、`solve_multi.py`：摊销初值、端到端与多源；
- `identifiability.py`、`degeneracy_lc.py`、`oracle_area.py`：可辨识性诊断；
- `plot_lc.py`、`plot_gallery.py`：出图；
- `out/`：权重、结果 JSON 与图（这是原项目的结果目录，已保留）。

## 数据

- 唯一观测输入：`E:\project_2026\solar_dataset\processed\08_lightcurve\`
  - `lightcurve.csv`（1,410 帧）
  - `windows.jsonl`（444 个 56 帧窗口）
  - `phi_calib.json`（只在训练块拟合）
- 数据不在工程包内，详见 [`../../../01_dataset_guide/README.md`](../../../01_dataset_guide/README.md) 第 1 节。
- 该数据只覆盖 2017-01-01 ～ 2021-01-01 的极小期段；2021 年后的高活动年份属于 PINN 的域外输入，使用时必须单独说明外推边界。

## 怎么跑

先用自检确认环境：

```powershell
python selfcheck_lc.py
python train_lc.py --epochs 500
python evaluate_lc.py
python pipeline.py --help
```

`SunspotsReconstruct` 依赖本项目的 `pipeline` 与 `amortized_v3.pt`。它按相对路径找 `solar_dataset/pinn_lc`，所以工程包里保留了 `solar_dataset` 下的副本，本目录可作为独立镜像使用。

## 注意

- 原 README 已经写明：一维光变曲线对逐窗位置/面积是病态问题；不要把它当成能稳定恢复单帧黑子位置的模型。
- 报告与 `README_FULL.md` 里可能存在旧路径 `F:\project_2026`；当前实际路径是 `E:\project_2026`。
- `pred_*.json` 是结果文件，不是训练数据；引用指标前先核对对应权重和划分。
