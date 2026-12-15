# data_package（工程包说明）

原位置：`E:\project_2026\data_package`

## 项目做什么

把 Kepler-17（KIC 10619192）的 Kepler 光变曲线做成 20 个 `SunspotsReconstruct` 可用窗口，跑 PINN + U-Net（以及可选的 DDPM）链路，并与 Lanza et al. (2019) 的活动经度/覆盖率、Valio 遮斑表对照。

## 本目录保留了什么

- `k17_common.py`、`k17_cases.py`：恒星常数、几何、preset 与结果序列化；
- `step0_clean.py`、`step1_build_windows.py`：清洗与窗口构造；
- `step2_run_chain.py`、`step2b_run_ddpm.py`：U-Net / DDPM 两条链；
- `step3_make_figures.py`、`step4_three_row_figure.py`：图集与对比图；
- `run_k17.py`、`analyze_amplitude.py`、`test_k17_pipeline.py`；
- 原文 `README_kepler17.md`；
- `data_docs/`：从数据包中单独抽出的说明文档（不含数据本体）。

**没有复制**：`data_package/data_package/`（约 190 MB 输入数据与参考图表）和 `work/`（运行产物，约 22 MB）。

## 数据

- 主数据：`E:\project_2026\data_package\data_package\`。
  - 光度源：`input_data\photometry\lanza2019_ARC2_Q4-Q6.csv`
  - 20 个窗口：`kepler17_windows\`
  - 参考图与表：`output_results\`
- 数据路径和格式见 [`../../../01_dataset_guide/README.md`](../../../01_dataset_guide/README.md) 第 3 节，或本目录的 `data_docs/`。
- 运行时需要把 Kepler-17 数据复制/恢复到本目录的 `data_package/data_package/`；原始数据仍在 `E:\project_2026\data_package\data_package`。

## 怎么跑

```powershell
python run_k17.py
python run_k17.py --skip-chain
python run_k17.py --limit 2
```

`run_k17.py` 会依次调用 `SunspotsReconstruct` 与 `SunspotsReconstruct_DDPM`。为了让分组后的脚本仍能导入两个渲染器，`k17_common.py` 已加入向后兼容的 `sys.path` 引导（指向 `02_renderer_a_unet` 与 `03_renderer_b_ddpm`）；无需手动设置 `PYTHONPATH`，但两个渲染器及其数据/权重仍需就位。

## 注意

- 这 20 窗的物理幅度超出太阳定标域；`--amp-scale auto` 会在内部缩放，交付值会再乘回去，引用面积必须看 `README_kepler17.md` 的说明。
- 没有真值图像，图上第 2 列是占位；不要把它当作太阳式精度评估。
- 当前包没有 `work/` 里的 `cases.json`、`cases.npz` 等结果，重新运行时由脚本生成。
