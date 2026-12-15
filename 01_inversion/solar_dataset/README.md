# solar_dataset（工程包说明）

原位置：`E:\project_2026\solar_dataset`

## 项目做什么

把 SDO/HMI 连续谱 FITS 处理成可训练的数据：头校验与清洗 → 降到 512×512 → 计算宁静基准与 ΔI → 提取黑子真值 → 滑窗划分；后来又增加了“逐帧光变曲线”的最终交付步骤（`08_build_lightcurve.py`）和 Φ(μ) 标定（`09_calibrate_phi.py`）。

## 本目录保留了什么

- `run_pipeline.py`：步骤 1–5 入口；
- `01_filter_and_clean.py` ～ `14_verify_dI_products.py`：数据构建与核查脚本；
- `config_dataset.py`：路径、年份、阈值、窗口参数；
- `pinn_lc/`：PINN 代码，保留给 `SunspotsReconstruct` 按原相对路径调用；
- `pinn_lc/out/amortized_v3.pt`：PINN 当前使用的权重（约 0.45 MB）。

没有复制：`1_RawData/`、`processed/`、`_smoke/`、`_legacy_pinn_evidence/` 以及日志。数据仍在原位置，见 [`../../../01_dataset_guide/README.md`](../../../01_dataset_guide/README.md) 第 1 节。

## 数据位置

- 原始 FITS：`E:\project_2026\solar_dataset\1_RawData\`
- 处理结果：`E:\project_2026\solar_dataset\processed\`
- PINN 使用的最终光变数据：`E:\project_2026\solar_dataset\processed\08_lightcurve\`
  - `lightcurve.csv`（1,410 行）
  - `windows.jsonl`（444 个窗口）
  - `phi_calib.json`、`dataset_stats.json`
- 逐帧真值：`E:\project_2026\solar_dataset\processed\06_master_records\master_records.csv`

## 怎么跑

```powershell
python run_pipeline.py                 # 原 1–5 步骤
python 08_build_lightcurve.py          # 生成 08_lightcurve
python 09_calibrate_phi.py             # 生成 phi_calib.json
```

PINN 相关另见 [`../pinn_lc/README.md`](../pinn_lc/README.md)。

## 注意

- 原始文档明确提醒：**不要随意重跑已完成的 1–5 步**，否则下游光变与 PINN 结果可能漂移。
- `F_norm` 是按 split 做的 z-score，不能用于训练；应使用 `F_raw`。
- 旧文档里的 `F:\project_2026` 是迁移前路径；当前本机为 `E:\project_2026`。
