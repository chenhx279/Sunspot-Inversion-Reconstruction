# 01_inversion（反演项目）

对应结题报告第 3.2 节“可微正演与 PINN 反演”、第 4.2–4.3 节“反演精度与数目判定”。

**一句话**：输入一维白光光变曲线，输出黑子参数（位置、面积）与可分辨源数；它是“反演—参数化—渲染”三段式链路的第一段。

## 目录

| 子目录 | 作用 | 关键产物 |
|---|---|---|
| `solar_dataset/` | 第一套 HMI 数据管线；生成 2017–2021 光变曲线；内置一份 PINN 运行副本 | `processed/08_lightcurve/`、`pinn_lc/out/amortized_v3.pt` |
| `pinn_lc/` | 独立 PINN 项目：可微正演、摊销网络初值、逐窗精修、Fisher 分析 | `out/amortized_v3.pt`、`pipeline.py` |
| `spot_count/` | 可分辨亏损源数 N 的 BIC/AIC 判定 | `count.py`、`api.py`、`out/` |
| `recognition/` | 从 HMI FITS 提取黑子真值（经纬度、MSH 面积、倾角） | `run_pipeline.py` |
| `SpotModel/` | 单黑子光变曲线的解析物理模型与标定 | `calibration_pairs.csv` |

`solar_dataset/pinn_lc` 是主链路运行时需要的副本，`pinn_lc` 是独立项目入口；两者内容高度重叠，改代码时要同步。

## 数据位置

- 反演唯一观测输入：`E:\project_2026\solar_dataset\processed\08_lightcurve\`
  - `lightcurve.csv`（1,410 帧）
  - `windows.jsonl`（444 窗，56 帧 × 24 h）
  - `phi_calib.json`
- 原始 HMI FITS：`E:\project_2026\solar_dataset\1_RawData\`
- 黑子真值：`E:\project_2026\solar_dataset\processed\06_master_records\master_records.csv`
- 第二套 512 数据集（识别与额外扩散实验使用）在 `99_support/solar_lightcurve_dataset_2/`，不是报告中的 240² 渲染数据集。

数据本体没有复制进本包，详见 [`../../01_dataset_guide/README.md`](../../01_dataset_guide/README.md)。

## 怎么跑

```powershell
cd E:\project_2026\GitHub_Upload\02_projects\01_inversion

# PINN
python .\pinn_lc\selfcheck_lc.py
python .\pinn_lc\train_lc.py --epochs 500
python .\pinn_lc\evaluate_lc.py

# 数目判定
python .\spot_count\count.py --profile d1

# 黑子识别
python .\recognition\run_pipeline.py
```

PINN 相关脚本也可以从项目根用 `python -m` 调用；`recognition` 建议使用原项目的 sunpy 环境。

## 结题报告里的边界

- 群体级“面积—亏损”关系可定标：444 窗 r = 0.919，斜率 0.326，与 α_eff = 0.3251 一致。
- 逐窗位置不可辨识：Fisher 1σ 为经度 ±82°、纬度 ±143°；面积仅弱可辨识（±21.7%）。
- 数目判定输出的是**可分辨亏损源数**，不是黑子总数；极小期“有无黑子”二分类准确率为 96.4%，但群数精确率低于恒判众数基线。

## 依赖

Python 3.10、torch 2.2、numpy、scipy、astropy、sunpy。`pinn_lc` 的 README 与 `solar_dataset` 的旧路径文档中仍有 `F:` 盘符，当前实际路径是 `E:\project_2026`。
