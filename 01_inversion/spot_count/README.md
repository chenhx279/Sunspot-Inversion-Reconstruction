# spot_count（工程包说明）

原位置：`E:\project_2026\spot_count`

## 项目做什么

从一维光变曲线判定“能分辨出几个亏损源”。输出是**可分辨亏损源数 N_eff**，不是黑子总数；经度太近、幅度太小的源会合并。

方法主线：共转模板匹配滤波 → 嵌套非线性最小二乘 → BIC/AIC 模型比较，并用注入—回收评估有效域。

## 本目录保留了什么

- `count.py`：核心估计器；
- `data.py`、`api.py`、`config.py`：数据读取、对外门面与配置；
- `inject.py`、`eval_d2.py`：注入—回收与 d2 评估；
- `build_d2_truth.py`、`build_d2_windows.py`、`build_d2_dflux.py`：d2 真值与物理标定；
- `out/`：紧凑结果、图和 `geom_d2.npz`；
- 原文 `README_FULL.md`、`D2_TRUTH_REPORT.md`。

没有复制：`d2_truth/`（约 37 MB 的 d2 真值表）；它是派生真值数据，路径见下。

## 数据

- d1：`E:\project_2026\solar_dataset\processed\08_lightcurve\`（444 窗，56×24 h）
- d2：`E:\project_2026\solar_lightcurve_dataset_2\06_dataset_index\dataset_index.jsonl`（3,040 窗，32×24 h）
- d2 真值：`E:\project_2026\spot_count\d2_truth\`（3,275 帧 / 8,750 群，约 37 MB）
- 对应关系见 [`../../../01_dataset_guide/README.md`](../../../01_dataset_guide/README.md)。

## 怎么跑

```powershell
python count.py --profile d1
python count.py --profile d2
python inject.py --profile d1
python eval_d2.py --profile d2p --split both --tag d2p/adapt/lam0
```

`build_d2_truth.py` 会把 `recognition` 的结果写到 `d2_truth/`，这一过程较慢（约 46 分钟），且需要 dataset_2 的 4096 FITS。

## 注意

- 不要将 N_eff 当作黑子总数。
- 峰年期真值源数常超过 `N_MAX=3`，此时 `estimate_n()` 的 `identifiable=False`，`n_hat` 只能当下界。
- 原 README 中的 `F:` 路径已迁移到 `E:\project_2026`。
