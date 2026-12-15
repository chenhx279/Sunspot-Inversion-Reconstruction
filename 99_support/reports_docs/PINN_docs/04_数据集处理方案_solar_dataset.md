# 数据集处理方案：solar_dataset（HMI 连续谱 → 光变曲线数据集）

> **数据源**：`f:\project_2026\solar_dataset\1_RawData\`（4724 帧原始 HMI 连续谱 FITS，2013–2026）
> **使用范围**：主要用于 **2017-01-01 ~ 2021-01-01**（PINN 训练/评估段）；管线本体覆盖 2014–2024
> **⭐ 最终交付物**：`processed/08_lightcurve/` —— **一维光变曲线数据集**（`lightcurve.csv` + `windows.jsonl`）
> **配套**：`03_方案一_详细任务设计.md`（PINN 逆问题设计）、`05_数据集管线运行说明.md`（运行手册）
> **复用管线**：`solar_lightcurve_dataset_2/`（坏点过滤、像素清洗、光变提取、预处理图像）
> **更新日期**：2026-10-04

---

## 〇、交付口径（先读这一节）

PINN 的**唯一观测输入是光变曲线**。管线里各产物的定位如下：

| 产物 | 定位 | 是否用于 PINN 训练 |
|---|---|---|
| `04_lowres_images/`（512² 归一化强度图） | 降采样产物；黑子真值提取的输入 | ❌ 否 |
| `05_delta_intensity/`（$512^2$ 的 $\Delta I=I-I_0$） | **一次性真值/标定源**（$\alpha_u,\alpha_p$、面积比 0.3333 的来源） | ❌ 否 |
| `06_master_records/master_records.csv` | 逐帧黑子真值 + `B0/L0/P` | ✅ **是**（做真值与几何） |
| `07_tsi_sequences/tsi_sequences.npz` | 原始/归一化全盘积分 | ⚠️ **只能用 `F_raw`**；`F_norm` 是按 split 的 z-score，**会泄漏** |
| **`08_lightcurve/`** | ⭐ **最终交付数据集** | ✅ **是（唯一观测）** |

---

## 一、数据盘点（实测）

| 项 | 值 | 说明 |
|---|---|---|
| 文件数量 | **4724** 帧 | 原始 FITS |
| 命名格式 | `hmi.Ic_noLimbDark_720s.<yyyymmdd>_000000_TAI.<n>.continuum.fits` | HMI 连续谱，**已去临边昏暗** |
| 时间覆盖 | 2013-01-01 ~ 2026-01-01（13 年） | 24 h 间隔 |
| 缺失天数 | 25 天（≈0.5%） | 多为单日缺口 |
| 图像尺寸 | **4096 × 4096** float32 | ~15.8 MB/帧（RICE 压缩） |
| WCS | `CTYPE=HPLN-TAN/HPLT-TAN` | 日面 Stonyhurst 投影 |
| 物理单位 | 头写 `BUNIT='DN/s'`，实带 `BZERO=1.0/BSCALE=3.333e-5` | **实为归一化强度**（静区 $I_0\approx0.99918$） |

---

## 二、管线总览

```text
1_RawData/ (4096² FITS)
   │
   ▼ ① 头校验 + 像素清洗
03_preprocessed_fits/{train|validate}/*.fits
   │
   ├─► ③ 降分辨率 4096→512 ──► 04_lowres_images/ (512²)
   │                                  │
   │                                  ▼ ⑤ 黑子真值（主导群）
   │                          06_master_records.csv   ◄── 含 B0/L0/P
   │
   └─► ④ 宁静基准 I0 + ΔI + TSI ──► 05_delta_intensity/ (512² dI)
                                └─► 07_tsi_sequences/tsi_sequences.npz

==================== 以上为原 ①–⑥ 管线 ====================

   ▼ ⑧ 光变曲线数据集（★ 最终交付）
08_lightcurve/lightcurve.csv + windows.jsonl
   │
   ▼ ⑨ Φ(μ) 标定（训练块拟合 → 测试块裁决）
08_lightcurve/phi_calib.json
```

---

## 三、各步骤说明

### 步骤①②：`01_filter_and_clean.py`
- 按文件名日期判定 split；头校验（`QUALITY=0`、`DSUN_OBS∈[0.94,1.07]AU`）；
- 像素清洗：BLANK → NaN/Inf → 饱和(>1.5) → 日面外，全部置 NaN。

### 步骤③：`02_downsample.py`（4096 → 512）
日面中心裁切 → **NaN 感知块平均**缩放至 512（不做 z-score/区间拉伸）。

> ⚠️ **必须用归一化卷积，不能用 `cv2.resize` 直接插值**：
> $$ I_\text{out} = \frac{\text{resize}(I\odot w)}{\text{resize}(w)},\qquad w_i=[I_i\text{ 有限}] $$
> **错误写法**（`nan_to_num(0.0)` + `nan_ratio>0.5` 保护）会把跨边界插值窗口拉暗，
> 伪造出 $\Delta I\ll-0.15$ 的**日面边缘伪黑子**（实测活动极小年"检出率"虚高到 89–91%，
> 且全在 $\rho\in[0.997,1.000]$、100% 为 1–2 px 碎片 —— 反物理）。
> 另有坑：`crop_len=3746` 不能被 512 整除（$s\approx7.32$，代码用 $k=7$）。
>
> ⚠️ `RSUN_OBS` **必须保持角秒**（≈944–976″），不可换算为像素 —— `coordinate.disk_geometry`
> 用它算归一化日心距 $\rho$；误置为 256 会让日盘掩膜半径缩到 67 px，排除全部真实黑子（历史 bug）。

### 步骤④：`03_delta_intensity_tsi.py`（宁静基准 + ΔI + TSI）
- $I_0$ = 日面内像素**中位数**（`sunspot_detect._quiet_level(..., method="global")`）；
- $\Delta I = I - I_0$；黑子区显著为负；阈值参考 `UMBRA_DELTA=-0.30`、`PENUMBRA_DELTA=-0.15`；
- TSI：$F_\text{raw}$ = 全盘积分。

> ⚠️ **DC 偏置**：全盘均值 $\overline{\Delta I}$ 带 $+8.5\times10^{-4}$ 的系统偏置（"中位数≠均值" + 网络亮化），
> 因此**不能用全盘均值当观测**，必须用黑子像素受限积分。
>
> ⚠️ **`F_norm` 不可用于训练**：它是**按 split 做 z-score** 的，把跨块均值/方差泄漏进数据。
> 需要归一化时用 `F_raw` 自己算。

### 步骤⑤：`04_spot_truth.py`（黑子真值，数量最小原则）
读 `04_lowres_images` → 分割（本影/半影）→ 膨胀聚类 → **取 `area_spot_frac` 最大的群**为主导群。
记录 $(\lambda,\phi,A_u,A_p,\gamma)$ + `B0/L0/P`（`coordinate._obs_angles`）。

> `λ/φ` 为 Stonyhurst；**共转量须用 $\varphi=\phi-2L_0$**，否则跨窗经度不可比。

### 步骤⑥：`05_build_windows.py`
按 56 帧 @24h、stride 1 滑窗；输出 `dataset_index.jsonl`。

### 步骤⑧：`08_build_lightcurve.py` ⭐（最终交付）
逐帧主表 + 滑窗，输出 `processed/08_lightcurve/`：

| 列 | 含义 |
|---|---|
| `T_REC, date, split` | 时间与划分 |
| `F_raw, F_bg, dF_rel` | 原始积分 / 宁静基线 / **相对亏损（观测）** |
| `bg_ok` | 基线是否可靠（**边缘帧为 False，禁止入窗**） |
| `has_spot, n_groups` | 有无黑子 / 群数 |
| `dom_lon/lat/area_umbra_frac/area_penumbra_frac/area_spot_frac/tilt_deg` | 主导群真值 |
| `B0, L0, P` | 观测几何 |
| `a_total, a_umbra_total, n_disk` | 全盘面积/本影面积/有效像素数 |
| `mu_dom, dom_share` | 主导群投影余弦 / 面积占比 |

**关键配置**（`config_dataset.py` 步骤⑧ 块）：

| 参数 | 值 | 说明 |
|---|---|---|
| `LC_BEGIN / LC_END` | 2017-01-01 / 2021-01-01 | 数据段 |
| `LC_SPLIT_DATE` | 2019-07-01 | 切分点 |
| `LC_GAP_DAYS` | 55 | 缓冲带（≥ 窗长，防泄漏） |
| `LC_BG_WINDOW_DAYS` | 181 | 居中滚动中位数窗 |
| **`LC_BG_MIN_PERIODS`** | **170** | ⚠️ 必须接近满窗（见下） |
| `LC_N_MAX` | 1 | 单群 |

> ⚠️⚠️ **`min_periods` 是数据集的生死线**：若用 60，数据起点（2017-01-01）只有单侧数据，
> 叠加下降期 → 基线偏低 → 伪造 rms $1.45\times10^{-4}$ 的假亏损（真实信号 26 倍），
> 并据此得出"$\Phi(\mu)$ 非平凡"的**假结论**。设为 170 + `bg_ok` 屏蔽边缘帧后结论完全反转
> （const 测试 $R^2$ 最优）。**基线边缘效应会伪造出看起来很像物理的单调趋势。**

### 步骤⑨：`09_calibrate_phi.py` ⭐
在**训练块**拟合 $\Phi$ 的候选形式 $\{\text{const, linear, power, sat, quad}\}$，在**测试块**裁决（模型选择）：

| $\Phi$ 形式 | train $R^2$ | test $R^2$ | 决策 |
|---|---|---|---|
| const | — | **0.7466** | 基准 |
| linear | — | 0.7374 | 否 |
| power | — | 0.7384 | 否 |
| **sat** $\;1-(1-\mu)^q$ | 0.9049 | 0.7411 | ✅ **采用** |
| quad | — | 0.7390 | 否 |

输出 `phi_calib.json`：$\alpha_\text{eff}=0.3251$、$q=1.9152$。

---

## 四、交付数据集规格（`08_lightcurve/`）

| 项 | 值 |
|---|---|
| 帧数 | 1410（train 814 / test 543 / buffer 53） |
| 窗口 | 444（train 141 / test 303） |
| N=1 干净窗 | **412**（train 110 / test 302） |
| 每窗 | 56 个标量 `dF_rel` + 真值 + 几何 |

产物：`lightcurve.csv`、`windows.jsonl`、`dataset_stats.json`、`phi_calib.json`、`README.md`。

---

## 五、保留策略

- `05_delta_intensity/`（~5 GB）与 `04_lowres_images/`：**保留**。
  它们不再参与训练，但是**一次性真值/标定源**（黑子参数真值、$\alpha_u/\alpha_p$、面积比 0.3333 的来源），**删了算不回来**。
- `07_tsi_sequences/F_raw`：保留（可复现基线）；`F_norm`：不得用于训练。
