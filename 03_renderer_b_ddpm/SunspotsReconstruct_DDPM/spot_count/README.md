# spot_count —— 从一维光变曲线判定「可分辨亏损源数」

独立小项目，与 `solar_dataset/pinn_lc`（逐窗参数反演）解耦，只回答一个问题：
**这条光变曲线里能分辨出几个亏损源？**

> ⚠️ 输出是**可分辨亏损源数** $N_{\rm eff}$，**不是黑子总数**。经度间隔太近、
> 幅度太小的群会被并成 1 个源（面积/幅度相加）——这是信息论下限，不是优化不足。
> 群内多个斑点（本影/半影细结构）在光变曲线上完全不可分。

## 快速开始

```powershell
$PY = "E:\Anaconda\envs\opensora12\python.exe"
cd F:\project_2026\spot_count

& $PY count.py --profile d1                    # 444 窗（有真值）
& $PY count.py --profile d2                    # 3040 样本（无真值）
& $PY count.py --profile d2 --limit 50         # 冒烟
& $PY count.py --profile d1 --use-phi 0        # 消融 Φ≡1
& $PY count.py --profile d1 --base-ord 0 --amp-ord 0   # 最简模型（对照）

& $PY inject.py --profile d1                   # 注入—回收标定（有效域）
& $PY inject.py --profile d2
```

## 方法

正演：

$$dF(t)=\beta(\tau)+\sum_{k=1}^{N}A_k(\tau)\,\alpha_{\rm eff}\,\Phi(\mu_k(t))+\varepsilon,
\qquad \tau=t/T_{\rm win}$$

$$\mu_k=\sin\lambda_k\sin B_0+\cos\lambda_k\cos B_0\cos(\ell_k-L_0)$$

**两项 nuisance 必须建模**，否则多余自由度会被用来"补源"：

| 项 | 形式 | 为什么 |
|---|---|---|
| $\beta(\tau)$ | 二次多项式 | 滚动中位基线在窗内缓变 |
| $A_k(\tau)$ | log 线性 | 黑子面积的增长/衰减 |

（实测：d1 不建模时 66% 的窗被逼到 $N=N_{\max}$，建模后降到 25%。）

三步流程：

1. **字典匹配滤波** — 共转经度（10° 步长）× 纬度（5 档）建模板，非负投影选峰，得到候选经纬度；
2. **嵌套拟合** — 对 $N=1..N_{\max}$ 依次做联合非线性最小二乘（经纬度 + 基线 + 幅度演化）；
3. **BIC 模型比较** — $P(N\mid dF)\propto e^{-\mathrm{BIC}_N/2}$，$\hat N=\arg\max P$，$\Delta\mathrm{BIC}<3$ 记为"不可区分"。

## 文件

| 文件 | 职责 |
|---|---|
| `config.py` | 路径、三个数据 profile、字典网格、拟合默认、活动自适应分档 |
| `phi.py` | Φ(μ) 的 numpy 实现（无 torch 依赖）、μ 与模板 |
| `data.py` | 统一读样本；d2 的 B0/L0 由 `T_REC` 经 sunpy 计算并缓存；d2 真值接入 |
| `count.py` | **核心估计器** + 批量 + CLI |
| `api.py` | **对外门面** `estimate_n() → NEstimate`（含候选峰种子、JSON 往返），供 PINN 侧调用 |
| `inject.py` | 注入—回收、有效域曲线、出图 |
| `build_d2_truth.py` | 调 `recognition` 为 d2 逐帧算黑子真值（4096 原生） |
| `build_d2_dflux.py` | d2 的物理标定 `dF_rel`（181 天居中滚动中位基线） |
| `build_d2_windows.py` | 逐帧真值 → 窗口真值（三种口径） |
| `eval_d2.py` | d2 + recognition 真值的**分层**评估；`--save-pred` 落盘逐窗预测 |
| `plot_d2_results.py` | 出三张图（真值核查 / 配置对比 / 活动分档） |
| `out/` | 全部产物（`count_*.json`、`inject_*.json`、`fig_*.png`、`geom_d2.npz`） |
| `d2_truth/` | d2 真值表（`frames_*.csv` / `groups_*.csv` / `d2_windows.csv` / `d2_dflux.npz`） |

## 两个 profile

| | d1 | d2 | d2p |
|---|---|---|---|
| 索引 | `solar_dataset/processed/08_lightcurve/windows.jsonl` | `solar_lightcurve_dataset_2/06_dataset_index/dataset_index.jsonl` | 同 d2 |
| 样本 | 444 窗 × 56 帧（1 天） | **3040 样本 × 32 帧（1 天）** | 同 d2（基线可定义者 2507） |
| 观测 | `dF_rel`（亏损为正，物理量） | `−F_norm`（逐段 z-score） | **`dF_rel`**（物理标定，同 d1） |
| 幅度 | 物理标定，α_eff=0.325 | **无标定** → α_eff=1，幅度为抽象量 | 物理标定（复用 d1 的 Φ） |
| 真值 | 有（`n_groups`） | **有（recognition 现算）** | **有** |
| 噪声 σ | 1.05×10⁻⁵（实测） | 由数据 MAD 估计 | 1.05×10⁻⁵（同 d1） |

`d2p` 是本轮新增的**物理标定** profile：`build_d2_dflux.py` 用
`dF_rel = (F_bg − F_raw)/F_bg`（`F_bg` = `F_raw` 的 181 天居中滚动中位数，
与 `solar_dataset/08_build_lightcurve.py:122` 逐字一致）把 d2 的
`flux_sequences.npz::F_raw` 换算成与 d1 同口径的物理亏损量。
z-score 口径抹掉了活动周的绝对亮度差异，使 σ 被低估、N 系统性过检
（实测 03_data 过检 32%）；d2p 复用 d1 的 α_eff/σ_floor/area_bounds 后过检降到 15%。

## d2 的黑子真值（2026-08 补）

```powershell
& $PY spot_count\build_d2_truth.py          # 3308 帧 → 3275 帧 / 8750 群（约 46 min，5 进程）
& $PY spot_count\build_d2_dflux.py          # 物理标定 dF_rel
& $PY spot_count\build_d2_windows.py        # 聚合到 3040 个窗口
& $PY spot_count\eval_d2.py --profile d2p --split both --tag d2p/adapt/lam0 `
      --save-pred spot_count\out\pred\d2p_adapt_lam0.json
& $PY spot_count\plot_d2_results.py         # 出三张图 → out/fig_d2_*.png
```

`build_d2_truth.py` 直接调 `recognition` 在 **4096 原生 FITS** 上分割
（不降采样：`MIN_GROUP_AREA_MSH=20` 在 512 图上只剩 ~1.5 px 半径，小群会被抹掉）。
经度是 **Stonyhurst/CMD**（`coordinate.pix_to_helio`，不加 L0、向西为正），
面积是**去投影真实面积** MSH，0 错误。

⚠️ **三个真值口径不要混用**（`build_d2_windows.py` 同时产出）：

| 字段 | 含义 | 用途 |
|---|---|---|
| `n_at_target` | 重建目标帧（d2 的 `target_T_REC` = 窗末帧）的群数 | 图像重建任务 |
| `n_at_area_max` | **活动最强帧**（总面积最大）的群数 | **与 d1 报告的 `n_at_peak` 严格同义**，横向比较用 |
| `n_peak` | 窗内最大群数 | N 可辨识性分析 |

极小期窗末常常正好无黑子（03_data 的 target 帧含黑子率仅 21.2%），
而 d1 的 `n_at_peak` 取的是面积最大帧 —— 两者不是同一类量，混用会得到反向结论。


## 已得结论

### d1（444 窗）

`N_hat` 分布 0:200 / 1:14 / 2:120 / 3:110；`n_groups_max==1` 的 68 窗全部判 0；
与真值精确率 0.320（corr +0.46）。`N_max` 放宽到 5 不收敛 → **真实数据 N>1 不可定**。

注入—回收（`inject.py --profile d1`，**与线上判定同配置**：`criterion=aic`、
`min_n=1`、`λ=10`、`base_bound=1e-3`）：

| 项目 | 结果 | 说明 |
|---|---|---|
| 纯噪声虚警率 | **不适用** | d1 profile 强制 `min_n=1`，N=0 **不可表达**；线上 d1 的预测分布也只有 {1,2,3} |
| 单源正确率 | 1.000 | 位置误差中位 1.5° |
| 双源正确率 | 0.123 | Δℓ=40–60° 为 0（低于分辨率） |
| 三源正确率 | 0.333 | n=15，样本少 |

⚠️ 这三条曲线早先是在 `criterion="bic"` + `min_n=0`（即 `count.estimate` 的默认值）
下测的，与线上 d1 的实际配置不一致，已修正为按 profile 取参数。
「虚警率 0.000」是旧口径的产物；按线上配置，d1 从结构上就无法输出 N=0。

### d2 + recognition 真值（3040 窗，32 天窗）—— 本轮新结论

真值口径 = `n_at_area_max`（活动最强帧群数，与 d1 的 `n_at_peak` 同义）。
`d2p` profile + 活动自适应 `N_MAX` + λ=0，2507 个可用窗：

| segment | n | 真值众数 | acc | 要/不要 | 说明 |
|---|---|---|---|---|---|
| 01_data 2013 峰年 | 559 | 7 | 4.1% | 100% | 真值远超 N_MAX=3 |
| 02_data 2016–18 下降 | 573 | 3 | 30.0% | 98.8% | |
| **03_data 2019–21 极小** | 578 | **1** | **60.7%** | 78.2% | **2019 段 77.2%，MAE 0.27** |
| 04_data 2022–24 上升 | 586 | 5 | 4.3% | 100% | |
| 05_data 2025–26 峰年 | 211 | 4 | 1.4% | 100% | |

**分层结论（唯一可对外报告的口径）**：

| 分层 | n | acc | MAE | 要/不要 |
|---|---|---|---|---|
| 可辨识窗（`amp ≤ 2.5e-4`） | 760 | **55.5%** | 0.46 | 82.5% |
| 　其中 03_data 低峰期 | 536 | **64.7%** | 0.35 | 76.5% |
| 不可辨识窗（`amp > 2.5e-4`） | 1747 | 8.7% | 2.47 | **100%** |

`amp = p99(y) − p1(y)` 是**纯输入**的活动代理量。分档依据：`amp<1.0e-4` 时
真值 99.8% ≤ 2；`amp<2.5e-4` 时 83.9% ≤ 2（03_data 的 p90 = 2.26e-4）。

**三条对照都指向同一结论**（同一真值口径；d2p 需物理基线，窗数少 107）：

| 配置 | 可用窗 | 03_data acc | 2019 段 acc |
|---|---|---|---|
| d2（z-score）+ N_MAX=3 + λ=10 | 685 | 51.2% | 61.6% |
| d2p（物理）+ N_MAX=3 + λ=10 | 578 | 53.6% | 75.3% |
| **d2p + 活动自适应 + λ=0** | 578 | **60.7%** | **77.2%** |

比 d1 报告的 59.1%（279 窗）高 18 个百分点，且 `N_PENALTY` **在 2019 与 2020+
两段同向最优**（λ 从 0→10，2019 从 77.2%→75.3%，2020+ 从 47.0%→35.6%），
这是第一次没有出现「train/test 反向」。

⚠️ **峰年期（01/04/05）acc≈0 不是 bug**：真值 n 达 7–9，而 32 帧窗内多源轮廓
互相重叠、在光变曲线上不可分离，`N_MAX=3` 结构性不可能命中。此时
`estimate_n()` 返回 `extra["identifiable"]=False`，`n_hat` 只能当**下界**用。

### d1 旧结论（保留）

## 结论边界

- 输出是**可分辨亏损源数**及其后验，不是黑子总数；
- 绝对 N 未收敛（加源总能降低残差）→ 只能作为**下界**与**相对比较**使用；
- 可靠域由 `inject.py` 的三条曲线定义；
- 若需绝对黑子数（含群内多个小斑点），一维光变曲线不可能，必须回到图像、磁图或多波段观测。
