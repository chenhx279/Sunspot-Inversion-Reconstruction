# -*- coding: utf-8 -*-
"""
config.py —— spot_count 独立项目的集中配置
==========================================
本项目只做一件事：**从一维光变曲线判定「可分辨亏损源数」N_eff**。
它不依赖 `solar_dataset/pinn_lc`，可单独运行。

两个数据 profile
----------------
d1  `solar_dataset/processed/08_lightcurve/windows.jsonl`
    444 窗 × 56 帧（1 天），观测 = dF_rel（>0 表示比基线暗），
    幅度为物理量（相对通量亏损），α_eff 与面积可直接标定。
    带 `n_groups` 真值 → 可做真值对比。

d2  `solar_lightcurve_dataset_2/06_dataset_index/dataset_index.jsonl`
    **3040 样本** × 32 帧（1 天），观测 = −F_norm（逐段 z-score）。
    ⚠️ 只有归一化通量，**幅度无物理标定** → 只能估 N，不能估绝对面积；
       因此该 profile 用 α_eff=1、面积作为抽象幅度处理。
    ✅ **真值已补**（2026-08）：`build_d2_truth.py` 调 `recognition` 在 4096
       原生 FITS 上逐帧分割成团，3275 帧 / 8750 群；`build_d2_windows.py`
       聚合成 3040 个窗口的 `n_peak`。经度 Stonyhurst/CMD（西正），
       面积去投影真实 MSH。低峰期（03_data 2019–2021）n_peak 众数 = 1。
    ⚠️ Φ(μ) 未在 d2 上标定，默认沿用 d1 的形态，结果属**暂定**。
"""
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "out")
PROJECT = os.path.dirname(ROOT)

# ---------------------------------------------------------------- d1
D1_LC = os.path.join(PROJECT, "solar_dataset", "processed", "08_lightcurve")
D1_INDEX = os.path.join(D1_LC, "windows.jsonl")
D1_PHI = os.path.join(D1_LC, "phi_calib.json")

# ---------------------------------------------------------------- d2
D2_ROOT = os.path.join(PROJECT, "solar_lightcurve_dataset_2")
D2_INDEX = os.path.join(D2_ROOT, "06_dataset_index", "dataset_index.jsonl")
D2_GEOM_CACHE = os.path.join(OUT, "geom_d2.npz")

# ------------------------------------------------- 活动自适应分档（须在 PROFILES 之前）
#: 活动自适应 N_MAX 分档：((amp 上界, N_MAX), ...)，按序取第一个满足的档。
#: `amp = p99(y) − p1(y)` 是**纯输入**的活动代理量（推理时即可得）。
#:
#: 实测依据（d2p profile，2507 窗，真值来自 recognition，真值口径 =
#: 活动最强帧群数 n_at_area_max，与 d1 报告的 n_at_peak 同义）。
#: 按 amp 分层看真值 n_peak 的上界：
#:   amp<1.0e-4  → 526 窗，分布 {0:246, 1:264, 2:15, 3:1} → 99.8% ≤ 2
#:   amp<2.0e-4  → 689 窗 → 88.8% ≤ 2
#:   amp<2.5e-4  → 760 窗 → 83.9% ≤ 2（03_data 的 p90 = 2.26e-4）
#: ⇒ 低档边界取 **2.5e-4**（覆盖 03_data 的 84%，且仍保证 83.9% 的窗 N≤2）。
#:
#: 实测成绩（03_data，578 窗，d2p + 本分档 + λ=0）：
#:   2019 段(263 窗) acc=77.2% MAE=0.27 过检=14.4% 要/不要=97.0%
#:   2020+ 段(315 窗) acc=47.0% MAE=0.55 漏检=37.5%
#:   无黑子窗(246) acc=100.0%
#: 对照（同一真值口径，数字可用 out/pred/*.json 复算）：
#:   固定 N_MAX=3 + λ=10（d1 的配置）      → 53.6%
#:   用 z-score 口径（d2 profile，685 窗）  → 51.2%
#:
#: 为什么高活动档也只能给 3：d2 的窗只有 **32 帧 = 32 天 ≈ 1.2 个自转周期**，
#: 活动期的 n_peak 实测可达 12（2013/2022-2024/2025-2026 峰值），多源轮廓
#: 在 1.2 个周期内互相重叠、在光变曲线上不可分离。此时 N_MAX=3 的输出
#: **只是下界**，必须标 `identifiable=False`，不能当准确值报。
#: 实测佐证：01/04/05_data 在 N_MAX≤3 下 acc=0%、miss=100%。
ACT_BANDS = ((2.5e-4, 2), (float("inf"), 3))

#: 判定「结果可作为一个准确值报告」的 amp 上界（仅对物理标定 profile 有意义）。
AMP_IDENTIFIABLE = 2.5e-4

#: 活动自适应分档**仅适用于物理标定口径**（d1 / d2p）。z-score 口径（d2）
#: 的 amp 是 O(1) 量级、无物理含义（实测 4.70），套用物理阈值会
#: 把所有窗都判成"不可辨识"，故该 profile 显式设为 None（用固定 N_MAX）。
AMP_BANDS_PHYSICAL = ACT_BANDS

PROFILES = {
    "d1": dict(
        name="d1",
        kind="windows_jsonl",
        index=D1_INDEX,
        phi_json=D1_PHI,
        deficit_sign=+1.0,        # dF_rel 已是「亏损为正」
        alpha_eff=None,           # None = 用 phi_calib.json 的标定值
        area_bounds=(1e-9, 5e-3),
        sigma_floor=1.05e-5,
        base_bound=1e-3,          # 基线 β 的对称边界（dF_rel 量级）
        use_phi_default=True,
        has_truth=True,
        # ---- N 判定（在 train 165 窗上选出，不碰测试集）----
        # base_ord=2：经度改为 Stonyhurst + Φ 遮挡后，在 train 上
        #             base_ord=2 与 3 基本持平（27.9% vs 25.5%），取更简单的 2。
        base_ord=2,
        # criterion="aic"：惩罚 2k。d1 上 train 27.9%，BIC 19.4%。
        criterion="aic",
        # min_n=1：d1 的 444 个窗 n_groups_max **最小为 1**（窗口只从有黑子的
        #   日子构造），所以 N=0 在本数据集上从不成立。放开 N=0 会让大量
        #   低信噪窗被判 0，而那些窗在真值上不是 0。
        min_n=1,
        n_max=3,
        n_penalty=10.0,
        # d1 的窗长 56 帧（≈2 个自转周期），且窗口只从有黑子的日子构造，
        # 活动代理量的分布与 d2 不可比 → 用固定 N_MAX=3。
        amp_bands=None,
        # 56 帧跨 2 个自转周期，多源轮廓能被充分扫到；N_MAX=3 + λ=10
        # 已在 279 个 held-out 窗上验证（n_at_peak 59.1%，过检 1.1%）。
        identifiable="always",
    ),
    "d2": dict(
        name="d2",
        kind="d2_index",
        index=D2_INDEX,
        phi_json=None,
        deficit_sign=-1.0,        # F_norm 是「亮度为正」，取负得亏损
        alpha_eff=1.0,            # 幅度未标定 → 面积仅为抽象幅度
        area_bounds=(1e-9, 1e3),
        sigma_floor=1e-6,
        base_bound=None,          # None = 按每窗数据尺度自适应
        use_phi_default=True,
        # ---- 真值（2026-08 用 recognition 现算，见 build_d2_truth.py）----
        # 3345 帧 → 3040 窗，逐群记录 8750 个；经度 Stonyhurst/CMD、西正。
        has_truth=True,
        # min_n=0：d2 的窗从**所有日子**构造（不像 d1 只从有黑子的日子），
        #   n_peak=0 的窗占 8.2%（249/3040），是真的没有黑子 → N=0 合法。
        min_n=0,
        # base_ord / criterion 沿用 d1 的选择（d2 尚未单独标定）。
        # ⚠️ d2 的幅度是逐段 z-score、无物理标定，α_eff=1 只为让面积成为
        #    「相对亮度亏损」的抽象尺度，**不可当作 MSH 面积**。
        base_ord=2,
        amp_ord=1,
        criterion="aic",
        # 活动自适应：n_max=None + amp_bands=None → 固定 N_MAX=3。
        # z-score 幅度无物理标定，不能用物理 amp 阈值分档。
        n_max=None,
        n_penalty=0.0,
        amp_bands=None,
        identifiable=False,
    ),
    # ---------------------------------------------------------------- d2p
    # d2 的**物理标定**版本：观测改用 dF_rel = (F_bg − F_raw)/F_bg
    # （F_bg = F_raw 的 181 天居中滚动中位数），与 d1 逐字同口径。
    #
    # 为什么单列一个 profile：z-score 抹掉了活动周的绝对亮度差异，
    # 使 α_eff 只能是 1、σ 估计被压低 → N 判定系统性过检（实测 03_data
    # 过检 32%）。dF_rel 幅度是物理量，可以直接沿用 d1 的 α_eff / σ_floor /
    # area_bounds，不需要为 d2 单独标定。
    "d2p": dict(
        name="d2p",
        kind="d2_index",
        index=D2_INDEX,
        phi_json=D1_PHI,          # 幅度已是物理量 → 可直接用 d1 的 Φ 标定
        flux_source="df_rel",
        deficit_sign=+1.0,        # dF_rel 已定义成「亏损为正」
        alpha_eff=None,           # None = 用 phi_calib.json 的标定值
        area_bounds=(1e-9, 5e-3),  # 同 d1
        sigma_floor=1.05e-5,      # 同 d1 的 SIGMA_OBS
        base_bound=1e-3,          # 同 d1
        use_phi_default=True,
        has_truth=True,
        min_n=0,
        base_ord=2,
        amp_ord=1,
        criterion="aic",
        # 活动自适应：n_max=None → 用 amp_bands（=ACT_BANDS）按窗内 amp 选
        n_max=None,
        n_penalty=0.0,
        amp_bands=AMP_BANDS_PHYSICAL,
        # 32 帧只覆盖 1.2 个自转周期：低活动期 N 可靠，峰年期只是下界。
        identifiable="by_amp",
    ),
}

# ---------------------------------------------------------------- 经度口径
#: **本项目的经度一律为 Stonyhurst（CMD，中央子午距）**，相对地球视线方向、
#: 向西为正、范围 [-180, 180]。
#:
#: LON_CMD_MAX = **输出/写 token** 时允许的 |CMD| 上限。黑子只在 |CMD| < 90°
#: 的可见日面上才能被看到；背面（|CMD| > 90°）被遮挡、对通量贡献为 0，
#: 因此不作为**结论**输出（也不会写进 sunspot_Sora 的条件 token）。
LON_CMD_MAX = 90.0

#: LON_FIT_CMD = **拟合**时对 |CMD@t0| 的上界。
#: None = 不限制（Λ 自由在 [0,360)，背面由 Φ 遮挡自然处理）。
#: ⚠️ 为什么不默认限制：d1 的窗是 56 帧 = 55 天 ≈ **2 个自转周期**，
#:    黑子在窗口起点位于背面是完全正常且物理的；若强行限制在可见半球，
#:    会把 41% 的合法解削到边界上（实测）。限制只在 16 帧（0.63 周期，
#:    覆盖不到一整个自转）这种短窗上才合理，届时可显式设为 80。
LON_FIT_CMD = None

# ---------------------------------------------------------------- 字典网格
GRID_LON = tuple(float(v) for v in range(0, 360, 10))     # 共转经度候选（旧）#: 候选经度网格：**Stonyhurst/CMD@t0**，范围由 LON_CMD_MAX 决定
GRID_CMD = tuple(float(v) for v in range(int(-LON_CMD_MAX), int(LON_CMD_MAX) + 1, 10))
GRID_LAT = (-30.0, -15.0, 0.0, 15.0, 30.0)
MIN_SEP_DEG = 12.0          # 已选源的经度排斥半径（防重复选同一个峰）

SLOPE_MAX = 4.0             # log 面积斜率上限（窗内 ≤ e^4 倍变化）

# ---------------------------------------------------------------- 拟合默认
N_MAX = 3                   # 注：d1 实测放宽到 5 不收敛，N>1 不可定
BASE_ORD = 2                # 基线：二次多项式（181 天滚动中位的窗内缓变）
AMP_ORD = 1                 # 面积：log 线性（增长 / 衰减）
BIC_REL_TOL = 3.0           # ΔBIC < 3 判为「不可区分」

# ---------------------------------------------------------------- d1 实测常数
SIGMA_OBS = 1.05e-5         # 单帧观测噪声（宁静帧 |dF| 中位）
DROT_RESIDUAL = 1.31        # d(lon−2L0)/dt，°/day（仅诊断用）

#: 可检出性下限：源的峰值贡献（A·Φ）至少达到 MIN_SNR 倍噪声，
#: 否则该源视为「不可检出」，对应 N 不成立。
#: 用途：Φ 遮挡修正后 |CMD|→90° 的源贡献为 0，但仍能靠微小 χ² 下降骗过
#: BIC/AIC（罚项是常数，与信号强弱无关）。实测不加此判据时大量解贴在 ±90°。
MIN_SNR = 1.0

#: 每多一个源的**额外**惩罚（单位：χ²）。总罚 = 2k（AIC） + N_PENALTY·N。
#:
#: 用途：N 在白光光变曲线上本就不易分辨（见 report §11：零假设标定下
#: 「假源」吸收的 Δχ² 与真实弱源同量级）。既然无法可靠判定 N，
#: 更稳妥的策略是**显式偏向稀疏**：宁可少画一个源，也不要多画。
#:
#: 取值依据（**不按 train/test 准确率选**，因为两个时期的标签众数相反：
#: train 是活动期 n_peak 众数=3、test 是极小期众数=1，任何按准确率选的
#: λ 都会在另一期反向）：
#:   10 ≈ 2.5·ln(T)  —— 每加一个源要付出「2.5 倍 BIC 参数罚」的证据量。
#:   实测（test 279 窗）：
#:     λ=0  → 平均 N 1.48, 过检 16.5%, n_peak 准确率 43.0%
#:     λ=10 → 平均 N 1.16, 过检  1.1%, n_peak 准确率 59.1%
#:     λ→∞  → 平均 N 1.00（退化为恒判 N=1）, n_peak 73.1%
#: 取 10 的理由：几乎消除过检（1.1%），但仍保留检出多源的能力
#: （λ→∞ 会彻底放弃多源，n_groups_max 准确率从 30% 掉到 14%）。
N_PENALTY = 10.0

# ------------------------------------------------------- 活动自适应（d2）
#: 每多一个源的额外罚之**profile 级覆盖**。d1 用全局 `N_PENALTY=10`；
#: d2p（物理标定）实测 λ=0 更好，理由见 ACT_BANDS 的说明。
#:
#: 为什么 d1 与 d2 的最优 λ 相反
#:   d1 的窗只从**有黑子**的日子构造（n_groups_max 最小为 1），且测试集
#:   整段在极小期 —— 稀疏罚的作用是压制「把噪声当第二个源」的过检。
#:   d2 的窗从**所有**日子构造，低峰期真值就是 0/1/2，λ 再压就会把
#:   「有 1 个源」压成 0（实测 λ=10 时 2020+ 段漏检 55.9%）。
#: 因此 λ 必须与数据口径绑定，不能全局统一。
PROFILE_PENALTY = {"d1": 10.0, "d2": 0.0, "d2p": 0.0}

#: 已实测（见 report §9.4）：n_starts=3 只把 ΔCMD 从 32.4° 改善到 31.4°，
#: 却让单窗耗时 ×3 ⇒ **不值得**。保留该实现（可用 n_starts=3 显式开启），
#: 默认置 1。它的价值是**证伪了「陷在局部极小」这个猜测**，
#: 从而把排查方向从初值转到别处（真值口径、Φ 形式、基线阶数）。
N_STARTS = 1


def profile(name):
    """取 profile 配置（含默认值合并）。"""
    if name not in PROFILES:
        raise KeyError(f"未知 profile: {name}（可选 {sorted(PROFILES)}）")
    p = dict(PROFILES[name])
    p.setdefault("base_ord", BASE_ORD)
    p.setdefault("amp_ord", AMP_ORD)
    p.setdefault("criterion", "bic")
    p.setdefault("min_n", 0)
    return p


def ensure_out():
    os.makedirs(OUT, exist_ok=True)
    return OUT
