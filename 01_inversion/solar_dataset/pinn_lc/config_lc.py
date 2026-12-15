# -*- coding: utf-8 -*-
"""
config_lc.py —— 光变曲线 PINN 的集中配置
=========================================
观测：**一维时序光变曲线**（每帧一个标量 dF_rel），窗口 56 帧。
       ⚠️ 这是本项目**唯一**的观测输入；不存在逐像素 ΔI 场。

反演目标（N=1 单黑子）：
    q(t) = (lon(t), lat(t), A_u(t), A_p(t))      每帧 4 个参数

正演（见 docs/09 标定）：
    dF_hat(t) = α_eff · [A_u + A_p](t) · Φ( μ(t) )
    μ = sin(lat)·sin(B0) + cos(lat)·cos(B0)·cos(lon − L0)

实测依据（2017-01~2021-01，`processed/08_lightcurve/`）：
    · 面积信息强：corr(a_total, dF_rel)=0.908，线性 R²=0.82
    · Φ(μ) 非平凡（位置可观测但弱）：Φ 动态范围 1.36，ΔR²=+0.12
    · **单帧 SNR ≈ 1.4** ⇒ 必须多帧联合 + 物理正则
"""
import os

# ---------------------------------------------------------------- 路径
# 迁移后不再写死磁盘号：优先读 SUNSPOT_DATASET，其次按本文件位置自动定位。
#   - 原始布局：solar_dataset/pinn_lc/config_lc.py  -> DS = .../solar_dataset
#   - 独立副本：pinn_lc/config_lc.py（与 solar_dataset 同级）-> DS = .../solar_dataset
_HERE = os.path.dirname(os.path.abspath(__file__))
_PARENT = os.path.dirname(_HERE)
if os.environ.get("SUNSPOT_DATASET"):
    DS = os.environ["SUNSPOT_DATASET"]
elif os.path.isdir(os.path.join(_PARENT, "processed", "08_lightcurve")):
    DS = _PARENT
else:
    DS = os.path.join(_PARENT, "solar_dataset")
PROC = os.path.join(DS, "processed")
P_LC = os.path.join(PROC, "08_lightcurve")
LC_CSV = os.path.join(P_LC, "lightcurve.csv")
WINDOWS = os.path.join(P_LC, "windows.jsonl")
PHI_CALIB = os.path.join(P_LC, "phi_calib.json")
OUT_DIR = os.path.join(DS, "pinn_lc", "out")

# ---------------------------------------------------------------- 数据
WINDOW = 56              # 帧（@1 天）
SPLIT_TRAIN = "train"
SPLIT_VALID = "validate"
TRAIN_RANGE = ("2017-01-01", "2021-01-01")

# ---------------------------------------------------------------- 模型
HIDDEN = 64              # MLP 宽度（观测很稀疏 ⇒ 刻意用小网络）
N_LAYERS = 3
FOURIER_K = 4            # 傅里叶时间特征频率个数
N_MAX = 3                # 多源反演上限（数目判定的 n_max；单源训练用 n_max=1）
MIN_SEP_DEG = 20.0       # 源间最小角距（低于此值视为同一源；也是 model 的硬间隔下界）

# ---------------------------------------------------------------- 损失权重
# ⚠️ 数据项按噪声方差归一（SNR≈1.4 ⇒ 噪声主导，必须给物理项足够权重）
LAM_DATA = 1.0
LAM_ODE = 1.0            # 共转经度守恒 dφ/dt≈0
LAM_SMOOTH = 0.1         # 时间曲率
LAM_BAND = 1.0           # |lat| ≤ 40°
LAM_RATIO = 0.3          # A_u/(A_u+A_p) ≈ 0.33
LAM_HEMI = 0.3           # 半球一致性
LAM_SEP = 0.5            # 多源时的源间分离惩罚权重（软惩罚，硬间隔在 model 里）

# ---------------------------------------------------------------- 物理常数（实测）
DROT_RESIDUAL = 1.31     # d(lon − 2·L0)/dt ≈ +1.31 °/day（实测，15 个单群段）
LAT_MAX = 40.0
#: Stonyhurst 经度（CMD）的可见上限。黑子在白光图上只能在 |CMD| < 90° 内被看到，
#: 背面（|CMD| > 90°）完全被日面遮挡、对通量无贡献，不作为合法解。
LON_CMD_MAX = 90.0
AREA_RATIO = 0.3333      # A_u/(A_u+A_p) 实测中位（旧标定 0.33，一致）
PHI0 = 0.0               # 锚点：φ(t0) ≡ φ0，由真值首帧给定（仅作相位锚，不引入泄露）

# ---------------------------------------------------------------- 噪声
# 单帧观测噪声（相对通量）：宁静帧 |dF| 中位（train 块）
SIGMA_OBS = 1.05e-5

# ---------------------------------------------------------------- 训练
SEED = 0
LR = 3e-3
EPOCHS = 400
BATCH = 8                # 每步并行多少个窗口（逐窗独立反演 → 梯度累积）
DEVICE = "cuda"
