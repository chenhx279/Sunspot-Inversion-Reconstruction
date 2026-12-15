# -*- coding: utf-8 -*-
"""
format.py —— sunspot_Sora 数据格式的**唯一真源**（本项目侧）
==========================================================
本模块把 `sunspot_Sora` 项目实际消费的格式固化成常量与纯函数，
供导出器（export_*.py）与 PINN 适配层共用。所有数值均从对端仓库核对得到，
出处写在各常量旁。

一、光变曲线窗口（Fine_tune/datasets/construct_dataset.py + scripts/build_dataset_local.py）
--------------------------------------------------------------------------------------
每个窗口一个 npz 文件，文件名 = 窗口首帧时间戳::

    <ts0>.npz
        data          (T,)   float32   全局 z-score 后的**亮度**（不是亏损）
        timestamps    (T,)   str       "YYYYMMDD_HHMMSS"
        window_idx    int
        window_size   int     = 16
        stride        int     = 8

· T = 16（WINDOW），步长 8（STRIDE）
· 采样 24h；间隔 > 1.5 天视为序列断裂（GAP_BREAK_DAYS）
· z-score 用**整条序列**的 mean/std（不是逐窗），常数存 brightness_stats.npz

二、黑子参数 token（origin_opensora/.../spot_condition.py + spot_params/norm_stats.json）
---------------------------------------------------------------------------------------
模型条件是二者的拼接::

    condition = [flux_0..flux_{T-1},  token_0(46) .. token_{T-1}(46)]

单帧 token 46 = 1 + 3×15::

    [n_groups, (lon, lat, A_spot_msh) × 15]

归一化（归一化常数必须训练/推理一致）::

    n_groups     : log1p(min(x,15)) / log1p(15)       clip [0,1]
    lon, lat     : x / 90                              clip [-1,1]  （有符号）
    A_spot_msh   : sqrt(x) / sqrt(p99_A_spot_msh)      clip [0,3]

· `lon` 是 **Stonyhurst 经度（= CMD，中央子午距）**，以观测时刻中央子午线为 0、
  **向西为正**，范围 [-90,90] 有符号
· 群按 **A_spot_msh 降序**排列；空槽全填 0
· 因为 lon/lat 有符号，padding 的 0 意味着「日面中心」，
  **有效位标志是 `A_spot_msh > 0`**

三、面积单位换算（关键）
------------------------
对端的 A_spot_msh 是**去投影真实面积**，单位 MSH（1e-6 太阳半球），
见 `recognition/coordinate.py::pixels_to_msh`::

    MSH = Σ_i (px_area / μ_i) / (2π R²) × 1e6

本项目的 `a_total` 是「全群阈值像素计数 / 日面」，即**投影面积占日面比**，
其与实际像素数的关系 `N_px·px_area = a_frac·πR²`。代入得::

    MSH = a_frac × 500000 / μ_eff

（μ 为**面积加权**的平均，单群时就是该群的 μ。）
实测对端两张表反解的 μ_eff 中位 ≈ 0.727，与该式一致。
"""
import numpy as np

# ---------------------------------------------------------------- 窗口
SORA_WINDOW = 16
SORA_STRIDE = 8
SORA_GAP_BREAK_DAYS = 1.5       # 24h 采样下 >1.5 天视为断裂
SORA_SPLIT_DATE = "20230101_000000"   # 对端 train < 此值；本项目的划分另由 splits.py 决定
TS_FMT = "%Y%m%d_%H%M%S"

# ---------------------------------------------------------------- 条件
SPOT_N_MAX = 15
SPOT_TOKEN_DIM = 46             # 1 + 3*15
SPOT_FIELDS = ("lon", "lat", "A_spot_msh")

#: 对端 norm_stats.json 的 p99（MSH），**必须与训练时一致**
P99_A_SPOT_MSH = 1191.4254365671309

#: 日面（πR²）换算到 MSH 的系数：1 日面 = 0.5e6 MSH
#: 推导：MSH 以「太阳半球 2πR²」为单位 → πR² = 0.5 × 2πR² = 0.5e6 × 1e-6
MSH_PER_DISK = 5.0e5


# ---------------------------------------------------------------- 角度工具
def wrap180(x):
    """wrap 到 (−180, 180]。接受标量或 ndarray。"""
    x = np.asarray(x, float)
    return (x + 180.0) % 360.0 - 180.0


def mu_of(lon_cmd, lat, B0):
    """
    日心角余弦 μ::

        μ = sin(lat) sin(B0) + cos(lat) cos(B0) cos(CMD)

    ⚠️ 参数是 **Stonyhurst/CMD**（= wrap180(Λ − L0)），不是共转经度 Λ。
       共转经度请先用 `carr_to_cmd()` 转换。
    """
    d2r = np.pi / 180.0
    lon = np.asarray(lon_cmd, float)
    lat = np.asarray(lat, float)
    B0 = np.asarray(B0, float)
    b = lat * d2r
    return (np.sin(b) * np.sin(B0 * d2r)
            + np.cos(b) * np.cos(B0 * d2r) * np.cos(lon * d2r))


def carr_to_cmd(lon_carr, L0):
    """共转（Carrington）经度 Λ → Stonyhurst/CMD = wrap180(Λ − L0)。"""
    return wrap180(np.asarray(lon_carr, float) - np.asarray(L0, float))


def cmd_to_carr(cmd, L0):
    """Stonyhurst/CMD → 共转经度 Λ = (cmd + L0) mod 360。"""
    return (np.asarray(cmd, float) + np.asarray(L0, float)) % 360.0


# ---------------------------------------------------------------- 面积换算
def frac_to_msh(a_frac, mu):
    """
    投影面积占日面比 → 去投影真实面积（MSH）。

        MSH = a_frac × 5e5 / μ

    mu 会被裁剪到 [0.05, 1]，避免临边处 1/μ 爆炸（对端逐像素求和，
    等效的 μ 加权平均不会低于 ~0.1）。
    """
    mu = np.clip(np.asarray(mu, float), 0.05, 1.0)
    return np.asarray(a_frac, float) * MSH_PER_DISK / mu


def msh_to_frac(a_msh, mu):
    """MSH → 投影面积占日面比（frac_to_msh 的逆）。"""
    mu = np.clip(np.asarray(mu, float), 0.05, 1.0)
    return np.asarray(a_msh, float) * mu / MSH_PER_DISK


# ---------------------------------------------------------------- 归一化
def norm_n_groups(n, n_max=SPOT_N_MAX):
    """log1p(min(x,n_max)) / log1p(n_max)，clip [0,1]。"""
    n = np.clip(np.asarray(n, float), 0.0, float(n_max))
    return np.clip(np.log1p(n) / np.log1p(float(n_max)), 0.0, 1.0)


def norm_angle_deg(x):
    """角度 / 90，clip [-1,1]（有符号）。"""
    return np.clip(np.asarray(x, float) / 90.0, -1.0, 1.0)


def norm_area_msh(a_msh, p99=P99_A_SPOT_MSH):
    """sqrt(x)/sqrt(p99)，clip [0,3]。"""
    a = np.clip(np.asarray(a_msh, float), 0.0, None)
    return np.clip(np.sqrt(a) / np.sqrt(max(float(p99), 1e-12)), 0.0, 3.0)


def denorm_area_msh(v, p99=P99_A_SPOT_MSH):
    """norm_area_msh 的逆。"""
    return (np.clip(np.asarray(v, float), 0.0, 3.0) ** 2) * float(p99)


def denorm_n_groups(v, n_max=SPOT_N_MAX):
    """norm_n_groups 的逆（截断到 n_max）。"""
    return np.expm1(np.clip(np.asarray(v, float), 0.0, 1.0) * np.log1p(float(n_max)))


# ---------------------------------------------------------------- token 组装
def frame_token(groups, n_groups=None):
    """
    一个帧的 46 维 token。

    groups : [{lon, lat, A_spot_msh}, ...]  —— **原始物理量**（度、MSH）
             需已按 A_spot_msh 降序；本函数会再排一次以保证一致。
    n_groups : 群数；None 时取 len(groups)

    返回 (46,) float32。空槽全 0。
    """
    g = list(groups or [])
    g.sort(key=lambda s: -float(s.get("A_spot_msh", 0.0)))
    ng = len(g) if n_groups is None else int(n_groups)
    tok = np.zeros(SPOT_TOKEN_DIM, dtype=np.float32)
    tok[0] = float(norm_n_groups(ng))
    for k, s in enumerate(g[:SPOT_N_MAX]):
        o = 1 + 3 * k
        tok[o + 0] = float(norm_angle_deg(s.get("lon", 0.0)))
        tok[o + 1] = float(norm_angle_deg(s.get("lat", 0.0)))
        tok[o + 2] = float(norm_area_msh(s.get("A_spot_msh", 0.0)))
    return tok


def frame_token_from_pinn(sources, L0, B0, n_groups=None):
    """
    直接从 PINN 输出的源列表构造 46 维 token。

    sources : PINN 的源 dict 列表，每个含
              · `lon`  = 共转（Carrington）经度 Λ（度）
              · `lat`  = 日面纬度（度）
              · `area` = 投影面积占日面比（与 a_total 同口径）
    L0, B0  : 该帧的几何角（度）

    ⚠️ 这里做两件对端要求的换算：
       1. Λ → CMD：cmd = wrap180(Λ − L0)
       2. 面积 → MSH：A_msh = area × 5e5 / μ，μ 由 (cmd, lat, B0) 算出
    """
    out = []
    for s in (sources or []):
        lon_c = float(s.get("lon", 0.0))
        lat = float(s.get("lat", 0.0))
        cmd = float(carr_to_cmd(lon_c, L0))
        mu = float(mu_of(cmd, lat, B0))
        a_frac = float(s.get("area", s.get("area_frac", 0.0)))
        # 若源已直接给 MSH 就用它，避免二次换算
        if "A_spot_msh" in s:
            a_msh = float(s["A_spot_msh"])
        else:
            a_msh = float(frac_to_msh(a_frac, mu))
        out.append(dict(lon=cmd, lat=lat, A_spot_msh=a_msh,
                        mu=mu, area_frac=a_frac))
    return frame_token(out, n_groups=n_groups)


def build_condition(flux, tokens):
    """
    condition = [flux(T), token_0..token_{T-1}]。
    tokens : (T,46) 或 None（退化为仅 flux）。
    """
    flux = np.asarray(flux, dtype=np.float32).reshape(-1)
    if tokens is None:
        return flux
    tok = np.asarray(tokens, dtype=np.float32)
    if tok.ndim == 1:
        tok = tok.reshape(-1, SPOT_TOKEN_DIM)
    return np.concatenate([flux, tok.reshape(-1)]).astype(np.float32)


# ---------------------------------------------------------------- 时间戳
def ts_from_trec(t_rec):
    """
    d1 的 T_REC（'2019.11.12_00:00:00.000_TAI'）→ '20191112_000000'。
    也接受已经是 'YYYYMMDD_HHMMSS' 的输入（原样返回）。
    """
    s = str(t_rec).strip()
    # 已是目标格式
    import re
    if re.fullmatch(r"\d{8}_\d{6}", s):
        return s
    m = re.match(r"^(\d{4})[.\-](\d{2})[.\-](\d{2})_(\d{2}):(\d{2}):(\d{2})", s)
    if m:
        y, mo, d, hh, mm, ss = m.groups()
        return f"{y}{mo}{d}_{hh}{mm}{ss}"
    # 只给日期
    m = re.match(r"^(\d{4})[.\-](\d{2})[.\-](\d{2})", s)
    if m:
        y, mo, d = m.groups()
        return f"{y}{mo}{d}_000000"
    raise ValueError(f"无法解析时间戳: {t_rec!r}")


def ts_to_trec(ts):
    """
    '20191112_000000' → '2019.11.12_00:00:00.000_TAI'（本项目 T_REC 口径）。
    供 spot_count.data.geom_from_trec 之类按 T_REC 取几何的函数使用。
    """
    s = str(ts).strip()
    import re
    m = re.fullmatch(r"(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})", s)
    if m:
        y, mo, d, hh, mm, ss = m.groups()
        return f"{y}.{mo}.{d}_{hh}:{mm}:{ss}.000_TAI"
    m = re.fullmatch(r"(\d{4})(\d{2})(\d{2})", s)
    if m:
        y, mo, d = m.groups()
        return f"{y}.{mo}.{d}_00:00:00.000_TAI"
    raise ValueError(f"无法解析 Sora 时间戳: {ts!r}")
