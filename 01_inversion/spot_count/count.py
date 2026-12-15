# -*- coding: utf-8 -*-
"""
count.py —— 从一维光变曲线判定「可分辨亏损源数」N_eff
=======================================================
正演：
    dF(t) = β(τ) + Σ_k A_k(τ)·α_eff·Φ(μ_k(t)) + ε ,  ε ~ N(0, σ²)
    μ_k = sin(lat_k)sin(B0) + cos(lat_k)cos(B0)cos(lon_k − L0)

τ = t/T_win ∈ [0,1]。**两项 nuisance 必须建模**，否则多出的自由度会被用来
"补源"（d1 实测：不建模时 66% 的窗被逼到 N=N_max，建模后降到 25%）：

    β(τ)   : 二次多项式 —— 滚动中位基线在窗口内的缓变
    A_k(τ) : log 线性   —— 黑子面积的增长/衰减

流程（逐窗独立）：
    ① 经度/纬度字典 + 匹配滤波（非负投影）选峰 → 候选经纬度
    ② 嵌套 N = 1..N_max 的联合非线性最小二乘
    ③ BIC 模型比较 → P(N|dF)、N_hat

⚠️ 输出是**可分辨亏损源数**，不是黑子总数（群内多个斑点不可分）。
⚠️ 纬度在光变曲线上基本不可辨识，输出仅供诊断。
⚠️ 真值只用于评估，不进入拟合。

用法
----
    python count.py                          # d1 全部 444 窗
    python count.py --profile d2             # d2 全部 3040 样本
    python count.py --profile d2 --limit 50  # 冒烟
    python count.py --use-phi 0              # 消融 Φ≡1
    python count.py --base-ord 0 --amp-ord 0 # 最简模型（对照）
"""
import argparse
import json
import os
import sys
import time

import numpy as np
from numpy.polynomial import polynomial as Pn
from scipy.optimize import least_squares, nnls

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config
import data
import phi as phi_mod

#: 可检出性下限（见 config.MIN_SNR 的说明）
MIN_SNR = float(getattr(config, "MIN_SNR", 1.0))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


# ------------------------------------------------------------------ 噪声
def estimate_sigma(y, floor):
    """
    稳健噪声：二阶差分 MAD → σ = MAD(d²y)/sqrt(6)。
    平滑信号在二阶差分上近似为 0，该估计主要由噪声决定；
    下限取 profile 的 sigma_floor（防过度自信导致多选源）。
    """
    y = np.asarray(y, float)
    if y.size < 5:
        return float(floor)
    d2 = np.diff(y, n=2)
    mad = 1.4826 * np.median(np.abs(d2 - np.median(d2)))
    return float(max(mad / np.sqrt(6.0), floor))


# ------------------------------------------------------------------ 拟合
def n_params(n, base_ord, amp_ord):
    """自由参数个数：基线 + 每源 (lon, lat, a0..a_amp)。"""
    return (base_ord + 1) + n * (3 + amp_ord)


def _predict(theta, n, tau, base_ord, amp_ord, B0r, L0d, phi, use_phi,
             lon0=None):
    """
    正演。theta 里的经度是 **Stonyhurst/CMD（t0 时刻的中央子午距）**，
    不是共转经度 Λ。

        Λ = cmd0 + L0(t0)      （共转经度，窗内近似常数）
        μ = sin(lat)sin(B0) + cos(lat)cos(B0)cos(Λ − L0(t))

    lon0 = L0(t0)；未给出时退化为把 theta 里的经度当 Λ（兼容旧行为）。
    """
    pred = Pn.polyval(tau, theta[:base_ord + 1])
    for k in range(n):
        o = base_ord + 1 + k * (3 + amp_ord)
        amp = np.exp(Pn.polyval(tau, theta[o + 2:o + 3 + amp_ord]))
        lon_k = theta[o] if lon0 is None else (theta[o] + lon0)
        pred = pred + amp * phi_mod.template(
            lon_k, theta[o + 1], B0r, L0d, phi, use_phi)[0]
    return pred


def _bounds(n, base_ord, amp_ord, area_bounds, base_bound=1e-3,
            lon_lim=None):
    """
    参数边界。经度为 **CMD@t0**，默认限制在可见半球 [-90, 90]。

    ⚠️ 限制在 [-90,90] 的含义：黑子在窗口起点必须位于可见日面。
       不再允许「背面解」（历史上有 32.7% 的窗跑到背面，因为 Φ(μ<0) 曾是负值，
       见 phi.py 的遮挡修正）。16 帧窗口仅 0.63 个自转周期，背面源本就不可检出。
    """
    amin, amax = area_bounds
    fit_lim = getattr(config, "LON_FIT_CMD", None)
    if lon_lim is None:
        # None → Λ 自由在 [0,360)（背面由 Φ 遮挡自然处理）
        lo_lon, hi_lon = (0.0, 360.0) if fit_lim is None \
            else (-float(fit_lim), float(fit_lim))
    else:
        lo_lon, hi_lon = lon_lim
    lo = [-base_bound] * (base_ord + 1)
    hi = [base_bound] * (base_ord + 1)
    for _ in range(n):
        lo += [lo_lon, -45.0]
        hi += [hi_lon, 45.0]
        lo += [np.log(max(amin, 1e-30))] + [-config.SLOPE_MAX] * amp_ord
        hi += [np.log(amax)] + [config.SLOPE_MAX] * amp_ord
    return np.array(lo), np.array(hi)


def refine(y, B0r, L0d, sigma, init, n, base_ord, amp_ord, phi, use_phi,
           area_bounds, base_bound=1e-3, max_nfev=300, lon_lim=None,
           lon0=None):
    """固定 N 的联合最小二乘 → (theta, chi2)。经度为 CMD@t0。"""
    tau = np.linspace(0.0, 1.0, y.size)
    lo, hi = _bounds(n, base_ord, amp_ord, area_bounds, base_bound,
                     lon_lim=lon_lim)
    x0 = np.clip(np.asarray(init, float), lo + 1e-9, hi - 1e-9)

    def resid(th):
        return (_predict(th, n, tau, base_ord, amp_ord, B0r, L0d, phi,
                         use_phi, lon0=lon0) - y) / sigma

    r = least_squares(resid, x0, bounds=(lo, hi), x_scale="jac",
                      max_nfev=max_nfev)
    return r.x, float(2.0 * r.cost)


def unpack_sources(theta, n, base_ord, amp_ord, L0_first=0.0,
                   lon_is_cmd=False, B0r=None, L0d=None):
    """
    θ → 源列表。同时给出多种经度表述，避免下游口径混乱：

        lon      : 共转经度 Λ（**与时刻无关，推荐用于评估/比较**）
        cmd      : Stonyhurst / 中央子午距 @ **t0**（= wrap180(Λ − L0(t0))）
        cmd_best : Stonyhurst @ 该源 **μ 最大（最可见）的那一帧**
        mu_best  : 该帧的 μ

    ⚠️ 为什么需要 cmd_best：d1 的窗长 2.05 个自转周期，源在 t0 时刻
       完全可能位于日面背面。此时 cmd@t0 是个「不可见位置的经度」，
       既不能用于评估（与真值的可见帧中位不可比），也不该写进图像条件。
       用最可见时刻表述才有物理意义。
    """
    out = []
    for k in range(n):
        o = base_ord + 1 + k * (3 + amp_ord)
        coef = theta[o + 2:o + 3 + amp_ord]
        amp_mid = float(np.exp(Pn.polyval(0.5, coef)))
        amp_beg = float(np.exp(Pn.polyval(0.0, coef)))
        amp_end = float(np.exp(Pn.polyval(1.0, coef)))
        if lon_is_cmd:
            cmd = float(theta[o])
            lam = (cmd + float(L0_first)) % 360.0
        else:
            lam = float(theta[o]) % 360.0
            cmd = float(((lam - float(L0_first)) + 180.0) % 360.0 - 180.0)
        lat = float(theta[o + 1])
        d = dict(cmd=cmd, lon=lam, lat=lat, area=amp_mid,
                 amp_ratio=amp_end / max(amp_beg, 1e-30))
        # ---- 最可见时刻的 CMD ----
        if B0r is not None and L0d is not None:
            b = lat * np.pi / 180.0
            mu_t = (np.sin(b) * np.sin(B0r)
                    + np.cos(b) * np.cos(B0r)
                    * np.cos(lam * np.pi / 180.0 - L0d * np.pi / 180.0))
            i = int(np.argmax(mu_t))
            d["cmd_best"] = float(((lam - float(L0d[i])) + 180.0) % 360.0
                                  - 180.0)
            d["mu_best"] = float(mu_t[i])
            d["i_best"] = i
        else:
            d["cmd_best"] = cmd
            d["mu_best"] = None
            d["i_best"] = 0
        out.append(d)
    return out


def _with_snr(src, fit):
    """给源补上该 N 下对应的 peak_snr（没有则 None）。"""
    d = dict(src)
    try:
        idx = fit["sources"].index(src)
        snr = fit.get("peak_snr") or []
        d["peak_snr"] = float(snr[idx]) if idx < len(snr) else None
    except (ValueError, KeyError):
        d["peak_snr"] = None
    return d


def _nth_peak(score, m, glon, min_sep=None):
    """
    返回 score 中第 m 个（0-based）互不重叠的峰下标；不足则返回 None。

    用于多起点：第 m 个峰常落在与最优峰不同的吸引域里。这一点很关键 ——
    经度是周期量，Φ 遮挡修正后 μ<0 区域的梯度恒为 0，
    初值一旦落在背面就**再也回不来**（实测 100% 的"背面源"其实窗内可见、
    max μ 中位 0.917，只是初值错了）。多起点能保证至少一个起点在正面。
    """
    s = np.array(score, float, copy=True)
    sep = float(config.MIN_SEP_DEG if min_sep is None else min_sep)
    found = []
    for _ in range(int(m) + 1):
        j = int(np.argmax(s))
        if s[j] <= 0.0:
            return None
        found.append(j)
        d = np.abs(glon - glon[j])
        # CMD 网格跨度为 180°，Λ 网格为 360°（需圆周距离）
        if np.ptp(glon) > 300.0:
            d = np.abs((glon - glon[j] + 180.0) % 360.0 - 180.0)
        s[d < sep] = 0.0
    return found[-1]


def _greedy_fill(score, sel, howmany, glon):
    """在 score 上贪心补齐 howmany 个峰（避开 sel 已有的）。"""
    s = np.array(score, float, copy=True)
    for j_prev in sel:
        d = np.abs(glon - glon[j_prev])
        if np.ptp(glon) > 300.0:
            d = np.abs((glon - glon[j_prev] + 180.0) % 360.0 - 180.0)
        s[d < config.MIN_SEP_DEG] = 0.0
    out = []
    for _ in range(howmany):
        j = int(np.argmax(s))
        if s[j] <= 0.0:
            break
        out.append(j)
        d = np.abs(glon - glon[j])
        if np.ptp(glon) > 300.0:
            d = np.abs((glon - glon[j] + 180.0) % 360.0 - 180.0)
        s[d < config.MIN_SEP_DEG] = 0.0
    return out


def estimate(y, B0, L0, phi, sigma=None, n_max=config.N_MAX,
             use_phi=True, base_ord=config.BASE_ORD, amp_ord=config.AMP_ORD,
             area_bounds=(1e-9, 5e-3), sigma_floor=config.SIGMA_OBS,
             base_bound=None, criterion="bic", min_n=0, n_starts=None,
             n_penalty=None):
    """
    单窗估计 → dict(N_hat, P, chi2, bic, sources, sigma_hat, ...)

    criterion : "bic"（pen = k·lnT）或 "aic"（pen = 2k）。
                d1 实测 AIC 更好（train 61.2% vs 53.9%，test 50.9% vs 48.4%）：
                n_groups_max 是 56 帧上的极值统计，真实的信号增益往往只有
                几十个 χ²，k·lnT=16.1/源的罚偏重，会把 N 拉低。
    min_n     : 候选 N 的下界。d1 的 n_groups_max 最小为 1（窗口只从有黑子的
                日子构造），N=0 从不成立，故 min_n=1 可避免必然判错。
                取 min_n=0 时行为与旧版一致（含纯基线的 N=0）。
    n_starts  : 多起点个数（≥1）。>1 时对每个 N 把**新加的那个源**依次放到
                第 2、3…个匹配滤波峰上重新精修，取 χ² 最小者。
                理由：经度是周期量，Φ 遮挡修正后 μ<0 区域梯度恒为 0，
                初值落在背面就再也出不来。实测"背面源"100% 其实窗内可见
                （max μ 中位 0.917），纯属初值问题。None → config.N_STARTS。
    """
    y = np.asarray(y, float)
    B0 = np.asarray(B0, float)
    L0 = np.asarray(L0, float)
    T = y.size
    n_starts = int(getattr(config, "N_STARTS", 1) if n_starts is None
                   else n_starts)
    tau = np.linspace(0.0, 1.0, T)
    sig = estimate_sigma(y, sigma_floor) if sigma is None else float(sigma)
    B0r = np.deg2rad(B0)
    # 基线边界：显式给定则固定；否则按本窗数据尺度自适应
    # （d2 的 F_norm 是 O(1) 量级，硬编码 ±1e-3 会把 β 钳死 → 优化崩溃）
    if base_bound is None:
        base_bound = float(max(2.0 * np.max(np.abs(y)) + 10.0 * sig,
                               sigma_floor))

    # ---- 字典 ----
    # 经度参数约定由 config.LON_FIT_CMD 决定，两者必须一致：
    #   None  → theta 里存 **共转经度 Λ**（[0,360)），模板直接用它
    #   数值  → theta 里存 **CMD@t0**（[−v, v]），模板时加 L0(t0) 换回 Λ
    fit_cmd = getattr(config, "LON_FIT_CMD", None)
    L0_first = float(L0[0])
    # ---- 按窗长自动决定是否约束经度到可见半球 ----
    # 窗内 L0 跨度 < ~300°（即 <0.85 个自转周期）时，黑子若在背面就**整窗不可见**，
    # 此时背面解没有物理意义 → 强制 |CMD@t0| ≤ LON_CMD_MAX。
    # 跨度 ≥ 1 个周期（如 d1 的 56 帧 = 2 圈）时，起点在背面完全正常，
    # 背面帧由 Φ 遮挡处理，不加约束（否则 41% 的合法解会被削到边界上，实测）。
    if fit_cmd is None:
        span = abs(float(np.degrees(np.unwrap(np.radians(L0)))[-1] - L0_first))
        if span < 300.0:
            fit_cmd = float(getattr(config, "LON_CMD_MAX", 90.0))
    lon_is_cmd = fit_cmd is not None
    lon0 = L0_first if lon_is_cmd else None
    grid_lon = (tuple(float(v) for v in
                      range(int(-fit_cmd), int(fit_cmd) + 1, 10))
                if lon_is_cmd else config.GRID_LON)
    glon = np.array([lon for lon in grid_lon for _ in config.GRID_LAT])
    glat = np.array([lat for _ in grid_lon for lat in config.GRID_LAT])
    G = phi_mod.template(glon + L0_first if lon_is_cmd else glon,
                         glat, B0r, L0, phi, use_phi)
    gg = np.einsum("ij,ij->i", G, G)

    # ---- N=0：纯基线模型 ----
    Xb = np.vander(tau, base_ord + 1)
    beta0 = np.linalg.lstsq(Xb, y, rcond=None)[0]      # 降幂（vander 约定）
    resid = y - Xb @ beta0
    chi2 = {0: float(np.sum((resid / sig) ** 2))}
    bic = {0: chi2[0] + n_params(0, base_ord, amp_ord) * np.log(T)}
    fits = {0: dict(sources=[])}

    # ---- N 递增 ----
    sel = []
    for n in range(1, n_max + 1):
        proj = G @ resid
        score = np.where(proj > 0, proj ** 2 / np.maximum(gg, 1e-30), 0.0)
        for j_prev in sel:
            dlon = np.abs((glon - glon[j_prev] + 180.0) % 360.0 - 180.0)
            score[dlon < config.MIN_SEP_DEG] = 0.0
        j = int(np.argmax(score))
        if score[j] <= 0.0:
            # 没有任何候选能带来正增益 → 更高 N 退化为同一模型（幅度→0）。
            # 补齐 chi2/bic/fits，使 BIC 因参数更多而更差，绝不被选中；
            # 否则下游按固定 N 取键会 KeyError。
            for nn in range(n, n_max + 1):
                chi2[nn] = chi2[nn - 1]
                bic[nn] = chi2[nn] + n_params(nn, base_ord, amp_ord) * np.log(T)
                fits[nn] = dict(sources=fits[nn - 1]["sources"])
            break
        sel.append(j)

        amp, _ = nnls(G[sel].T, y)
        init = list(beta0[::-1])          # vander 降幂 → polyval 升幂
        for kk, a in zip(sel, amp):
            init += [glon[kk], glat[kk]]
            init += [np.log(max(float(a), area_bounds[0]))] + [0.0] * amp_ord

        _lon_lim = (float(-fit_cmd), float(fit_cmd)) if lon_is_cmd else None

        def _try(init_v):
            th, c2v = refine(y, B0r, L0, sig, init_v, n, base_ord, amp_ord,
                             phi, use_phi, area_bounds, base_bound,
                             lon_lim=_lon_lim, lon0=lon0)
            return c2v, th

        c2, theta = _try(init)
        # ---- 多起点：对第 n 个源换用次优峰作为初值，取 χ² 最小 ----
        # 只扰动新加的那个源，前 n-1 个沿用贪心解，避免组合爆炸（O(K) 而非 O(K^n)）
        for _m in range(1, int(n_starts)):
            j_alt = _nth_peak(score, _m, glon)
            if j_alt is None or j_alt == sel[-1]:
                continue
            sel_alt = list(sel[:-1]) + [j_alt]
            try:
                amp_alt, _ = nnls(G[sel_alt].T, y)
            except Exception:
                continue
            init_alt = list(beta0[::-1])
            for kk, a in zip(sel_alt, amp_alt):
                init_alt += [glon[kk], glat[kk]]
                init_alt += [np.log(max(float(a), area_bounds[0]))] \
                    + [0.0] * amp_ord
            c2_alt, theta_alt = _try(init_alt)
            if np.isfinite(c2_alt) and c2_alt < c2:
                c2, theta, sel = c2_alt, theta_alt, sel_alt

        srcs_n = unpack_sources(theta, n, base_ord, amp_ord,
                                L0_first=L0_first, lon_is_cmd=lon_is_cmd,
                                B0r=B0r, L0d=L0)

        # ---- 可检出性判据（防止「贴边界的空源」被算成一次探测）----
        # Φ 遮挡修正后，|CMD|→90° 的源 Φ→0、对通量毫无贡献，但它仍能靠
        # 微小的 χ² 下降骗过 AIC/BIC（罚 2k 或 k·lnT 都是常数）。
        # 这里要求：至少有一个源在窗口内的**峰值贡献**达到噪声量级
        #   max_t |A_k(t)·Φ(μ_k(t))| ≥ MIN_SNR·σ
        # 否则把该 N 视为不成立 —— 退化为 N-1 的解，使模型比较自动惩罚它。
        peak_snr = []
        for k, s in enumerate(srcs_n):
            o = base_ord + 1 + k * (3 + amp_ord)
            coef = theta[o + 2:o + 3 + amp_ord]
            amp_t = np.exp(Pn.polyval(tau, coef))
            lam = s["lon"]
            mu_t = phi_mod.mu_from_angles(lam, s["lat"], B0r, L0)[0]
            phi_t = phi(mu_t, use_phi=use_phi)
            peak_snr.append(float(np.max(np.abs(amp_t * phi_t))) / max(sig, 1e-30))
        detectable = bool(peak_snr) and max(peak_snr) >= MIN_SNR

        if not detectable and n > 1:
            # 该 N 无有效源 → 复用 N-1 的解，BIC/AIC 因参数更多而必然更差
            chi2[n] = chi2[n - 1]
            bic[n] = chi2[n] + n_params(n, base_ord, amp_ord) * np.log(T)
            fits[n] = dict(sources=fits[n - 1]["sources"])
            resid = y - _predict(theta, n, tau, base_ord, amp_ord, B0r, L0,
                                 phi, use_phi, lon0=lon0)
            continue

        chi2[n] = c2
        bic[n] = c2 + n_params(n, base_ord, amp_ord) * np.log(T)
        fits[n] = dict(sources=srcs_n, peak_snr=peak_snr)
        resid = y - _predict(theta, n, tau, base_ord, amp_ord, B0r, L0, phi,
                             use_phi, lon0=lon0)

    # ---- 后验 ----
    # 用可配置的准则（BIC 或 AIC）做模型比较；候选从 min_n 开始。
    # n_penalty：每多一个源的额外罚（见 config.N_PENALTY 的说明）。
    np_extra = float(getattr(config, "N_PENALTY", 0.0)
                     if n_penalty is None else n_penalty)

    def _pen(n):
        k = n_params(n, base_ord, amp_ord)
        base = k * np.log(T) if criterion == "bic" else 2.0 * k
        return base + np_extra * int(n)

    crit = {k: chi2[k] + _pen(k) for k in chi2 if k >= int(min_n)}
    if not crit:                       # min_n 超过 n_max 时退化为最小允许 N
        crit = {int(min_n): chi2.get(int(min_n), chi2[min(chi2)])}
    ns = sorted(crit)
    bmin = min(crit[k] for k in ns)
    w = {k: float(np.exp(-0.5 * (crit[k] - bmin))) for k in ns}
    z = sum(w.values())
    post = {k: v / z for k, v in w.items()}
    n_hat = max(post, key=post.get)
    n_ambig = [k for k in ns if crit[k] - bmin < config.BIC_REL_TOL]

    return dict(n_max=n_max, base_ord=base_ord, amp_ord=amp_ord,
                criterion=str(criterion), min_n=int(min_n),
                sigma_hat=sig, chi2=chi2, bic=bic, crit=crit,
                P=post, N_hat=int(n_hat),
                N_ambiguous=[int(k) for k in n_ambig],
                N_exp=float(sum(k * p for k, p in post.items())),
                chi2_per_T={k: v / T for k, v in chi2.items()},
                sources=[_with_snr(s, fits[n_hat])
                         for s in fits[n_hat]["sources"]],
                peak_snr=list(fits[n_hat].get("peak_snr") or []),
                # 每个 N 的候选源（供下游做多源反演初值；不是结论）
                sources_by_n={int(k): [dict(s) for s in v["sources"]]
                              for k, v in fits.items()})


# ------------------------------------------------------------------ 批量
def run(prof, splits=None, limit=0, n_max=config.N_MAX, use_phi=None,
        base_ord=None, amp_ord=None, verbose=True):
    phi = phi_mod.load(prof)
    use_phi = prof["use_phi_default"] if use_phi is None else use_phi
    base_ord = prof["base_ord"] if base_ord is None else base_ord
    amp_ord = prof["amp_ord"] if amp_ord is None else amp_ord
    samples = data.load(prof, splits=splits, limit=limit)

    if verbose:
        print(f"[{prof['name']}] {phi.summary()}")
        print(f"  use_phi={use_phi}  n_max={n_max}  base_ord={base_ord}  "
              f"amp_ord={amp_ord}  样本 {len(samples)}\n")

    out, t0 = [], time.time()
    for i, s in enumerate(samples):
        r = estimate(s["y"], s["B0"], s["L0"], phi, n_max=n_max,
                     use_phi=use_phi, base_ord=base_ord, amp_ord=amp_ord,
                     area_bounds=prof["area_bounds"],
                     sigma_floor=prof["sigma_floor"],
                     base_bound=prof.get("base_bound"))
        out.append(dict(sample_id=s["sample_id"], split=s["split"],
                        date=s["date"], truth=s["truth"],
                        dF_p95=float(np.percentile(s["y"], 95)),
                        **{k: s["meta"][k] for k in s["meta"]},
                        **r))
        if verbose and ((i + 1) % 200 == 0 or i == len(samples) - 1):
            print(f"  {i+1}/{len(samples)}  [{time.time()-t0:.0f}s]", flush=True)
    return out


def summarize(recs, label, has_truth=True, print_table=True):
    if not recs:
        print("无记录")
        return {}
    # JSON 往返会把 int 键变成 str → 统一归一化，便于直接读产物做报告
    for r in recs:
        r["P"] = {int(k): float(v) for k, v in r["P"].items()}
        r["chi2_per_T"] = {int(k): float(v) for k, v in r["chi2_per_T"].items()}
    conf = np.array([r["P"][r["N_hat"]] for r in recs])
    dist = {}
    for r in recs:
        dist[r["N_hat"]] = dist.get(r["N_hat"], 0) + 1
    amb = float(np.mean([len(r["N_ambiguous"]) > 1 for r in recs]))

    if print_table:
        print("=" * 78)
        print(f"[{label}] 样本 {len(recs)}")
        print("=" * 78)
        print(f"  平均最大后验 P(N_hat) = {conf.mean():.3f}   "
              f"P<0.5 比例 = {(conf < 0.5).mean():.3f}   "
              f"ΔBIC<{config.BIC_REL_TOL} 不可区分比例 = {amb:.3f}")
        print("  N_hat 分布:", dict(sorted(dist.items())))
        keys = sorted(set.intersection(*(set(r["chi2_per_T"]) for r in recs)))
        print("  chi2/T（中位）: " + "  ".join(
            f"N={k}:{np.median([r['chi2_per_T'][k] for r in recs]):.2f}"
            for k in keys))

    res = dict(n=len(recs), mean_conf=float(conf.mean()),
               frac_ambiguous=amb, dist={int(k): int(v)
                                         for k, v in sorted(dist.items())})

    # ---- 按 segment（活动周相位）分组：d2 的物理自检 ----
    segs = sorted({r.get("segment") for r in recs if r.get("segment") is not None})
    if segs and print_table:
        print("\n  按段（活动周相位）:")
        print(f"    {'segment':<10}{'n':>6}" + "".join(
            f"{('N=' + str(k)):>7}" for k in range(max(dist) + 1))
            + f"{'N_exp':>9}{'chi2/T(N=0)':>13}")
        res["by_segment"] = {}
        for sg in segs:
            sel = [r for r in recs if r.get("segment") == sg]
            c = {k: sum(1 for r in sel if r["N_hat"] == k)
                 for k in range(max(dist) + 1)}
            exp = float(np.mean([r["N_exp"] for r in sel]))
            c0 = float(np.median([r["chi2_per_T"][0] for r in sel]))
            print(f"    {str(sg):<10}{len(sel):>6}" + "".join(
                f"{c[k]:>7}" for k in range(max(dist) + 1))
                + f"{exp:>9.2f}{c0:>13.1f}")
            res["by_segment"][str(sg)] = dict(n=len(sel), dist=c,
                                              N_exp=exp, chi2_per_T_N0=c0)
    if not has_truth:
        if print_table:
            print("  （该 profile 无黑子真值，只能看分布 + 注入—回收标定）")
        return res

    for key in ("n_med_pos", "n_max"):
        t = np.array([round(r["truth"][key]) for r in recs if r["truth"]])
        h = np.array([r["N_hat"] for r in recs if r["truth"]])
        if t.size == 0:
            continue
        lim = max(int(t.max()), int(h.max()), 1) + 1
        M = np.zeros((lim, lim), int)
        for a, b in zip(t, h):
            M[int(a), int(b)] += 1
        res[key] = dict(
            acc=float((t == h).mean()), mae=float(np.abs(t - h).mean()),
            corr=float(np.corrcoef(t, h)[0, 1]) if t.std() > 0 else 0.0)
        if print_table:
            print(f"\n  truth={key}: 精确率={res[key]['acc']:.3f}  "
                  f"MAE={res[key]['mae']:.2f}  corr={res[key]['corr']:+.2f}")
            print("    真值\\估计 " + "".join(f"{c:>5d}" for c in range(lim)))
            for a in range(lim):
                if M[a].sum() == 0:
                    continue
                print(f"    {a:>8d} " + "".join(f"{v:>5d}" for v in M[a]))
    return res


def main():
    ap = argparse.ArgumentParser(description="可分辨亏损源数判定")
    ap.add_argument("--profile", default="d1", choices=sorted(config.PROFILES))
    ap.add_argument("--splits", default="", help="如 train,validate；空=全部")
    ap.add_argument("--n-max", type=int, default=config.N_MAX)
    ap.add_argument("--use-phi", type=int, default=-1, help="-1=用 profile 默认")
    ap.add_argument("--base-ord", type=int, default=None)
    ap.add_argument("--amp-ord", type=int, default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    prof = config.profile(args.profile)
    splits = tuple(s.strip() for s in args.splits.split(",") if s.strip())
    use_phi = None if args.use_phi < 0 else bool(args.use_phi)
    recs = run(prof, splits=splits or None, limit=args.limit,
               n_max=args.n_max, use_phi=use_phi,
               base_ord=args.base_ord, amp_ord=args.amp_ord)

    tag = args.tag or ("phi" if (use_phi is None or use_phi) else "nophi")
    out_dir = config.ensure_out()
    path = os.path.join(out_dir, f"count_{prof['name']}_{tag}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(recs, f, ensure_ascii=False)
    res = summarize(recs, f"count_{prof['name']}_{tag}", prof["has_truth"])
    with open(os.path.join(out_dir, f"summary_{prof['name']}_{tag}.json"),
              "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(f"\n✓ -> {path}")


if __name__ == "__main__":
    main()
