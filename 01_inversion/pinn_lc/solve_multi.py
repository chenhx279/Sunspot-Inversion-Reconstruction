# -*- coding: utf-8 -*-
"""
solve_multi.py —— 已知黑子数 N 的逐窗多源参数反演
==================================================
给定 (光变曲线窗口, B0/L0, N, 候选种子) → 反演 N 个源的 (lon, lat, A_u, A_p)(t)。

这是 PINN_IC 的多黑子扩展，与 `train_lc.py` 的区别：
· `n_max = N`（由数目判定给出），而不是固定 1；
· 初值来自数目判定的匹配滤波峰（否则 2π 盲搜必陷局部极小）；
· 增加源间分离损失（防塌缩）、去掉半球一致性（多源可跨半球）；
· 输出 flux-BIC，供"候选 N 择优"使用；
· phi0 由调用方给（pipeline 用 0，**不使用真值相位锚**）。

⚠️ 已知 N ≠ 可辨识。N=2 时每帧 8 个未知数、只有 1 个观测。
   输出必须与 `identifiability_multi()` 的 1σ 一起读。

用法
----
    from solve_multi import solve_window
    r = solve_window(y, B0, L0, n=2, seeds=[...], phi_calib=cal)
"""
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config_lc as C
import losses_lc as L
from forward_lc import forward_lightcurve
from model_lc import LightCurvePINN, wrap180_t


def _to_torch(y, B0, L0, device):
    return (torch.as_tensor(np.asarray(y, np.float32), device=device),
            torch.as_tensor(np.asarray(B0, np.float32), device=device),
            torch.as_tensor(np.asarray(L0, np.float32), device=device))


def solve_window(y, B0, L0, n, phi_calib, seeds=None, epochs=400, lr=3e-3,
                 use_phi=True, phi0=0.0, sigma=None, device=None,
                 seed=0, lam_sep=None, sep_min_sep=None, verbose=False):
    """
    单窗多源反演。

    参数
    ----
    y       : (T,) 观测（亏损为正；须与 phi_calib 的幅度口径一致）
    B0, L0  : (T,) 几何角（度）
    n       : 源数（≥1）
    seeds   : [{lon, lat, area}, ...]，长度 n（None=均匀撒点）
    sigma   : 噪声；None → C.SIGMA_OBS（d1）或按二阶差分估计
    phi0    : 共转经度锚点；**pipeline 传 0**（不依赖真值）

    返回 dict：
        n, lon/lat/au/ap (n,T), dPhi, dF_hat, r2, chi2, dof, bic,
        sources (窗内中位), converged
    """
    device = device or (C.DEVICE if torch.cuda.is_available() else "cpu")
    y = np.asarray(y, float)
    B0 = np.asarray(B0, float)
    L0 = np.asarray(L0, float)
    T = y.size
    n = int(max(1, n))

    # 未给 sigma 时用稳健估计（与数目判定同一口径）
    if sigma is None:
        d2 = np.diff(y, n=2)
        mad = 1.4826 * np.median(np.abs(d2 - np.median(d2))) / math.sqrt(6.0)
        sigma = float(max(mad, C.SIGMA_OBS))

    if seeds is None:
        seeds = [dict(lon=360.0 * k / n, lat=15.0 * (-1) ** k,
                      area=float(np.percentile(y, 95)) / max(n, 1))
                 for k in range(n)]
    torch.manual_seed(seed)
    t = torch.arange(T, dtype=torch.float32, device=device)
    yt, B0t, L0t = _to_torch(y, B0, L0, device)

    model = LightCurvePINN(n_max=n).to(device)
    if seeds:
        # 按窗内 L0 跨度决定是否把经度限制在可见半球（与 count.estimate 同一规则）
        span = abs(float(np.degrees(np.unwrap(np.radians(L0)))[-1]
                         - float(L0[0])))
        clamp = float(getattr(C, "LON_CMD_MAX", 90.0)) if span < 300.0 else None
        model.set_seeds(seeds, L0_first=float(L0[0]), phi0=phi0,
                        clamp_cmd=clamp)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))

    lam_sep = C.LAM_SEP if lam_sep is None else float(lam_sep)
    area_seed = [float(s.get("area", 0.0)) for s in seeds]

    hist = []
    diverged = False
    for ep in range(epochs):
        model.train()
        opt.zero_grad(set_to_none=True)
        q = model(t, L0t, phi0=phi0)
        dF_hat = forward_lightcurve(q, B0t, L0t, phi_calib, use_phi=use_phi,
                                    n_max=n)
        l_data = L.data_loss(dF_hat, yt, sigma=sigma)
        l_ode = L.ode_loss(q, t)
        l_smooth = L.smooth_loss(q, t)
        l_reg, _ = L.reg_loss(q, hemi=(n == 1))
        loss = (C.LAM_DATA * l_data + C.LAM_ODE * l_ode
                + C.LAM_SMOOTH * l_smooth + l_reg)
        if n > 1:
            loss = loss + lam_sep * L.separation_loss(
                q, min_sep_deg=sep_min_sep)
            loss = loss + 0.05 * L.area_prior_loss(q, area_seed)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sched.step()
        if not math.isfinite(float(loss)):
            # 数值爆炸（源重合时 arccos 梯度曾出现 NaN）→ 早停并标记
            diverged = True
            break
        if verbose and (ep % 100 == 0 or ep == epochs - 1):
            hist.append(dict(ep=ep, loss=float(loss), data=float(l_data),
                             sep=float(L.separation_loss(q, sep_min_sep))
                             if n > 1 else 0.0))
            print(f"    ep{ep:4d} loss={float(loss):.4f} "
                  f"data={float(l_data):.4f}")

    model.eval()
    with torch.no_grad():
        # 传 B0 以同时拿到 cmd（Stonyhurst）与 area_msh（MSH），供 Sora 条件用
        q = model(t, L0t, phi0=phi0, B0=B0t)
        dF_hat = forward_lightcurve(q, B0t, L0t, phi_calib, use_phi=use_phi,
                                    n_max=n)

    lon = q["lon"].cpu().numpy()
    lat = q["lat"].cpu().numpy()
    au = q["au"].cpu().numpy()
    ap = q["ap"].cpu().numpy()
    dphi = q["dphi"].cpu().numpy()
    cmd = q["cmd"].cpu().numpy()
    area_msh = q["area_msh"].cpu().numpy()
    mu = q["mu"].cpu().numpy()
    hat = dF_hat.cpu().numpy()
    finite = bool(np.all(np.isfinite(hat)) and np.all(np.isfinite(lon)))
    if not finite:
        diverged = True
        lon = np.nan_to_num(lon, nan=0.0)
        lat = np.nan_to_num(lat, nan=0.0)
        au = np.nan_to_num(au, nan=0.0)
        ap = np.nan_to_num(ap, nan=0.0)
        dphi = np.nan_to_num(dphi, nan=0.0)
        cmd = np.nan_to_num(cmd, nan=0.0)
        area_msh = np.nan_to_num(area_msh, nan=0.0)
        mu = np.nan_to_num(mu, nan=1.0)
        hat = np.nan_to_num(hat, nan=np.nanmedian(y))

    ss_res = float(np.sum((hat - y) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-30)
    chi2 = ss_res / max(sigma ** 2, 1e-30)
    # 名义自由度：每源 (lon, lat, logA0, 面积斜率) + 基线 3 项
    k_nom = 4 * n + 3
    dof = max(T - k_nom, 1)
    bic = chi2 + k_nom * math.log(T)

    a_tot = au + ap
    a_max = float(np.nanmax(a_tot)) if np.isfinite(a_tot).any() else 0.0
    thr = max(1e-9, 0.02 * a_max)

    def circ_med(deg):
        """角度圆周中位（避免对已 wrap 的值取算术中位 —— 实测 bug）。"""
        a = np.deg2rad(np.asarray(deg, float))
        return float(np.rad2deg(np.arctan2(np.median(np.sin(a)),
                                           np.median(np.cos(a)))))

    srcs = []
    for k in range(n):
        m = np.isfinite(a_tot[k]) & (a_tot[k] > thr)
        sel = m if m.any() else np.ones_like(m, dtype=bool)
        lon_k = circ_med(lon[k][sel]) % 360.0
        # Stonyhurst/CMD 与 MSH 面积（供 sunspot_Sora 条件使用）
        cmd_k = circ_med(cmd[k][sel])
        srcs.append(dict(
            lon=lon_k,                 # 共转（Carrington）经度 Λ
            lon_carr=lon_k,            # 同上（显式别名）
            lon_t0=float(lon[k][sel][0]) % 360.0,
            cmd=cmd_k,                 # Stonyhurst 经度 = wrap180(Λ − L0)
            lat=float(np.median(lat[k][sel])),
            area=float(np.median(a_tot[k][sel])),      # 投影面积占日面比
            area_msh=float(np.median(area_msh[k][sel])),   # 去投影真实面积 MSH
            mu=float(np.median(mu[k][sel])),
            area_umbra=float(np.median(au[k][sel])),
            area_penumbra=float(np.median(ap[k][sel])),
            visible_frames=int(m.sum()),
            amp_ratio=float(np.exp(np.log(max(a_tot[k][-1], 1e-12))
                                   - np.log(max(a_tot[k][0], 1e-12)))),
        ))

    return dict(n=n, seeds=seeds, lon=lon, lat=lat, au=au, ap=ap,
                dphi=dphi, dF_hat=hat, y=y, r2=float(r2), chi2=float(chi2),
                chi2_per_T=float(chi2 / T), dof=int(dof), bic=float(bic),
                sigma=float(sigma), sources=srcs, history=hist,
                phi0=float(phi0), use_phi=bool(use_phi),
                diverged=bool(diverged),
                # per-frame 序列（供导出逐帧 Sora token）
                cmd=cmd, area_msh=area_msh, mu=mu, area_frac=a_tot,
                _B0=B0, _L0=L0)


# ------------------------------------------------------------------ 可辨识性
def identifiability_multi(res, phi_calib, use_phi=True, eps=None):
    """
    在解附近对 3N 个参数（lon, lat, logA 每源）求 Fisher → 每源 1σ。

    ⚠️ 用**窗内均值参数**做局部线性化，结果只在解附近有效。
       若 1σ ≫ 10°，说明该源的位置不可辨识，不能当结论。
    """
    lon = res["lon"].mean(axis=1)
    lat = res["lat"].mean(axis=1)
    area = (res["au"] + res["ap"]).mean(axis=1)
    B0 = np.asarray(res["_B0"], float)
    L0 = np.asarray(res["_L0"], float)
    n = len(lon)
    eps = eps or [1e-3, 1e-3, 1e-2]
    sigma = res["sigma"]
    d2r = math.pi / 180.0
    q_shape = list(phi_calib.shape)
    alpha = float(phi_calib.alpha_eff)

    def pred(lon_, lat_, area_):
        out = np.zeros_like(B0)
        for k in range(n):
            b = lat_[k] * d2r
            dl = (lon_[k] - L0) * d2r
            mu = (math.sin(b) * np.sin(B0 * d2r)
                  + math.cos(b) * np.cos(B0 * d2r) * np.cos(dl))
            Phi = (1.0 - np.clip(1.0 - mu, 0, None) ** q_shape[0]
                   if use_phi else np.ones_like(mu))
            out = out + alpha * area_[k] * Phi
        return out

    base = pred(lon, lat, area)
    J = np.zeros((len(B0), 3 * n))
    for k in range(n):
        v = lon.copy(); v[k] += eps[0]
        J[:, 3 * k] = (pred(v, lat, area) - base) / eps[0]
        v = lat.copy(); v[k] += eps[1]
        J[:, 3 * k + 1] = (pred(lon, v, area) - base) / eps[1]
        v = area.copy(); v[k] *= math.exp(eps[2])
        J[:, 3 * k + 2] = (pred(lon, lat, v) - base) / eps[2]

    F = (J.T @ J) / max(sigma ** 2, 1e-30)
    if not np.all(np.isfinite(F)):
        return dict(ok=False, cond=float("inf"),
                    per_source=[dict(lon=float("inf"), lat=float("inf"),
                                     log_area=float("inf"), area_rel=float("inf"))
                                for _ in range(n)])
    cov = np.linalg.pinv(F, rcond=1e-12)
    sd = np.sqrt(np.clip(np.diag(cov), 0, None))
    try:
        ev = np.linalg.eigvalsh(F)
        cond = float(np.sqrt(ev[-1] / max(ev[0], 1e-30))) if ev[0] > 0 else float("inf")
        ok = True
    except np.linalg.LinAlgError:
        cond, ok = float("inf"), False

    return dict(ok=ok, cond=cond,
                per_source=[dict(lon=float(sd[3 * k]),
                                 lat=float(sd[3 * k + 1]),
                                 log_area=float(sd[3 * k + 2]),
                                 area_rel=float(sd[3 * k + 2]))
                            for k in range(n)])
