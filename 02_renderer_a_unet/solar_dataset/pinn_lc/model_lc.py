# -*- coding: utf-8 -*-
"""
model_lc.py —— 光变曲线 PINN（支持 N_MAX 个源）
==============================================
把黑子参数建模为**时间的连续函数**：

    q(t) = MLP( γ(τ) )      γ = 傅里叶时间特征

输出（N_MAX 个源 × 4 个参数）：
    lon（共转/Carrington 经度 Λ）, lat, A_u, A_p

为什么这样设计
--------------
· **观测只有 T 个标量、未知却有 4·N·T 个** ⇒ 强病态。
  把 q(t) 参数化为光滑连续函数（而非逐帧自由参数），等价于施加"时间平滑"
  先验，自由度降到网络参数量级。
· 经度用**共转增量** dφ 输出，且锚定 dφ(t0)=0，避免模型靠 L0 的锯齿去
  拟合（历史上出现过该 bug）。
· 面积用 softplus 保证非负；纬度用 LAT_MAX·tanh 限制在活动带。

多源的处理（关键）
------------------
· 每个源的 dφ 初值由 `seed_dphi` 给出，**残差**再做 tanh 并锚定 t0。
  ⚠️ 顺序必须是「先对残差 tanh 并锚定，再叠加种子」。若先加种子再锚定，
     种子会被 `dphi - dphi[:, :1]` 整段减掉（实测 bug）。
· n_max > 1 时用**硬结构约束**保证源按共转经度严格升序且间隔 ≥ MIN_SEP_DEG：
      dφ_k = dφ_0 + Σ_{i≤k} gap_i,   gap_i = MIN_SEP_DEG + softplus(·) > 0
  这样不需要 argsort，也不会塌缩（软惩罚实测压不住数据项）。

⚠️ 本文件曾于 2026-11-07 12:58 被外部回退为早期单源版本（缺 wrap180_t /
   set_seeds / seed_* / 硬间隔 / canonical_order），与 solve_multi.py 的接口
   不匹配。此处按 solve_multi.py 的调用契约重建；被回退的原文件已保存为
   `model_lc_REVERTED_20261107.py.bak` 供比对。
"""
import math

import numpy as np
import torch
import torch.nn as nn

import config_lc as C


def wrap180_t(x):
    """角度 wrap 到 (−180, 180]，保持梯度（torch 张量）。"""
    return (x + 180.0) % 360.0 - 180.0


def fourier_features(tau, K):
    """γ(τ) = [τ, sin(2πkτ), cos(2πkτ)]_{k=1..K}，形状 (T, 1+2K)。"""
    feats = [tau]
    for k in range(1, K + 1):
        feats.append(torch.sin(2 * math.pi * k * tau))
        feats.append(torch.cos(2 * math.pi * k * tau))
    return torch.stack(feats, dim=-1)


def _inv_softplus(v, eps=1e-12):
    """softplus 的逆：给定 v>0 求 x 使 softplus(x)=v。"""
    v = max(float(v), eps)
    return float(np.log(np.expm1(v)))


class LightCurvePINN(nn.Module):
    """
    输入：t (T,)，L0 (T,)，phi0 标量（共转经度锚点）
    输出：dict(lon, lat, au, ap, dphi)，形状均 (n_max, T)
    """

    def __init__(self, hidden=C.HIDDEN, n_layers=C.N_LAYERS,
                 fourier_k=C.FOURIER_K, n_max=C.N_MAX,
                 lon_l0_coef=0.0, canonical_order=True):
        super().__init__()
        self.n_max = int(n_max)
        self.fourier_k = int(fourier_k)
        # 0.0 = 输出的 lon 直接就是共转（Carrington）经度 Λ，
        # 不再叠加 L0（见 identifiability_multi 里的 μ 定义）。
        self.lon_l0_coef = float(lon_l0_coef)
        self.canonical_order = bool(canonical_order)

        in_dim = 1 + 2 * self.fourier_k
        layers = []
        d = in_dim
        for _ in range(int(n_layers)):
            layers += [nn.Linear(d, hidden), nn.Tanh()]
            d = hidden
        self.mlp = nn.Sequential(*layers)

        self.head_lon = nn.Linear(hidden, self.n_max)
        self.head_lat = nn.Linear(hidden, self.n_max)
        self.head_au = nn.Linear(hidden, self.n_max)
        self.head_ap = nn.Linear(hidden, self.n_max)

        # 种子（初值载体，可训练）
        self.seed_dphi = nn.Parameter(torch.zeros(self.n_max))
        self.seed_lat = nn.Parameter(torch.zeros(self.n_max))
        self.seed_au = nn.Parameter(torch.zeros(self.n_max))
        self.seed_ap = nn.Parameter(torch.zeros(self.n_max))
        if self.n_max > 1:
            self.seed_gap = nn.Parameter(torch.zeros(self.n_max - 1))
        else:
            self.register_parameter("seed_gap", None)

        self._init_weights()

    # -------------------------------------------------------------- 初始化
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.5)
                nn.init.zeros_(m.bias)
        # 输出头零初始化 → 起点完全由 seed_* 决定
        for h in (self.head_lon, self.head_lat, self.head_au, self.head_ap):
            nn.init.zeros_(h.weight)
            nn.init.zeros_(h.bias)

    def set_seeds(self, seeds, L0_first=0.0, phi0=0.0, clamp_cmd=None):
        """
        用初值列表设置种子参数。

        seeds : [{lon, lat, area}, ...]（长度 ≤ n_max）
                lon   为**共转（Carrington）经度 Λ**；area 为 umbra+penumbra 总面积。
                （内部量用 Λ 而非 CMD：Λ 在窗内近似常数，而 CMD = Λ − L0
                  会随自转产生 2L0 锯齿，不适合做平滑参数化。）
        clamp_cmd : None = 不约束；数值 v = 把 **CMD@t0 = wrap180(Λ − L0_first)**
                    夹到 [−v, +v]。

        ⚠️ 调用方应按**窗内 L0 跨度**决定 clamp_cmd：
           跨度 < ~300°（不足一个自转周期）时黑子在背面就整窗不可见，
           背面解无物理意义 → 传 C.LON_CMD_MAX（90）把解限制在可见半球；
           跨度 ≥ 1 个周期（d1 的 56 帧 = 2 圈）时起点在背面很正常，
           背面帧由 Φ 遮挡处理 → 传 None。这与 count.estimate 的自动逻辑一致。
        """
        n = min(len(seeds), self.n_max)
        with torch.no_grad():
            # ---- 经度：转成相对 phi0 的 dφ，并按升序排列 ----
            dphi0 = []
            for s in seeds[:n]:
                lon = float(s.get("lon", 0.0))
                if clamp_cmd is not None:
                    # 先把 CMD@t0 夹进可见半球，再换回 Λ
                    cmd0 = float(np.clip(
                        np.asarray(wrap180_t(torch.tensor(
                            lon - float(L0_first)))), -float(clamp_cmd),
                        float(clamp_cmd)))
                    lam = (cmd0 + float(L0_first)) % 360.0
                else:
                    lam = lon
                d = float(wrap180_t(torch.tensor(
                    lam - self.lon_l0_coef * float(L0_first) - float(phi0))))
                dphi0.append(d)
            dphi0 = np.asarray(dphi0, float)
            if dphi0.size:
                order = np.argsort(dphi0)
                dphi0 = dphi0[order]
                seed_sorted = [seeds[i] for i in order]
            else:
                seed_sorted = []

            if n >= 1:
                self.seed_dphi.zero_()
                self.seed_dphi[0] = float(dphi0[0])
                if self.n_max > 1 and self.seed_gap is not None:
                    self.seed_gap.zero_()
                    for i in range(min(n - 1, self.n_max - 1)):
                        gap = float(dphi0[i + 1] - dphi0[i])
                        # gap_i = MIN_SEP_DEG + softplus(seed_gap_i)
                        extra = max(gap - float(C.MIN_SEP_DEG), 1e-6)
                        self.seed_gap[i] = _inv_softplus(extra)

            # ---- 纬度 / 面积 ----
            self.seed_lat.zero_()
            self.seed_au.zero_()
            self.seed_ap.zero_()
            lm = float(C.LAT_MAX)
            for k, s in enumerate(seed_sorted):
                if k >= self.n_max:
                    break
                lat = float(np.clip(float(s.get("lat", 0.0)), -0.99 * lm,
                                    0.99 * lm))
                self.seed_lat[k] = math.atanh(lat / lm)

                area = float(max(float(s.get("area", 0.0)), 1e-9))
                a_u = area * float(C.AREA_RATIO)
                a_p = area * (1.0 - float(C.AREA_RATIO))
                # au = softplus(raw + seed)*1e-3  →  seed = inv_softplus(a*1e3)
                self.seed_au[k] = _inv_softplus(a_u * 1e3)
                self.seed_ap[k] = _inv_softplus(a_p * 1e3)

    # -------------------------------------------------------------- 前向
    def forward(self, t, L0, phi0=0.0, B0=None):
        """
        t    : (T,) 帧序号（或天数）
        L0   : (T,) 中央子午线经度（度）
        phi0 : 标量，共转经度锚点（pipeline 传 0，不依赖真值）
        B0   : (T,) 日面中心纬度（度）。给出时额外返回 μ / 面积换算量，
               供 sunspot_Sora 的条件 token 使用（见 sora_bridge/format.py）。

        返回 dict（均 (K,T)）：
            lon      共转（Carrington）经度 Λ
            cmd      **Stonyhurst 经度 / 中央子午距** = wrap180(Λ − L0)
            lat      日面纬度
            au, ap   投影面积占**日面**比（本影 / 半影）
            area_frac  au+ap
            dphi, phi  共转增量与 wrap 后的 phi
            mu       仅当给了 B0：日心角余弦
            area_msh 仅当给了 B0：去投影真实面积（MSH）＝ area_frac·5e5/μ
        """
        tau = (t - t[0]) / (t[-1] - t[0] + 1e-6)          # (T,) ∈ [0,1]
        feat = fourier_features(tau, self.fourier_k)      # (T, 1+2K)
        h = self.mlp(feat)                                # (T, H)

        dphi_raw = self.head_lon(h).T                     # (K, T)
        lat_raw = self.head_lat(h).T
        au_raw = self.head_au(h).T
        ap_raw = self.head_ap(h).T

        lat = float(C.LAT_MAX) * torch.tanh(
            lat_raw + self.seed_lat[:, None])
        au = torch.nn.functional.softplus(
            au_raw + self.seed_au[:, None]) * 1e-3
        ap = torch.nn.functional.softplus(
            ap_raw + self.seed_ap[:, None]) * 1e-3

        # --- 共转经度 ---
        # ⚠️ 顺序很重要：先对**残差**做 tanh 并锚定 dphi(t0)=0，再叠加种子偏移。
        dphi_res = 180.0 * torch.tanh(dphi_raw)
        dphi_res = dphi_res - dphi_res[:, :1]

        if self.n_max > 1 and self.seed_gap is not None:
            # 硬约束排序 + 最小间隔：结构上保证严格升序且间隔 ≥ MIN_SEP_DEG
            base = (self.seed_dphi[0] + dphi_res[0])[None, :]
            gaps = float(C.MIN_SEP_DEG) + torch.nn.functional.softplus(
                dphi_raw[1:] + self.seed_gap[:, None])        # (K-1, T)
            dphi = torch.cat([base, base + torch.cumsum(gaps, dim=0)],
                             dim=0)
        else:
            dphi = self.seed_dphi[:, None] + dphi_res

        lon = (phi0 + dphi + self.lon_l0_coef * L0[None, :]) % 360.0

        # --- Stonyhurst / 中央子午距（sunspot_Sora 的 lon 口径）---
        # Λ 为共转经度；CMD = wrap180(Λ − L0)。范围 [-180,180]，实际只在 [-90,90] 内可见。
        cmd = wrap180_t(lon - L0[None, :])

        # --- 规范排序：按共转经度圆周均值升序（便于跨窗比较/匹配）---
        phi = wrap180_t(lon - 2.0 * L0[None, :])              # (K, T)
        if self.canonical_order:
            ang = phi * (math.pi / 180.0)
            key = torch.atan2(torch.sin(ang).mean(dim=1),
                              torch.cos(ang).mean(dim=1))      # (K,)
            key = key + 1e-6 * torch.arange(
                self.n_max, device=key.device, dtype=key.dtype)
            idx = torch.argsort(key)
            lon = lon[idx]
            cmd = cmd[idx]
            lat = lat[idx]
            au = au[idx]
            ap = ap[idx]
            dphi = dphi[idx]
            phi = phi[idx]

        out = dict(lon=lon, lat=lat, au=au, ap=ap, dphi=dphi, phi=phi,
                   cmd=cmd, area_frac=au + ap)

        # --- 可选：μ 与去投影真实面积（MSH），需要 B0 ---
        if B0 is not None:
            d2r = math.pi / 180.0
            B0 = B0[None, :]
            b = lat * d2r
            mu = (torch.sin(b) * torch.sin(B0 * d2r)
                  + torch.cos(b) * torch.cos(B0 * d2r)
                  * torch.cos(cmd * d2r))
            out["mu"] = mu          # 保留符号：μ<0 表示该源在背面（不可见）
            # MSH = area_frac × 5e5 / μ（推导见 sora_bridge/format.py）
            # 除数夹到 [0.05,1]：临边处 1/μ 会放大，与对端逐像素求和的
            # 等效 μ 加权平均（实测 ≥0.1）保持同一量级。
            out["area_msh"] = (au + ap) * 5.0e5 / mu.clamp(min=0.05, max=1.0)

        return out

    # -------------------------------------------------------------- Sora 条件
    def to_sora_tokens(self, q, B0, n_groups=None, n_max=15):
        """
        把一次前向输出转成 sunspot_Sora 的逐帧 token 矩阵 (T, 46)。

        token 布局： [n_groups, (lon, lat, A_spot_msh) × 15]
          · lon = Stonyhurst/CMD 度 / 90，clip [-1,1]（有符号）
          · lat = 度 / 90，clip [-1,1]
          · A_spot_msh = sqrt(A)/sqrt(1191.4254)，clip [0,3]
          · 群按 A_spot_msh 降序；空槽 0；有效位标志是 A_spot_msh > 0

        q : forward 的返回（必须由带 B0 的调用产生，即有 mu / area_msh）
        n_groups : 每帧群数；None → 用 n_max 个槽位全填（槽位为非零即有效）
        """
        if "area_msh" not in q:
            raise ValueError("to_sora_tokens 需要 forward(..., B0=...) 的输出")
        import numpy as _np
        cmd = q["cmd"].detach().cpu().numpy()          # (K,T)
        lat = q["lat"].detach().cpu().numpy()
        amsh = q["area_msh"].detach().cpu().numpy()
        K, T = cmd.shape
        tok = _np.zeros((T, 1 + 3 * int(n_max)), dtype=_np.float32)
        for ti in range(T):
            order = _np.argsort(-amsh[:, ti])          # 面积降序
            ng = K if n_groups is None else int(n_groups)
            tok[ti, 0] = float(_np.clip(
                _np.log1p(min(ng, n_max)) / _np.log1p(n_max), 0.0, 1.0))
            for slot, k in enumerate(order[:int(n_max)]):
                a = float(amsh[k, ti])
                if a <= 0.0:
                    continue
                o = 1 + 3 * slot
                tok[ti, o + 0] = float(_np.clip(cmd[k, ti] / 90.0, -1.0, 1.0))
                tok[ti, o + 1] = float(_np.clip(lat[k, ti] / 90.0, -1.0, 1.0))
                tok[ti, o + 2] = float(_np.clip(
                    _np.sqrt(a) / _np.sqrt(1191.4254365671309), 0.0, 3.0))
        return tok

    def n_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
