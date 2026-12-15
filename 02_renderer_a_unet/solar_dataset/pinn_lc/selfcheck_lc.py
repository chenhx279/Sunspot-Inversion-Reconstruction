# -*- coding: utf-8 -*-
"""
selfcheck_lc.py —— 单元自检（几何 / Φ / 正演 / 梯度 / 损失）
==============================================================
用法
----
    & "E:\\Anaconda\\envs\\opensora12\\python.exe" selfcheck_lc.py
"""
import os
import sys
import numpy as np
import torch

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config_lc as C
import losses_lc as L
from geometry_lc import mu_from_angles, carrington, from_carrington, wrap180
from model_lc import LightCurvePINN
from forward_lc import forward_lightcurve
from phi_lc import PhiCalib

ok_all = True


def check(name, cond, extra=""):
    global ok_all
    ok_all = ok_all and bool(cond)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name} {extra}")


def main():
    print("=" * 78)
    print("光变曲线 PINN 自检")
    print("=" * 78)

    # ---- ① 几何：μ 的极点与边界 ----
    print("\n① 几何 (μ)")
    mu_c = mu_from_angles(torch.tensor([0.0]), torch.tensor([0.0]),
                          torch.tensor([0.0]), torch.tensor([0.0]))
    check("日面中心 μ=1", abs(float(mu_c) - 1.0) < 1e-5, f"({float(mu_c):.6f})")
    mu_e = mu_from_angles(torch.tensor([90.0]), torch.tensor([0.0]),
                          torch.tensor([0.0]), torch.tensor([0.0]))
    check("东边缘 μ=0", abs(float(mu_e)) < 1e-5, f"({float(mu_e):.6f})")
    mu_b = mu_from_angles(torch.tensor([180.0]), torch.tensor([0.0]),
                          torch.tensor([0.0]), torch.tensor([0.0]))
    check("背面 μ<0", float(mu_b) < 0, f"({float(mu_b):.6f})")

    # ---- ② 共转经度往返 ----
    print("\n② 共转经度")
    lon = torch.tensor([123.4, 5.0, 350.0])
    L0 = torch.tensor([80.0, 200.0, 10.0])
    rt = from_carrington(carrington(lon, L0), L0)
    check("φ 往返一致", torch.allclose(rt, lon % 360.0, atol=1e-3))
    # wrap180 把角度映射到 [-180, 180)：故 180 → −180，−180 → −180
    w180 = float(wrap180(torch.tensor([180.0])))
    check("wrap180(180) = −180 且在区间内", abs(w180 + 180.0) < 1e-6, f"({w180:.1f})")
    _w = wrap180(torch.tensor([-181.0, 0.0, 359.0]))
    check("wrap180 落在 [-180,180)", bool(((_w >= -180) & (_w < 180)).all()),
          f"({_w.tolist()})")

    # ---- ③ Φ(μ) 形状 ----
    print("\n③ Φ(μ) 标定")
    pc = PhiCalib()
    print(f"     {pc.summary()}")
    mus = torch.linspace(0.0, 1.0, 21)
    phi = pc.phi(mus, use_phi=True)
    check("Φ(1)=1（归一化）", abs(float(pc.phi(torch.tensor([1.0]))[-1]) - 1.0) < 1e-6)
    check("Φ 非平凡（动态范围>0.3）", float(phi.max() - phi.min()) > 0.3,
          f"({float(phi.max()-phi.min()):.3f})")
    check("Φ≡1 消融可用", float(pc.phi(mus, use_phi=False).std()) < 1e-9)

    # ---- ④ 正演：面积单调性 + 位置响应 ----
    print("\n④ 正演")
    T = 8
    B0 = torch.zeros(T); L0v = torch.zeros(T); t = torch.arange(T).float()
    a_spot = torch.full((T,), 1e-4)
    q0 = dict(lon=torch.zeros(1, T), lat=torch.zeros(1, T),
              au=a_spot[None] * 0.33, ap=a_spot[None] * 0.67, dphi=torch.zeros(1, T))
    dF_center = forward_lightcurve(q0, B0, L0v, pc, n_max=1)
    q1 = dict(q0); q1["lon"] = torch.full((1, T), 80.0)      # 移到边缘
    dF_edge = forward_lightcurve(q1, B0, L0v, pc, n_max=1)
    check("面积↑ → 亏损↑", float(dF_center.mean()) > 0)
    check("中心亏损 > 边缘亏损（位置可观测）",
          float(dF_center.mean()) > float(dF_edge.mean()),
          f"(中心 {float(dF_center.mean()):.3e} vs 边缘 {float(dF_edge.mean()):.3e})")
    q2 = dict(q0); q2["au"] = q0["au"] * 2; q2["ap"] = q0["ap"] * 2
    dF_2x = forward_lightcurve(q2, B0, L0v, pc, n_max=1)
    check("面积×2 → 亏损×2", abs(float(dF_2x.mean() / dF_center.mean()) - 2.0) < 1e-4)

    # ---- ⑤ 梯度有限 ----
    print("\n⑤ 梯度")
    model = LightCurvePINN()
    print(f"     参数量 = {model.n_params():,}")
    L0f = torch.full((T,), 100.0)
    q = model(t, L0f, phi0=0.0)
    for k in ("lon", "lat", "au", "ap"):
        q[k].retain_grad()
    dFh = forward_lightcurve(q, B0, L0f, pc, n_max=1)
    dFh.sum().backward()
    bad = [k for k in ("lon", "lat", "au", "ap")
           if q[k].grad is None or not torch.isfinite(q[k].grad).all()]
    check("q 各分量梯度有限", len(bad) == 0, f"(bad={bad})")
    g = [p.grad for p in model.parameters() if p.grad is not None]
    check("网络参数有梯度", len(g) > 0)

    # ---- ⑥ 损失有限 ----
    print("\n⑥ 损失")
    dF_obs = dFh.detach() + 1e-5
    l_d = L.data_loss(dFh, dF_obs)
    l_o = L.ode_loss(q, t)
    l_s = L.smooth_loss(q, t)
    l_r, _ = L.reg_loss(q)
    vals = dict(data=l_d, ode=l_o, smooth=l_s, reg=l_r)
    check("各损失有限", all(torch.isfinite(v) for v in vals.values()),
          f"({ {k: round(float(v),6) for k,v in vals.items()} })")
    check("完美拟合 → data=0", float(L.data_loss(dFh, dFh)) < 1e-12)

    print("\n" + "=" * 78)
    print("全部 PASS" if ok_all else "存在 FAIL")
    print("=" * 78)
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
