# -*- coding: utf-8 -*-
"""
train_lc.py —— 光变曲线 PINN 的逐窗反演
=========================================
    q(t) = MLP(t)  →  正演  →  dF_hat(t)  ↔  dF_obs(t)

⚠️ 与"全局回归网络"的关键区别：这是**逐窗独立反演**（per-window inverse solve）。
   每个窗口单独优化一组网络参数，使该窗的正演光变曲线拟合观测。
   观测是**约束**，不是输入 —— 这是逆问题的正确形式。

⚠️ 真值（recognition 黑子识别结果）**不进入损失**。逐窗反演下把该窗真值放进
   该窗损失 = 把答案喂给求解器（循环论证）：既不能衡量光变曲线的信息量
   （那应做可辨识性分析，见 identifiability.py / degeneracy_lc.py /
   oracle_area.py），也不构成泛化证据。真值仅用于评估与相位锚。

用法
----
    & "E:\\Anaconda\\envs\\opensora12\\python.exe" train_lc.py --epochs 400
    ... --use-phi 0        # 消融：Φ≡1（纯面积）
    ... --n 20             # 只跑前 20 个窗（冒烟）
"""
import os
import sys
import json
import time
import argparse
import numpy as np
import torch

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config_lc as C
import data_lc as D
import losses_lc as L
from model_lc import LightCurvePINN
from forward_lc import forward_lightcurve
from phi_lc import PhiCalib


def solve_window(w, phi_calib, device, epochs, lr, use_phi=True, seed=0):
    """逐窗反演：返回该窗的 q(t) 预测与损失记录。"""
    torch.manual_seed(seed)
    a = D.to_arrays(w)
    phi0 = D.phase_anchor(w)

    t = torch.as_tensor(a["t"], device=device)
    B0 = torch.as_tensor(a["B0"], device=device)
    L0 = torch.as_tensor(a["L0"], device=device)
    dF = torch.as_tensor(a["dF"], device=device)

    model = LightCurvePINN(n_max=C.N_MAX).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))

    log = []
    for ep in range(epochs):
        model.train()
        opt.zero_grad(set_to_none=True)
        q = model(t, L0, phi0=phi0)
        dF_hat = forward_lightcurve(q, B0, L0, phi_calib, use_phi=use_phi,
                                   n_max=C.N_MAX)

        l_data = L.data_loss(dF_hat, dF)
        l_ode = L.ode_loss(q, t)
        l_smooth = L.smooth_loss(q, t)
        l_reg, parts = L.reg_loss(q)

        loss = (C.LAM_DATA * l_data + C.LAM_ODE * l_ode
                + C.LAM_SMOOTH * l_smooth + l_reg)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sched.step()
        if ep % 50 == 0 or ep == epochs - 1:
            log.append(dict(ep=ep, data=float(l_data), ode=float(l_ode),
                            smooth=float(l_smooth), reg=float(l_reg)))

    model.eval()
    with torch.no_grad():
        q = model(t, L0, phi0=phi0)
        dF_hat = forward_lightcurve(q, B0, L0, phi_calib, use_phi=use_phi,
                                   n_max=C.N_MAX)
    pred = dict(
        lon=q["lon"].cpu().numpy(), lat=q["lat"].cpu().numpy(),
        au=q["au"].cpu().numpy(), ap=q["ap"].cpu().numpy(),
        dF_hat=dF_hat.cpu().numpy(),
    )
    return pred, a, log


def _tolist(x):
    """numpy 数组 → 可 JSON 序列化的嵌套 list（保留 NaN 为 null）。"""
    a = np.asarray(x, dtype=np.float64)
    return [None if not np.isfinite(v) else float(v) for v in a.ravel().tolist()] \
        if a.ndim == 1 else [_tolist(row) for row in a]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=C.EPOCHS)
    ap.add_argument("--lr", type=float, default=C.LR)
    ap.add_argument("--use-phi", type=int, default=1, help="1=用Φ(μ), 0=消融")
    ap.add_argument("--n", type=int, default=0, help=">0 时只跑前 n 个窗（冒烟）")
    ap.add_argument("--seed", type=int, default=C.SEED)
    args = ap.parse_args()

    device = C.DEVICE if torch.cuda.is_available() else "cpu"
    os.makedirs(C.OUT_DIR, exist_ok=True)
    phi_calib = PhiCalib()
    print("=" * 78)
    print("光变曲线 PINN · 逐窗反演（N=%d, use_phi=%d）" % (C.N_MAX, args.use_phi))
    print("=" * 78)
    print(f"Φ 标定: {phi_calib.summary()}")
    print(f"device={device}  epochs={args.epochs}  lr={args.lr}")

    wins = D.load_windows(only_clean_n1=True)
    if args.n > 0:
        wins = wins[: args.n]
    n_tr = sum(1 for w in wins if w["split"] == C.SPLIT_TRAIN)
    print(f"窗口 {len(wins)}（train {n_tr} / test {len(wins)-n_tr}）\n")

    out, t0 = [], time.time()
    for i, w in enumerate(wins):
        pred, a, log = solve_window(w, phi_calib, device, args.epochs, args.lr,
                                    use_phi=bool(args.use_phi), seed=args.seed)
        rec = dict(sample_id=w["sample_id"], split=w["split"], date=a["date"],
                   dF_obs=_tolist(a["dF"]), dF_hat=_tolist(pred["dF_hat"]),
                   lon_pred=_tolist(pred["lon"]), lat_pred=_tolist(pred["lat"]),
                   au_pred=_tolist(pred["au"]), ap_pred=_tolist(pred["ap"]),
                   lon_true=_tolist(a["truth"]["lon"]),
                   lat_true=_tolist(a["truth"]["lat"]),
                   au_true=_tolist(a["truth"]["au"]),
                   ap_true=_tolist(a["truth"]["ap"]),
                   has_true=[bool(v) for v in a["truth"]["has"]],
                   a_total_true=_tolist(a["truth"]["a_total"]),
                   # 窗口级元信息：用于解读 N=1 单黑子假设的成立程度
                   clean1=bool(w.get("clean1", False)),
                   n_groups_max=int(w.get("n_groups_max", 0)),
                   dom_share_true=_tolist(a["truth"]["share"]))
        out.append(rec)
        if (i + 1) % 25 == 0 or i == len(wins) - 1:
            print(f"  {i+1}/{len(wins)}  [{time.time()-t0:.0f}s]", flush=True)

    tag = "phi" if args.use_phi else "nophi"
    with open(os.path.join(C.OUT_DIR, f"pred_{tag}.json"), "w",
              encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
    print(f"\n✓ 完成，用时 {time.time()-t0:.0f}s -> {C.OUT_DIR}/pred_{tag}.json")


if __name__ == "__main__":
    main()
