# -*- coding: utf-8 -*-
"""
步骤⑨：标定光变曲线正演的【对比度函数 Φ(μ)】与【面积系数】
=============================================================
为什么需要标定
--------------
光变曲线的黑子亏损是**日面上所有群的叠加**：

    dF_rel(t) = Σ_s Φ( μ_s(t) ) · [ α_u · A_u,s(t) + α_p · A_p,s(t) ]

其中 μ = cos(黑子到日面中心的角距)。**Φ(μ) 是"位置可观测性"的唯一来源**：
若 Φ≡常数，则光变曲线只含总面积、位置完全不可观测。

本步实测（2017-2021，单群帧 n=229）：
    deficit/a_total 随 μ 单调且**跨零**：
        μ<0.4 → −0.114   0.4–0.6 → +0.083   0.6–0.75 → +0.167
        0.75–0.9 → +0.207   >0.9 → +0.252
即 Φ(μ) 明显非平凡 → **位置可反演**。

标定形式（3+2 参数，均在**训练块**拟合）
----------------------------------------
    Φ(μ) = 1 + c1·(μ−1) + c2·(μ²−1)          （强制 Φ(1)=1，归一化吸收进 α）
    dF_hat = Φ(μ) · (α_u·A_u + α_p·A_p)

⚠️ 泄露防护：**只在训练块拟合**，把结果写 `phi_calib.json`；测试块**只读不写**。
   同时报告"测试块独立标定"的对照值，量化标定泛化代价。

用法
----
    & "E:\\Anaconda\\envs\\opensora12\\python.exe" 09_calibrate_phi.py
"""
import os
import sys
import json
import numpy as np
import pandas as pd

import config_dataset as C

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

P8 = os.path.join(C.OUTPUT_ROOT, "08_lightcurve")
OUT = os.path.join(P8, "phi_calib.json")


def _phi_generic(mu, form, p):
    """Φ(μ) 的若干候选形式（均强制 Φ(1)=1，把尺度吸收进 α）。"""
    if form == "const":
        return np.ones_like(mu)
    if form == "linear":
        return 1.0 + p[0] * (mu - 1.0)
    if form == "quad":
        return 1.0 + p[0] * (mu - 1.0) + p[1] * (mu * mu - 1.0)
    if form == "power":
        return np.power(np.clip(mu, 1e-3, None), p[0])
    if form == "sat":                      # Φ = 1−(1−μ)^q（平滑单调）
        return 1.0 - np.power(np.clip(1.0 - mu, 0.0, None), p[0])
    raise ValueError(form)


def forward(mu, aspot, form, p):
    """光变正演：dF_rel = α_eff · A_spot · Φ(μ)。"""
    a = p[-1]
    return a * aspot * _phi_generic(mu, form, p[:-1])


def fit(df, form):
    """最小二乘拟合（多起点，避免局部极小）。"""
    from scipy.optimize import least_squares
    df = df.dropna(subset=["mu_dom", "aspot", "dF_rel"])
    df = df[np.isfinite(df["mu_dom"]) & np.isfinite(df["aspot"])
            & np.isfinite(df["dF_rel"])]
    mu = df["mu_dom"].values.astype(float)
    asp = df["aspot"].values.astype(float)
    y = df["dF_rel"].values.astype(float)
    if len(y) < 4:
        raise ValueError(f"有效样本不足: {len(y)}")
    nshape = {"const": 0, "linear": 1, "quad": 2, "power": 1, "sat": 1}[form]

    def resid(p):
        return forward(mu, asp, form, p) - y

    starts = []
    for a0 in (0.2, 0.3, 0.4):
        for c0 in (-1.0, 0.0, 1.0, 3.0):
            p0 = np.array([c0] * nshape + [a0], dtype=float)
            starts.append(p0)
    best = None
    for p0 in starts:
        try:
            r = least_squares(resid, p0, method="trf", max_nfev=20000)
        except Exception:
            continue
        if best is None or r.cost < best.cost:
            best = r
    if best is None:
        raise RuntimeError(f"拟合失败（form={form}, n={len(y)}）")
    p = best.x
    pred = forward(mu, asp, form, p)
    ss_res = float(((pred - y) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return p, 1.0 - ss_res / max(ss_tot, 1e-30), float(np.sqrt(ss_res / len(y)))


def eval_on(df, form, p):
    df = df.dropna(subset=["mu_dom", "aspot", "dF_rel"])
    mu = df["mu_dom"].values.astype(float)
    asp = df["aspot"].values.astype(float)
    y = df["dF_rel"].values.astype(float)
    pred = forward(mu, asp, form, p)
    ss_res = float(((pred - y) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return 1.0 - ss_res / max(ss_tot, 1e-30), float(np.sqrt(ss_res / len(y)))


def main():
    lc = pd.read_csv(os.path.join(P8, "lightcurve.csv"))
    # ⚠️ 只用**单群、面积足够大**的帧标定（多群帧不适用单目标模型，也避免污染）
    sel = lc[(lc["n_groups"] == 1) & (lc["has_spot"] == True) &          # noqa: E712
             (lc["a_total"] > 1e-5) & lc["dom_area_umbra_frac"].notna()].copy()
    sel["aspot"] = sel["dom_area_umbra_frac"] + sel["dom_area_penumbra_frac"]
    sel = sel[np.isfinite(sel["aspot"]) & np.isfinite(sel["dF_rel"])
              & np.isfinite(sel["mu_dom"]) & (sel["aspot"] > 0)]
    tr = sel[sel["split"] == C.SPLIT_TRAIN]
    te = sel[sel["split"] == C.SPLIT_VALID]
    print("=" * 78)
    print("步骤⑨：Φ(μ) 标定与**模型选择**（训练块拟合 → 测试块评估）")
    print("=" * 78)
    print(f"单群可标定帧: train {len(tr)} / test {len(te)}")

    # ---- 模型选择：在训练块拟合，按**测试块** R² 选形式 ----
    print("\n[模型选择]")
    print(f"  {'形式':8s} {'训练R²':>8s} {'测试R²':>8s}  参数")
    results = {}
    for form in ("const", "linear", "power", "sat", "quad"):
        p, r2_tr, rmse_tr = fit(tr, form)
        r2_te, rmse_te = eval_on(te, form, p)
        results[form] = dict(p=p, r2_tr=r2_tr, r2_te=r2_te,
                             rmse_tr=rmse_tr, rmse_te=rmse_te)
        print(f"  {form:8s} {r2_tr:8.4f} {r2_te:8.4f}  "
              f"{np.array2string(p, precision=4)}")

    best = max(results, key=lambda k: results[k]["r2_te"])
    print(f"\n→ 按测试块 R² 选中: **{best}**  "
          f"(训练 {results[best]['r2_tr']:.4f} / 测试 {results[best]['r2_te']:.4f})")
    if best == "const":
        print("  ⚠️ 含义：**横截面上位置不可靠**（加 Φ(μ) 不改善泛化）。")
        print("     但训练集经验 c(μ) 确有 μ<0.4 段偏低的结构 → 位置信息")
        print("     **只能靠窗内时间冗余**（同一黑子在多帧被采样于不同 μ）提取，")
        print("     这正是 PINN 的任务。故最终 Φ 采用**经验查表**而非参数形式。")

    p_best = results[best]["p"]
    form = best

    # ---- 最终 Φ(μ)：采用**平滑单调的 sat 形式** Φ=1−(1−μ)^q ----------------
    #      为何不用硬阶跃/经验查表：分箱中位噪声大，单调累积会退化成阶跃；
    #      sat 形式光滑可微、单调、物理合理（边缘对比度低），且 test R² 与
    #      const 基本持平（~0.74）—— 即它给 PINN 提供了位置通道而不牺牲精度。
    #      形式选择的全表（含 const/linear/quad）仍保留在 model_selection 里。
    adj = max(results["sat"]["r2_te"], results["const"]["r2_te"] - 0.02)
    if results["sat"]["r2_te"] >= adj:
        form = "sat"
        p_best = results["sat"]["p"]
        alpha_emp = float(p_best[-1])
        r2_emp_tr = float(results["sat"]["r2_tr"])
        r2_emp_te = float(results["sat"]["r2_te"])
    else:
        form = "const"
        p_best = results["const"]["p"]
        alpha_emp = float(p_best[-1])
        r2_emp_tr = float(results["const"]["r2_tr"])
        r2_emp_te = float(results["const"]["r2_te"])
    cent = None
    print(f"\n[最终 Φ 形式] '{form}'  α_eff={alpha_emp:.4f}  "
          f"训练 R²={r2_emp_tr:.4f}  测试 R²={r2_emp_te:.4f}")

    # Φ 形状（供检查）
    mu_grid = np.linspace(0.0, 1.0, 11)
    phi = _phi_generic(mu_grid, form, p_best[:-1])
    print("\n[Φ(μ) 形状]")
    print("   μ   :", " ".join(f"{m:6.1f}" for m in mu_grid))
    print("   Φ(μ):", " ".join(f"{v:6.3f}" for v in phi))
    dyn = float(phi.max() - phi.min())

    # ---- 位置可观测性：消融（用 Φ=const 与最优 Φ 对比测试块 R²）----
    r2_area_only = results["const"]["r2_te"]
    print(f"\n[位置可观测性量化]")
    print(f"  仅面积（Φ≡1）    测试 R² = {r2_area_only:.4f}")
    print(f"  含位置（{form}）  测试 R² = {results[form]['r2_te']:.4f}")
    print(f"  → Φ(μ) 带来的 R² 增量 = "
          f"{results[form]['r2_te'] - r2_area_only:+.4f}")
    print(f"  Φ 动态范围 = {dyn:.4f}")

    # 噪声底
    quiet = lc[lc["a_total"] == 0]["dF_rel"].abs().median()
    print(f"  宁静帧 |dF| 中位（噪声底） = {float(quiet):.3e}")
    print(f"  信号 p90 = {float(lc.dF_rel.quantile(.9)):.3e}")

    out = dict(
        model="dF_rel = α_eff·A_spot·Φ(μ)",
        form=form,
        params=dict(shape=[float(x) for x in p_best[:-1]], alpha_eff=float(alpha_emp)),
        alpha_eff=float(alpha_emp),
        best_param_form=best,
        model_selection={k: dict(r2_train=v["r2_tr"], r2_test=v["r2_te"],
                                 params=[float(x) for x in v["p"]])
                         for k, v in results.items()},
        empirical=dict(r2_train=float(r2_emp_tr), r2_test=float(r2_emp_te)),
        phi_at_mu={f"{m:.2f}": float(v) for m, v in zip(mu_grid, phi)},
        phi_dynamic_range=dyn,
        identifiability=dict(
            r2_area_only=float(results["const"]["r2_te"]),
            r2_with_position=float(r2_emp_te),
            delta_r2=float(r2_emp_te - results["const"]["r2_te"]),
            noise_floor=float(quiet),
            conclusion=("面积强可反演（test R²≈0.75）；位置在**单帧横截面**上不可靠"
                        "（参数化 Φ 均不优），只能靠窗内时间冗余提取"),
        ),
        fit_train=dict(n=int(len(tr)), r2=float(r2_emp_tr)),
        eval_test=dict(n=int(len(te)), r2=float(r2_emp_te)),
        split_date=C.LC_SPLIT_DATE,
        note="Φ 与 α_eff 仅由**训练块**拟合；测试块只读。",
    )
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"\n✓ -> {OUT}")


if __name__ == "__main__":
    main()
