# -*- coding: utf-8 -*-
"""
投影律检验：单一黑子过日面时，投影面积是否随 mu 线性变化
==========================================================
假设  A_proj(theta)/A_proj(0) = mu = cos(lat)cos(lon - L0)
若成立，则 A_frac / mu 应近似常数（黑子自身面积不变时）。
"""
import os
import sys
import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = r"f:\project_2026\solar_dataset\processed"
mr = pd.read_csv(os.path.join(ROOT, "06_master_records", "master_records.csv"))


def wrap180(x):
    return (x + 180.0) % 360.0 - 180.0


m = mr[mr["has_spot"] == True].copy()
m["date"] = pd.to_datetime(m["T_REC"].str[:10], format="%Y.%m.%d", errors="coerce")
m["dlon"] = wrap180(m["lon"] - m["L0"])
m["mu"] = np.cos(np.radians(m["lat"])) * np.cos(np.radians(m["dlon"]))
m = m[m["mu"] > 0].copy()
m["Au_over_mu"] = m["area_umbra_frac"] / m["mu"]
m["Ap_over_mu"] = m["area_penumbra_frac"] / m["mu"]

print("总含黑子帧:", len(m))
print("mu 分布分位:", np.round(np.percentile(m["mu"], [1, 25, 50, 75, 99]), 3))
print()

# ---- 1) 全样本：A/mu 是否与 mu 无关 ----
bins = [0.0, 0.3, 0.5, 0.7, 0.85, 1.001]
lab = ["0.00-0.30", "0.30-0.50", "0.50-0.70", "0.70-0.85", "0.85-1.00"]
m["mu_bin"] = pd.cut(m["mu"], bins=bins, labels=lab)
g = m.groupby("mu_bin", observed=True).agg(
    n=("mu", "size"), mu_med=("mu", "median"),
    Au_over_mu=("Au_over_mu", "median"),
    Ap_over_mu=("Ap_over_mu", "median"),
    Au=("area_umbra_frac", "median"),
    Ap=("area_penumbra_frac", "median"),
)
print("【1】全样本：A_frac / mu 随 mu 的变化（投影律检验）")
print(g.round(6).to_string())
print()

# ---- 2) 单一黑子过日面事件追踪 ----
print("【2】单黑子（n_groups==1）轨事件追踪：A_frac / mu 的稳定性")
single = m[m["n_groups"] == 1].copy()
single = single.sort_values("date")
# 按 (lat 分箱, 时间连续性) 聚事件
single["lat_bin"] = (single["lat"] / 5).round()
events = []
for (lb,), sub in single.groupby(["lat_bin"]):
    sub = sub.sort_values("date").reset_index(drop=True)
    if len(sub) < 5:
        continue
    grp = (sub["date"].diff().dt.days.fillna(1) > 5).cumsum()
    for _, ev in sub.groupby(grp):
        if len(ev) >= 5:
            events.append(ev)
events.sort(key=lambda e: -len(e))
for ev in events[:3]:
    print(f"\n--- 事件: lat≈{ev['lat'].median():+.1f}  "
          f"{ev['date'].min().date()} ~ {ev['date'].max().date()}  n={len(ev)} ---")
    cols = ["date", "dlon", "lat", "mu", "area_umbra_frac", "area_penumbra_frac",
            "Au_over_mu", "Ap_over_mu"]
    show = ev[cols].copy()
    show["date"] = show["date"].dt.strftime("%Y-%m-%d")
    print(show.round(6).to_string(index=False))
    cv = ev["Au_over_mu"].std() / ev["Au_over_mu"].mean()
    print(f"  Au/mu 变异系数 CV = {cv:.3f}  (越小说明投影律越成立)")
print()

# ---- 3) 与真实经纬度的一致性 ----
print("【3】单黑子事件的 dlon 应随日期单调漂移（自转），共取 slope：")
for ev in events[:3]:
    if len(ev) < 5:
        continue
    x = (ev["date"] - ev["date"].min()).dt.total_seconds().values / 86400.0
    y = ev["dlon"].values
    sl = np.polyfit(x, y, 1)[0]
    print(f"  lat≈{ev['lat'].median():+.1f}: d(dlon)/dt = {sl:+.1f} deg/day  "
          f"(理论值 ≈ -{360/27.2753:.1f} deg/day 相对 L0)")
