# -*- coding: utf-8 -*-
"""
步骤⑧：构建【光变曲线数据集】（本项目的唯一交付物）
=====================================================
背景
----
数据集原先的设计把「逐像素 ΔI 场」当作观测输入 —— **这是错误的**：
真实的、可用的观测只有 **一维时序光变曲线**（每帧一个标量）。
本步骤把交付物改为光变曲线，并把 2D 场降级为**一次性内部中间产物**。

观测定义
--------
    F_raw(t)  绝对总通量 = Σ_disk I(x,y) · (DSUN/AU)²      （已是物理量，不归一化）
    F_bg(t)   太阳活动周基线（181 天滚动中位数，**只用光变曲线本身**估计）
    dF_rel(t) 黑子辐射亏损 = (F_bg − F_raw) / F_bg          （>0 表示比基线暗）

⚠️ 原先 tsi_sequences.npz 里的 F_norm 是**逐 split z-score**（train/validate
   各用各的 mean/std）→ 两组不可比、且丢掉了绝对幅度语义（幅度正对应黑子面积）。
   本步骤**只用 F_raw**，重算基线。

真值
----
    主导群参数  ← 06_master_records/master_records.csv（已有）
    总面积 a_total ← 本步骤从 ΔI 场**像素计数**得到：
        a_total  = #{ΔI < −0.15} / n_disk      （与光变曲线亏损口径一致，覆盖全部群）
        a_umbra  = #{ΔI < −0.30} / n_disk
    ⚠️ 关键：**光变曲线亏损 = 所有黑子群的叠加**，而 master_records 只标注主导群。
       故本步骤额外给出 a_total（全群）作为"与光变曲线同口径"的面积真值。

输出
----
    processed/08_lightcurve/lightcurve.csv      逐帧主表
    processed/08_lightcurve/windows.jsonl       56 帧滑窗索引
    processed/08_lightcurve/dataset_stats.json  统计
    processed/08_lightcurve/README.md           交付说明

用法
----
    & "E:\\Anaconda\\envs\\opensora12\\python.exe" 08_build_lightcurve.py
"""
import os
import sys
import json
import numpy as np
import pandas as pd
from tqdm import tqdm

import config_dataset as C

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

P8 = os.path.join(C.OUTPUT_ROOT, "08_lightcurve")

# 时间区间与划分（见 config_dataset 步骤⑧）
LC_BEGIN = C.LC_BEGIN            # "2017-01-01"
LC_END = C.LC_END                # "2021-01-01"
SPLIT_DATE = C.LC_SPLIT_DATE     # "2019-07-01"
GAP_DAYS = C.LC_GAP_DAYS         # 55

# 基线（太阳活动周趋势）估计参数
BG_WINDOW_DAYS = C.LC_BG_WINDOW_DAYS
BG_MIN_PERIODS = C.LC_BG_MIN_PERIODS
WINDOW = C.WINDOW_SIZE           # 56
STRIDE = C.WINDOW_STRIDE         # 1
MAX_GAP = C.MAX_WINDOW_GAP       # 1


def parse_date(s):
    return pd.Timestamp(str(s)[:10].replace(".", "-"))


def build_lightcurve():
    """逐帧主表：绝对通量 + 活动周基线 + 亏损 + 各级面积真值。"""
    # ---- 1. 绝对通量 F_raw（复用步骤④已算好的绝对值；F_norm 一律不用）----
    z = np.load(os.path.join(C.P7, "tsi_sequences.npz"), allow_pickle=True)
    frames = []
    for sp in (C.SPLIT_TRAIN, C.SPLIT_VALID):
        trec = [str(x) for x in z[f"{sp}_T_REC"]]
        fraw = np.asarray(z[f"{sp}_F_raw"], dtype=np.float64)
        frames.append(pd.DataFrame(dict(T_REC=trec, split=sp, F_raw=fraw)))
    lc = pd.concat(frames, ignore_index=True)
    lc["date"] = lc["T_REC"].map(parse_date)
    lc = lc.sort_values("date").reset_index(drop=True)

    # ---- 1b. 限定时间区间 2017-01-01 ~ 2021-01-01（用户指定）----
    n_all = len(lc)
    m = (lc["date"] >= pd.Timestamp(LC_BEGIN)) & (lc["date"] < pd.Timestamp(LC_END))
    lc = lc.loc[m].reset_index(drop=True)
    print(f"  时间窗 {LC_BEGIN} ~ {LC_END}: {n_all} -> {len(lc)} 帧")

    # ---- 1c. 无泄露时间块划分（覆盖上游的 train/validate）----
    #     训练窗结束日 < 切点 ≤ 测试窗起始日；跨切点窗口入缓冲带（两边都不用）
    cut = pd.Timestamp(SPLIT_DATE)
    gap = pd.Timedelta(days=GAP_DAYS)
    span = pd.Timedelta(days=WINDOW - 1)          # 窗跳度 = 55 天
    lc["split"] = "buffer"
    lc.loc[lc["date"] + span < cut, "split"] = C.SPLIT_TRAIN
    lc.loc[lc["date"] >= cut, "split"] = C.SPLIT_VALID
    n_buf = int((lc["split"] == "buffer").sum())
    print(f"  划分切点 {SPLIT_DATE}（缓冲 {GAP_DAYS} 天）: "
          f"train {int((lc.split==C.SPLIT_TRAIN).sum())} / "
          f"test {int((lc.split==C.SPLIT_VALID).sum())} / buffer {n_buf} 帧")

    # ---- 2. 活动周基线：181 天滚动中位数（只用光变曲线，无泄露）----
    #      ⚠️ 基线在**全体帧**上用滚动中位数估计（局部、无标签），
    #         不依赖 train/test 划分，故不构成划分泄露。
    s = pd.Series(lc["F_raw"].values, index=lc["date"])
    bg = s.rolling(f"{BG_WINDOW_DAYS}D", center=True,
                   min_periods=BG_MIN_PERIODS).median()
    lc["F_bg"] = bg.values
    lc["bg_ok"] = np.isfinite(bg.values)
    if not lc["bg_ok"].all():
        n = int((~lc["bg_ok"]).sum())
        print(f"  ⚠️ 基线未定义（边缘）帧 {n} 个 -> 后续窗口会被剔除")
    # ⚠️ 实测行为（2026-10-05 核查确认）：边缘帧的 F_bg / dF_rel **保持 NaN**。
    #    下方原先的 fillna 只作用于**局部变量 bg**、未写回 lc["F_bg"]，故无效。
    #    这些帧均已打标 bg_ok=False，且 build_windows 会因 bg_ok 过滤而**不纳入任何窗口**
    #    → 对 windows.jsonl 与全部下游无影响（已核查：边缘帧与窗口 idx 交集 = 0）。
    #    若需让 lightcurve.csv 自洽（dF_rel 处处有定义），应改为写回：
    #        bg = bg.fillna(s.expanding(min_periods=1).median()); lc["F_bg"] = bg.values
    lc["dF_rel"] = (lc["F_bg"] - lc["F_raw"]) / lc["F_bg"]

    # ---- 3. 真值：主导群参数 ----
    m = pd.read_csv(os.path.join(C.P6, "master_records.csv"))
    m = m.rename(columns={c: f"dom_{c}" for c in
                          ["lon", "lat", "area_umbra_frac", "area_penumbra_frac",
                           "area_spot_frac", "tilt_deg"]})
    lc = lc.merge(m[["T_REC", "has_spot", "n_groups", "dom_lon", "dom_lat",
                     "dom_area_umbra_frac", "dom_area_penumbra_frac",
                     "dom_area_spot_frac", "dom_tilt_deg", "B0", "L0", "P"]],
                  on="T_REC", how="left")

    # ---- 4. 全部群的面积（像素计数口径 = 与光变曲线亏损同口径）----
    meta = pd.read_csv(os.path.join(C.P5, "dI_metadata.csv"))
    stem2path = {}
    for _, r in meta.iterrows():
        stem = str(r["filename"]).replace(".fits", "")
        stem2path[stem] = (r["split"], stem)
    # T_REC -> dI 文件 stem（filename 形如 hmi...20140101_000000_TAI.1.continuum.fits）
    path_of = {}
    for _, r in meta.iterrows():
        stem = str(r["filename"]).replace(".fits", "")
        path_of[str(r["T_REC"])] = (r["split"], os.path.join(C.P5, r["split"], f"{stem}_dI.npy"))

    a_tot, a_umb, n_disk = [], [], []
    for trec in tqdm(lc["T_REC"], desc="统计全群面积", ncols=80):
        sp, p = path_of.get(trec, (None, None))
        if p is None or not os.path.exists(p):
            a_tot.append(np.nan); a_umb.append(np.nan); n_disk.append(np.nan)
            continue
        dI = np.load(p)
        ok = np.isfinite(dI)
        nd = int(ok.sum())
        if nd == 0:
            a_tot.append(np.nan); a_umb.append(np.nan); n_disk.append(0)
            continue
        a_tot.append(float(((dI < C.PENUMBRA_DELTA) & ok).sum()) / nd)
        a_umb.append(float(((dI < C.UMBRA_DELTA) & ok).sum()) / nd)
        n_disk.append(nd)
    lc["a_total"] = a_tot          # 全群半影面积占比（与亏损同口径）
    lc["a_umbra_total"] = a_umb    # 全群本影面积占比
    lc["n_disk"] = n_disk

    # ---- 5. 主导群的中心角距余弦 mu（位置可观测性用）----
    dl = np.deg2rad(lc["dom_lon"] - lc["L0"])
    b = np.deg2rad(lc["dom_lat"]); b0 = np.deg2rad(lc["B0"])
    lc["mu_dom"] = np.sin(b) * np.sin(b0) + np.cos(b) * np.cos(b0) * np.cos(dl)

    # ---- 6. 派生：主导群占全群面积的比例（多群污染度）----
    lc["dom_share"] = lc["dom_area_spot_frac"] / lc["a_total"].replace(0, np.nan)
    return lc


def build_windows(lc):
    """56 帧滑窗（1 天步长）；窗口内缺口 > MAX_GAP 则跳过。

    仅保留 split ∈ {train, test} 的窗口（缓冲带帧可作窗口尾部，但窗口
    **整体**必须落在同一段——否则就跨切点泄露了）。
    """
    lc = lc.reset_index(drop=True)
    n = len(lc)
    out = []
    for i in range(0, n - WINDOW + 1):
        seg = lc.iloc[i: i + WINDOW]
        # 窗口必须完整落在同一段（train 或 test），否则跨切点泄露
        if not bool((seg["split"] == seg["split"].iloc[0]).all()):
            continue
        if seg["split"].iloc[0] == "buffer":
            continue
        # 基线必须全程有效（剔除边缘效应帧）
        if not bool(seg["bg_ok"].all()):
            continue
        gaps = int((seg["date"].diff().dt.days.dropna() > MAX_GAP).sum())
        if gaps > MAX_GAP:
            continue
        # 至少要有若干帧含黑子（否则是纯宁静窗，无监督信号）
        if int(seg["has_spot"].sum()) < 1:
            continue
        # ---- N=1 口径：含黑子帧里主导群占全群面积的比例（趋近 1 才"干净"）----
        sp_frames = seg[seg["has_spot"] == True]                      # noqa: E712
        share = sp_frames["dom_share"].dropna()
        dom_share_med = float(share.median()) if len(share) else np.nan
        n_groups_max = int(seg["n_groups"].max())
        clean1 = bool(np.isfinite(dom_share_med) and dom_share_med >= 0.8)
        out.append(dict(
            sample_id=f"{seg['split'].iloc[0]}_{seg['date'].iloc[0]:%Y%m%d}",
            split=seg["split"].iloc[0],
            start_T_REC=seg["T_REC"].iloc[0], end_T_REC=seg["T_REC"].iloc[-1],
            window_size=WINDOW, n_gap_in_window=gaps,
            idx=seg.index.tolist(),
            T_REC=seg["T_REC"].tolist(),
            F_raw=seg["F_raw"].tolist(), F_bg=seg["F_bg"].tolist(),
            dF_rel=seg["dF_rel"].tolist(),
            B0=seg["B0"].tolist(), L0=seg["L0"].tolist(), P=seg["P"].tolist(),
            bg_ok=seg["bg_ok"].tolist(),
            n_groups=seg["n_groups"].fillna(0).astype(int).tolist(),
            n_groups_max=n_groups_max,
            dom_share_med=dom_share_med,
            clean1=clean1,
            a_total=seg["a_total"].tolist(),
            dom_share=seg["dom_share"].tolist(),
            dom_lon=seg["dom_lon"].tolist(), dom_lat=seg["dom_lat"].tolist(),
            dom_au=seg["dom_area_umbra_frac"].tolist(),
            dom_ap=seg["dom_area_penumbra_frac"].tolist(),
            dom_has=seg["has_spot"].fillna(False).astype(bool).tolist(),
            mu_dom=seg["mu_dom"].tolist(),
        ))
    return out


def main():
    os.makedirs(P8, exist_ok=True)
    print("=" * 80)
    print("步骤⑧：构建光变曲线数据集")
    print("=" * 80)

    lc = build_lightcurve()
    lc.to_csv(os.path.join(P8, "lightcurve.csv"), index=False, encoding="utf-8-sig")
    print(f"\n✓ lightcurve.csv  {len(lc)} 帧")
    print(f"  dF_rel  中位 {lc.dF_rel.median():+.3e}  p90 {lc.dF_rel.quantile(.9):+.3e}")
    print(f"  a_total 中位 {lc.a_total.median():.3e}  非零 {(lc.a_total>0).sum()} 帧")
    print(f"  dom_share 中位 {lc.dom_share.median():.3f}  "
          f"(主导群占全群面积比例；<1 表示存在未标注的其它群)")
    wins = build_windows(lc)
    with open(os.path.join(P8, "windows.jsonl"), "w", encoding="utf-8") as f:
        for w in wins:
            f.write(json.dumps(w, ensure_ascii=False) + "\n")
    print(f"\n✓ windows.jsonl  {len(wins)} 个 56 帧窗口")
    for sp in (C.SPLIT_TRAIN, C.SPLIT_VALID):
        k = [w for w in wins if w["split"] == sp]
        kc = [w for w in k if w["clean1"]]
        print(f"    [{sp}] {len(k)} 窗，其中 N=1 干净窗 {len(kc)}")

    per_split = {}
    for sp in (C.SPLIT_TRAIN, C.SPLIT_VALID):
        mask = lc["split"] == sp
        per_split[sp] = dict(
            n_frames=int(mask.sum()),
            n_windows=int(sum(1 for w in wins if w["split"] == sp)),
            dF_rel_median=float(lc.loc[mask, "dF_rel"].median()),
            a_total_median=float(lc.loc[mask, "a_total"].median()),
        )
    stats = dict(
        n_frames=int(len(lc)),
        n_windows=int(len(wins)),
        n_buffer=int((lc["split"] == "buffer").sum()),
        date_range=[LC_BEGIN, LC_END],
        split_date=SPLIT_DATE, gap_days=GAP_DAYS,
        bg_window_days=BG_WINDOW_DAYS,
        window_size=WINDOW, stride=STRIDE, max_gap=MAX_GAP,
        n_max=C.LC_N_MAX,
        obs_definition="dF_rel = (F_bg - F_raw)/F_bg, F_bg = 181d rolling median",
        truth_definition="dom_* = master_records 主导群; a_total = 全群阈值像素计数/日面",
        warning="光变亏损是全部群的叠加，而 dom_* 仅主导群；dom_share 中位 <1 时须注意",
        per_split=per_split,
    )
    with open(os.path.join(P8, "dataset_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(f"\n✓ dataset_stats.json")
    print(f"\n全部产物 -> {P8}")


if __name__ == "__main__":
    main()
