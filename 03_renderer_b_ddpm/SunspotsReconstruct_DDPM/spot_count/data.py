# -*- coding: utf-8 -*-
"""
data.py —— 两个数据 profile 的统一读取
=======================================
统一输出记录：
    dict(sample_id, split, date, y, B0, L0, truth, meta)

    y    : (T,) 亏损时序，**>0 表示比基线暗**（已按 profile 的 deficit_sign 统一）
    B0   : (T,) 日面纬度角（度）
    L0   : (T,) 中央子午线经度（度）
    truth: dict 或 None（d1 有 n_groups 真值；d2 无）

d2 的 B0/L0 由 `T_REC` 经 sunpy 计算（与 FITS 头 CRLN_OBS 一致，已核对），
结果缓存到 `out/geom_d2.npz`，避免重复计算 3040×32 个时刻。
"""
import json
import os

import numpy as np

import config


# ------------------------------------------------------------------ 时间 → 角度
def _trec_to_time(trec):
    """'2013.01.01_00:00:00.000_TAI' → astropy Time（TAI 标度）。"""
    from astropy.time import Time
    s = str(trec)
    scale = "tai" if s.endswith("_TAI") else "utc"
    s = s.replace("_TAI", "").replace("_UTC", "")
    date_part, time_part = s.split("_", 1)
    return Time(date_part.replace(".", "-") + "T" + time_part.split(".")[0],
                scale=scale)


def geom_from_trec(trecs, cache_path=None):
    """
    T_REC 列表 → (B0, L0) 度数组。带 npz 缓存。
    """
    from sunpy.coordinates import sun

    cache_path = cache_path or config.D2_GEOM_CACHE
    known = {}
    if os.path.exists(cache_path):
        d = np.load(cache_path, allow_pickle=False)
        for t, b, l in zip(d["trec"], d["B0"], d["L0"]):
            known[str(t)] = (float(b), float(l))

    need = sorted({str(t) for t in trecs} - set(known))
    if need:
        from astropy.time import Time
        times = Time([_trec_to_time(t) for t in need])
        b0 = np.atleast_1d(sun.B0(times).deg)
        l0 = np.atleast_1d(sun.L0(times).deg)
        for t, b, l in zip(need, b0, l0):
            known[t] = (float(b), float(l))
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        keys = np.array(sorted(known), dtype="U40")
        np.savez_compressed(
            cache_path, trec=keys,
            B0=np.array([known[k][0] for k in keys]),
            L0=np.array([known[k][1] for k in keys]))

    out = [known[str(t)] for t in trecs]
    return (np.array([o[0] for o in out], float),
            np.array([o[1] for o in out], float))


# ------------------------------------------------------------------ d1
def _load_d1(prof, splits, limit):
    out = []
    with open(prof["index"], encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            w = json.loads(line)
            if splits and w["split"] not in splits:
                continue
            ng = np.asarray(w.get("n_groups", []), float)
            ng = ng[np.isfinite(ng)]
            pos = ng[ng > 0]
            truth = dict(
                n_med_pos=float(np.median(pos)) if pos.size else 0.0,
                n_max=int(ng.max()) if ng.size else 0,
                frac_spot=float(pos.size / ng.size) if ng.size else 0.0,
            )
            at = [v for v in w["a_total"] if v is not None]
            out.append(dict(
                sample_id=w["sample_id"], split=w["split"],
                date=w["end_T_REC"][:10],
                y=prof["deficit_sign"] * np.asarray(w["dF_rel"], float),
                B0=np.asarray(w["B0"], float),
                L0=np.asarray(w["L0"], float),
                truth=truth,
                meta=dict(segment=None,
                          clean1=bool(w.get("clean1", False)),
                          n_groups_max=int(w.get("n_groups_max", 0)),
                          dom_share_med=w.get("dom_share_med"),
                          a_total_med=float(np.median(at)) if at else 0.0),
            ))
            if limit and len(out) >= limit:
                return out
    return out


# ------------------------------------------------------------------ d2
def _load_d2(prof, splits, limit):
    rows = []
    with open(prof["index"], encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            if splits and d["split"] not in splits:
                continue
            rows.append(d)
    if not rows:
        return []

    trecs = [t for d in rows for t in d["flux_T_REC"]]
    b0_all, l0_all = geom_from_trec(trecs)

    tw = _load_d2_window_truth() if prof.get("has_truth") else {}
    df = _load_d2_dflux() if prof.get("flux_source") == "df_rel" else {}

    out, k = [], 0
    for d in rows:
        T = len(d["flux_window"])
        tr = tw.get(d["sample_id"])
        if prof.get("has_truth") and tr is None:
            raise KeyError(
                f"d2 真值缺失：sample_id={d['sample_id']}。"
                f"请先跑 spot_count/build_d2_truth.py 与 build_d2_windows.py")
        if prof.get("flux_source") == "df_rel":
            got = df.get(d["sample_id"])
            if got is None or not got[1]:
                k += T
                continue                       # 基线未定义 → 该窗不可用，跳过
            y_raw = np.asarray(got[0], float)
        else:
            y_raw = np.asarray(d["flux_window"], float)
        out.append(dict(
            sample_id=d["sample_id"], split=d["split"],
            date=str(d["target_T_REC"])[:10],
            y=prof["deficit_sign"] * y_raw,
            B0=b0_all[k:k + T], L0=l0_all[k:k + T],
            truth=tr,
            meta=dict(segment=d.get("segment_id"),
                      clean1=None,
                      n_groups_max=None if tr is None else tr["n_max"],
                      dom_share_med=None,
                      a_total_med=None if tr is None else tr["area_max_msh"]),
        ))
        k += T
        if limit and len(out) >= limit:
            break
    return out


# ------------------------------------------------------------------ d2 真值
_D2_TRUTH_CACHE = None


def _load_d2_window_truth():
    """
    读 `spot_count/d2_truth/d2_windows.csv`（由 build_d2_truth.py +
    build_d2_windows.py 用 `recognition` 现算），返回 {sample_id: truth}。

    truth 字段与 d1 对齐（`n_max` / `n_med_pos` / `frac_spot`），额外给
    `n_peak`（= n_max，窗内最多群数）、`area_max_msh`、`seg`、`win_end`。
    """
    global _D2_TRUTH_CACHE
    if _D2_TRUTH_CACHE is not None:
        return _D2_TRUTH_CACHE
    import pandas as pd
    p = os.path.join(config.OUT, "..", "d2_truth", "d2_windows.csv")
    p = os.path.abspath(p)
    if not os.path.exists(p):
        raise FileNotFoundError(
            f"找不到 d2 真值表 {p}\n"
            f"请先跑：python spot_count/build_d2_truth.py  →  build_d2_windows.py")
    df = pd.read_csv(p, encoding="utf-8-sig")
    out = {}
    for r in df.itertuples(index=False):
        # n_max 用 **活动最强帧的群数**（n_at_area_max）——这是 d1 报告里
        # `n_at_peak` 的严格同义量（d1 用 a_total 最大帧近似），只有用它才能
        # 与既有 d1 结果横向比较。
        # ⚠️ 不用 d2 的 target_T_REC（窗末帧）：极小期窗末常常正好无黑子
        #    （03_data 含黑子率仅 21.2%），与"重建目标帧"的语义并不对等。
        #    target 口径另存为 `n_at_target` 供图像重建任务直接取用。
        nam = (r.n_at_area_max if getattr(r, "n_at_area_max", np.nan) is not None
               and np.isfinite(getattr(r, "n_at_area_max", np.nan))
               else r.n_peak)
        out[str(r.sample_id)] = dict(
            n_max=int(nam),
            n_at_area_max=int(nam),
            n_at_target=(int(r.n_at_target) if np.isfinite(r.n_at_target) else None),
            n_peak=int(r.n_peak) if np.isfinite(r.n_peak) else 0,
            n_med_pos=float(r.n_groups_med),
            frac_spot=float(r.n_frames_with_spot / max(1, r.n_valid)),
            area_max_msh=float(r.area_max_msh) if np.isfinite(r.area_max_msh) else 0.0,
            seg=str(r.segment_id),
            win_start=str(r.win_start), win_end=str(r.win_end),
            target_date=str(r.target_date),
            has_spot=bool(r.has_spot),
            target_has_spot=bool(r.target_has_spot),
        )
    _D2_TRUTH_CACHE = out
    return out


# ------------------------------------------------------------------ d2 dF_rel
_D2_DFLUX_CACHE = None


def _load_d2_dflux():
    """
    读 `spot_count/d2_truth/d2_dflux.npz`（物理标定的 dF_rel，
    见 build_d2_dflux.py）。返回 {sample_id: (dF_rel[n,32], ok: bool)}。

    `ok=False` 表示窗内有帧的活动周基线 F_bg 未定义（边缘帧不足），
    这类窗必须**剔除**而不是补零 —— 补零会伪造出「无亏损」的假信号。
    """
    global _D2_DFLUX_CACHE
    if _D2_DFLUX_CACHE is not None:
        return _D2_DFLUX_CACHE
    p = os.path.abspath(os.path.join(config.OUT, "..", "d2_truth", "d2_dflux.npz"))
    if not os.path.exists(p):
        raise FileNotFoundError(
            f"找不到 {p}\n请先跑：python spot_count/build_d2_dflux.py")
    z = np.load(p, allow_pickle=True)
    _D2_DFLUX_CACHE = {str(i): (np.asarray(v, float), bool(o))
                       for i, v, o in zip(z["sample_id"], z["dF_rel"], z["ok"])}
    return _D2_DFLUX_CACHE


# ------------------------------------------------------------------ 统一入口
def load(prof, splits=None, limit=0):
    """
    读样本。splits: None=全部，或 ('train',)/('train','validate')。
    """
    splits = tuple(splits) if splits else None
    if prof["kind"] == "windows_jsonl":
        return _load_d1(prof, splits, limit)
    if prof["kind"] == "d2_index":
        return _load_d2(prof, splits, limit)
    raise ValueError(f"未知 kind: {prof['kind']}")
