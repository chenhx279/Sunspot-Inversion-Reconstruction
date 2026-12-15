# -*- coding: utf-8 -*-
"""
data_lc.py —— 读光变曲线窗口
=============================
从 `processed/08_lightcurve/windows.jsonl` 读 56 帧窗口，给训练/评估用。

⚠️ 各字段含义与口径见 `08_build_lightcurve.py`：
    dF_rel 观测（唯一输入）；B0/L0 几何角（正演必需）；
    dom_* 主导群真值（仅用于评估与相位锚，**不进入损失**）。
"""
import json
import numpy as np

import config_lc as C


def load_windows(only_clean_n1=True, splits=(C.SPLIT_TRAIN, C.SPLIT_VALID)):
    """
    读窗口列表。

    only_clean_n1 : 只保留 N=1 干净窗（dom_share_med ≥ 0.8）
    """
    out = []
    with open(C.WINDOWS, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            w = json.loads(line)
            if w["split"] not in splits:
                continue
            if only_clean_n1 and not w.get("clean1", False):
                continue
            out.append(w)
    return out


def to_arrays(w):
    """窗口 dict → numpy 数组（训练时再转张量）。"""
    dF = np.asarray(w["dF_rel"], dtype=np.float32)
    B0 = np.asarray(w["B0"], dtype=np.float32)
    L0 = np.asarray(w["L0"], dtype=np.float32)
    t = np.arange(len(dF), dtype=np.float32)          # 逐日等距（天）
    truth = dict(
        lon=np.asarray(w["dom_lon"], dtype=np.float32),
        lat=np.asarray(w["dom_lat"], dtype=np.float32),
        au=np.asarray(w["dom_au"], dtype=np.float32),
        ap=np.asarray(w["dom_ap"], dtype=np.float32),
        has=np.asarray(w["dom_has"], dtype=bool),
        a_total=np.asarray(w["a_total"], dtype=np.float32),
        # 主导群占全群面积比：位置/本影比监督的置信权重。
        # ⚠️ a_total=0 的帧为 NaN（08_build_lightcurve 用 a_total.replace(0,np.nan)），
        #    消费方需自行 nan_to_num。
        share=np.asarray(w["dom_share"], dtype=np.float32),
    )
    return dict(sample_id=w["sample_id"], split=w["split"], date=w["end_T_REC"][:10],
                t=t, dF=dF, B0=B0, L0=L0, truth=truth, n_groups_max=w["n_groups_max"])


def phase_anchor(w):
    """
    窗口相位锚点 φ0：用第一个含黑子帧的真值共转经度。
    ⚠️ **仅作为经度相位锚**（避免 2L0 锯齿），不作为监督；若目标帧无真值则用 0。
    """
    from geometry_lc import carrington
    lon = np.asarray(w["dom_lon"], dtype=np.float64)
    L0 = np.asarray(w["L0"], dtype=np.float64)
    has = np.asarray(w["dom_has"], dtype=bool)
    ok = has & np.isfinite(lon)
    if not ok.any():
        return 0.0
    return float(np.nanmedian(carrington(lon[ok], L0[ok])))
