"""
半影面积诊断：从 Sora 帧清单里抽 N 帧，用 recognition 在 4096 原始像素上分割，
输出三张诊断图 + 面积明细 CSV。

为什么要用 4096 原始帧而不是 Sora 的 480×480 PNG：
    Sora 的 360p PNG 由 norm_figure.py 生成，映射为
        uint8 = clip((I_norm - (m - 3σ)) / (6σ) * 255, 0, 255),  m=1, σ=3.51e-4
    即 ΔI/I0 < -0.105% 的一切都被压成 0，与日面外背景（同为 0）无法区分。
    黑子的物理阈值是 -15%/-40%，远在 0 之外 —— 用 PNG 测面积会高估约 14 倍，
    且面积只反映 "-0.1% 等值线"，与真实黑子面积不成比例。

用法：
    python _penumbra_diag.py                 # 默认 20 帧
    python _penumbra_diag.py --n 40          # 改样本数
"""
import argparse
import gc
import json
import os
import re
import sys
import warnings

warnings.filterwarnings("ignore")
PROJ = r"F:/project_2026"
if PROJ not in sys.path:
    sys.path.insert(0, PROJ)

import numpy as np
import pandas as pd
from astropy.io import fits

from recognition import config, coordinate, sunspot_detect, sunspot_group

RAW_ROOT = r"f:\DATA\2020.1.1(5a)@12h"          # 4096 原始帧（含 00:00 与 12:00）
SORA_PNG = os.path.join(PROJ, "sunspot_Sora", "sunspot-with-sora-reproduce",
                        "dataset_report_v2", "training", "figure", "360p", "L16-S8")
SPOT_PARAMS = os.path.join(PROJ, "sunspot_Sora", "spot_params", "spot_params_sora.csv")
OUT_DIR = os.path.join(PROJ, "recognition", "data_validation")

TS_RE = re.compile(r"(\d{8})_(\d{6})")


def index_raw_frames(root=RAW_ROOT):
    """{YYYYMMDD_HHMMSS: fits 路径}，按时刻去重（优先 00:00 档）。"""
    out = {}
    for f in glob_fits(root):
        m = TS_RE.search(os.path.basename(f))
        if m:
            out.setdefault(m.group(1) + "_" + m.group(2), f)
    return out


def glob_fits(root):
    for dirpath, _dirnames, filenames in os.walk(root):
        for fn in filenames:
            if fn.lower().endswith(".fits"):
                yield os.path.join(dirpath, fn)


def sora_timestamps():
    """Sora 数据集里出现过的唯一时刻（用于保证样本与 Sora 帧 1:1 对应）。"""
    ts = set()
    if not os.path.isdir(SORA_PNG):
        return ts
    for win in sorted(os.listdir(SORA_PNG)):
        wdir = os.path.join(SORA_PNG, win)
        if not os.path.isdir(wdir):
            continue
        for fn in os.listdir(wdir):
            m = TS_RE.search(fn)
            if m:
                ts.add(m.group(1) + "_" + m.group(2))
    return ts


def pick_samples(n, raw_index, cfg):
    """按黑子总面积从大到小等间隔抽 n 帧，覆盖不同面积量级。"""
    want = sora_timestamps()
    sp = pd.read_csv(SPOT_PARAMS)
    sp = sp[sp["has_spot"] == 1].copy()
    sp["ts"] = (sp["timestamp"].astype(str)
                .str.replace(r"[-:T]", "", regex=True).str[:15])
    sp = sp[sp["ts"].isin(raw_index)]
    if want:
        sp = sp[sp["ts"].isin(want)]
    sp = sp.sort_values("A_spot_msh", ascending=False)
    # 只在面积最大的 400 帧里取样，避免大量无黑子帧
    pool = sp.head(max(n * 20, 400))
    if len(pool) == 0:
        raise SystemExit("没有可用于抽样的帧（检查 RAW_ROOT / Sora 时刻交集）")
    idx = np.linspace(0, len(pool) - 1, min(n, len(pool))).astype(int)
    return pool.iloc[idx].reset_index(drop=True)


def analyse(samples, raw_index, cfg, out_dir):
    """逐帧分割，收集群面积与暗区光度池。"""
    rows, pool = [], []
    crops = []
    for i, r in samples.iterrows():
        ts = r["ts"]
        with fits.open(raw_index[ts]) as h:
            hdr = h[1].header.copy()
            data = np.asarray(h[1].data, dtype=np.float32)
        seg = sunspot_detect.detect(hdr, data, cfg)
        recs, glab, ng = sunspot_group.analyze(hdr, data, seg, cfg)
        rel = seg["rel"]

        for rec in recs:
            rows.append({
                "sample": i, "ts": ts, "group_id": rec["group_id"],
                "n_comp": rec["n_components"],
                "umb": rec["area_umbra_msh"], "pen": rec["area_penumbra_msh"],
                "spot": rec["area_spot_msh"],
                "lon": rec["lon"], "lat": rec["lat"],
            })

        on = seg["on_disk"]
        m = on & np.isfinite(rel) & (rel < -0.02)
        if m.any():
            pool.append(rel[m][::5].astype(np.float32))

        if recs:
            best = max(recs, key=lambda z: z["area_spot_msh"])
            cx, cy = int(round(best["x_pix"])), int(round(best["y_pix"]))
            H = 300
            y0, y1 = max(0, cy - H), min(data.shape[0], cy + H)
            x0, x1 = max(0, cx - H), min(data.shape[1], cx + H)
            crops.append({
                "ts": ts,
                "rel": rel[y0:y1, x0:x1].copy(),
                "umb": seg["umbra"][y0:y1, x0:x1].astype(np.uint8),
                "pen": seg["penumbra"][y0:y1, x0:x1].astype(np.uint8),
                "umb_msh": best["area_umbra_msh"],
                "pen_msh": best["area_penumbra_msh"],
            })
        print("[%2d/%2d] %s  groups=%2d  comps=%3d  spot=%.0f MSH"
              % (i + 1, len(samples), ts, ng, seg["n_spot_components"],
                 sum(z["area_spot_msh"] for z in recs) if recs else 0.0),
              flush=True)
        del data, seg, rel, glab
        gc.collect()

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "penumbra_diag_groups.csv"), index=False)
    v = np.concatenate(pool) if pool else np.zeros(0, dtype=np.float32)
    return df, v, crops


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    args = ap.parse_args()

    cfg = config.DetectionConfig()
    print("阈值 UMBRA_DELTA=%.2f  PENUMBRA_DELTA=%.2f" % (
        cfg.UMBRA_DELTA, cfg.PENUMBRA_DELTA), flush=True)

    raw_index = index_raw_frames()
    print("4096 原始帧: %d" % len(raw_index), flush=True)
    samples = pick_samples(args.n, raw_index, cfg)
    print("抽样 %d 帧，A_spot_msh %.0f ~ %.0f" % (
        len(samples), samples["A_spot_msh"].min(), samples["A_spot_msh"].max()),
        flush=True)

    df, pool, crops = analyse(samples, raw_index, cfg, OUT_DIR)
    print("群数 %d，暗区像素样本 %d" % (len(df), len(pool)), flush=True)

    _plot_grid(crops, cfg)
    _plot_stats(df, pool, cfg)
    _plot_thresholds(cfg)
    print("完成", flush=True)


# --- 绘图在 _penumbra_diag_plot.py 中实现（本文件结尾导入） ----------------
from _penumbra_diag_plot import _plot_grid, _plot_stats, _plot_thresholds  # noqa: E402


if __name__ == "__main__":
    main()
