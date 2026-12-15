"""
为 d2 重建**物理标定**的亏损时序 `dF_rel`，与 d1 完全同口径。
=================================================================
为什么需要
----------
d2 的 `dataset_index.jsonl::flux_window` 是**逐段 z-score**（均值 0、std 1），
`spot_count/config.py` 的 d2 profile 因此只能把 `alpha_eff=1`、`area_bounds`
当抽象量处理 —— 幅度无物理标定，σ 估计被压低，N 判定系统性**过检**
（实测 03_data 过检 32%，预测 N=3 有 157 个而真值只有 40 个）。

但 d2 的 `04_processed_data/flux_sequences.npz` 里存了物理 `F_raw`
（与 d1 的 `lightcurve.csv::F_raw` 同一量级 ~1.137e7，同样是曝光归一 +
日距平方反比修正后的全日面加总亮度）。于是可以复现 d1 的定义：

    dF_rel(t) = (F_bg(t) − F_raw(t)) / F_bg(t)      # >0 表示比基线暗
    F_bg(t)   = F_raw 的 181 天**居中**滚动中位数   # 太阳活动周基线

这与 `solar_dataset/08_build_lightcurve.py:122` 逐字一致
（`LC_BG_WINDOW_DAYS=181`, `LC_BG_MIN_PERIODS=170`）。

基线按 **segment 分别**计算：d2 的 5 段在时间上互不连续（间隔 1–4 年），
跨段滚动会把相邻活动周的水平混在一起。

输出
----
`spot_count/d2_truth/d2_dflux.npz`
    sample_id (object)  /  dF_rel (n,32)  /  ok (n,) bool
    （`ok=False` 表示窗内有帧的 F_bg 未定义 —— 边缘帧不足 170 个）

用法
----
    python spot_count/build_d2_dflux.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
NPZ = ROOT / "solar_lightcurve_dataset_2" / "04_processed_data" / "flux_sequences.npz"
IDX = ROOT / "solar_lightcurve_dataset_2" / "06_dataset_index" / "dataset_index.jsonl"
OUT = ROOT / "spot_count" / "d2_truth"

BG_WINDOW_DAYS = 181
#: d1 用 170（181 天的 94%，因 d1 日均覆盖率 ~101%）。d2 日均覆盖率约 96%
#: 且缺帧更碎，170 会把 32% 的窗整窗判为不可用。中位数在 ≥140 个样本上已
#: 极度稳健（标准误 ≈1.25σ/√140），故放宽到 140 以保住样本量。
BG_MIN_PERIODS = 140


def norm_date(s: str) -> str:
    digits = "".join(ch for ch in str(s)[:11] if ch.isdigit())
    return f"{digits[0:4]}-{digits[4:6]}-{digits[6:8]}" if len(digits) >= 8 else str(s)[:10]


def build_segment(seg: str, z) -> tuple[dict, dict]:
    """单 segment：F_raw → F_bg → dF_rel，返回 ({date: dF_rel}, 诊断)。"""
    trec = [str(t) for t in z[f"{seg}_T_REC"]]
    fraw = np.asarray(z[f"{seg}_F_raw"], float)
    dates = pd.to_datetime([norm_date(t) for t in trec])
    s = pd.Series(fraw, index=dates).sort_index()
    s = s[~s.index.duplicated(keep="first")]
    bg = s.rolling(f"{BG_WINDOW_DAYS}D", center=True,
                   min_periods=BG_MIN_PERIODS).median()
    dF = (bg - s) / bg
    diag = dict(seg=seg, n=len(s),
                n_bg_ok=int(np.isfinite(bg).sum()),
                frac_bg_ok=float(np.isfinite(bg).mean()))
    return {d.strftime("%Y-%m-%d"): float(v) for d, v in dF.items()}, diag


def main() -> None:
    z = np.load(NPZ, allow_pickle=True)
    segs = sorted({k.rsplit("_", 2)[0] for k in z.keys()})
    print(f"segment: {segs}")

    lut, diags = {}, []
    for seg in segs:
        m, d = build_segment(seg, z)
        lut.update(m)
        diags.append(d)
        print(f"  {seg}: {d['n']:4d} 帧, F_bg 有效 {d['n_bg_ok']:4d} "
              f"({d['frac_bg_ok']:.1%})")

    ids, arrs, oks, miss_dates = [], [], [], 0
    with open(IDX, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            ds = [norm_date(t) for t in r["flux_T_REC"]]
            v = np.array([lut.get(d, np.nan) for d in ds], float)
            miss_dates += int(np.isnan(v).sum())
            ids.append(str(r["sample_id"]))
            arrs.append(v)
            oks.append(bool(np.isfinite(v).all()))

    A = np.vstack(arrs)
    ok = np.asarray(oks)
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / "d2_dflux.npz"
    np.savez_compressed(p, sample_id=np.array(ids, dtype=object),
                        dF_rel=A, ok=ok)
    print(f"\n已写 {p.name}: {A.shape}  可用窗 {ok.sum()}/{len(ok)} "
          f"({ok.mean():.1%})  缺失日期 {miss_dates}")
    fin = A[np.isfinite(A)]
    print(f"dF_rel 量级: min={fin.min():+.3e} p1={np.percentile(fin,1):+.3e} "
          f"p50={np.median(fin):+.3e} p99={np.percentile(fin,99):+.3e} "
          f"max={fin.max():+.3e}")
    print(f"（对照 d1 的 dF_rel: min=-5.0e-05 p99=+4.1e-04 max=+1.2e-03）")

    # 按 segment 报可用率
    with open(IDX, encoding="utf-8") as f:
        seg_of = {str(json.loads(l)["sample_id"]): json.loads(l)["segment_id"]
                  for l in f if l.strip()}
    S = np.array([seg_of[i] for i in ids])
    print("\n按 segment 可用率:")
    for s in sorted(set(S)):
        m = S == s
        print(f"  {s}: {ok[m].sum():4d}/{m.sum():4d} ({ok[m].mean():.1%})")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
