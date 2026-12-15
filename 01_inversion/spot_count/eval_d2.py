"""
在 **d2 + recognition 现算真值**上评估 N 判定，重点看低峰期。

为什么需要这个脚本
------------------
此前 d1 的评估有一个结构性缺陷：d1 的训练集（2017–2018，活动期）与测试集
（2020，极小期）的活动水平反向，任何从训练集学到的先验都会在测试集上
**反向**（已三次复现：N 判定、Φ/base_ord、N_PENALTY）。d1 全库只有
2017-01..2020-10，无法修。

d2 补上了 2013 / 2016–2018 / **2019–2021** / 2022–2024 / 2025–2026 五个相位，
且现在有 recognition 现算的真值。本脚本按 segment（= 活动周相位）分层评估，
让「低峰期准确率」成为一个**可测量**的量，而不是只能靠 d1 的 24 个窗猜。

用法
----
    python spot_count/eval_d2.py                    # 全部 3040 窗
    python spot_count/eval_d2.py --split both       # 含 d2 自带 validate
    python spot_count/eval_d2.py --low-only         # 只看低峰期可用窗
"""
from __future__ import annotations

import argparse
import os
import sys
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

warnings.filterwarnings("ignore")

import config                                    # noqa: E402
from api import estimate_n as _estimate_n         # noqa: E402
from api import activity_amp as api_activity_amp  # noqa: E402
from api import n_max_for as api_n_max_for        # noqa: E402
import data                                       # noqa: E402

estimate_n = _estimate_n

#: 低峰期定义：2019–2021（太阳活动周 24/25 极小期，d2 的 03_data）
LOW_SEG = "03_data"

#: 活动自适应分档（唯一定义在 config.ACT_BANDS，此处仅别名）
ACT_BANDS = config.ACT_BANDS
activity_amp = api_activity_amp
n_max_for = api_n_max_for


def _summ(name, pred, true, n_max_cap=None):
    pred = np.asarray(pred, int)
    true = np.asarray(true, int)
    if true.size == 0:
        return dict(name=name, n=0)
    out = dict(
        name=name, n=int(true.size),
        acc=float((pred == true).mean()),
        mae=float(np.abs(pred - true).mean()),
        over=float((pred > true).mean()),
        under=float((pred < true).mean()),
        exact1=float(((true == 1) & (pred == 1)).sum() / max(1, (true == 1).sum())),
        n_true1=int((true == 1).sum()),
        has_spot=float(((pred > 0) == (true > 0)).mean()),
    )
    if n_max_cap is not None:
        # 把真值截断到 N_MAX 后比较。⚠️ 这是**退化指标**：峰年真值 n=7、
        # 预测 3，截断后也算"对"。它只能说明"N_MAX 是瓶颈"，不说明模型准。
        # 真正可报的准确率只看 `identifiable=True` 的窗（见 config.ACT_BANDS）。
        capped = np.minimum(true, n_max_cap)
        out.update(acc_trunc=float((pred == capped).mean()),
                   n_over_cap=int((true > n_max_cap).sum()))
    return out


def _fmt(s, cap=None):
    if not s.get("n"):
        return f"  {s['name']:<26s} n=0"
    txt = (f"  {s['name']:<26s} n={s['n']:4d}  acc={s['acc']:6.1%}  "
           f"MAE={s['mae']:.2f}  过检={s['over']:5.1%} 漏检={s['under']:5.1%}  "
           f"要/不要={s['has_spot']:6.1%}  N=1召回={s['exact1']:6.1%}"
           f"(n1={s['n_true1']})")
    if cap is not None:
        txt += (f"  | 截断acc={s['acc_trunc']:6.1%}"
                f"(真值>N_MAX 的 {s['n_over_cap']} 窗，退化指标)")
    return txt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train", choices=["train", "validate", "both"])
    ap.add_argument("--profile", default="d2", choices=["d2", "d2p"],
                    help="d2=逐段 z-score（原口径）；d2p=物理标定 dF_rel")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seg", nargs="*", default=None,
                    help="只跑指定 segment（如 03_data），加速调试")
    ap.add_argument("--fixed-n-max", action="store_true",
                    help="强制用 config.N_MAX（默认按 profile 的活动自适应档位）")
    ap.add_argument("--n-penalty", type=float, default=None,
                    help="覆盖 config.N_PENALTY（每多一个源的额外罚）")
    ap.add_argument("--low-only", action="store_true",
                    help="只统计低峰期(03_data)且真值含黑子的窗")
    ap.add_argument("--save-pred", default=None,
                    help="把逐窗预测写到 JSON（供 plot_d2_results.py 出图）")
    ap.add_argument("--tag", default="",
                    help="写进 --save-pred 的配置标签（如 'd2p/adapt/lam0'）")
    a = ap.parse_args()

    prof = config.profile(a.profile)
    if a.n_penalty is not None:
        config.N_PENALTY = float(a.n_penalty)
    n_max_cap = int(config.N_MAX if a.fixed_n_max
                    else (prof.get("n_max") or max(nm for _hi, nm in config.ACT_BANDS)))
    splits = ("train", "validate") if a.split == "both" else (a.split,)
    recs = data.load(prof, splits=splits, limit=0)
    if a.seg:
        recs = [r for r in recs if r["truth"]["seg"] in set(a.seg)]
    if a.limit:
        recs = recs[:a.limit]
    print(f"profile={a.profile}（真值来自 recognition）  样本 {len(recs)}  "
          f"窗长 {len(recs[0]['y'])}  split={a.split}  "
          f"N_MAX={'固定'+str(n_max_cap) if a.fixed_n_max else '活动自适应'}  "
          f"N_PENALTY={config.PROFILE_PENALTY.get(a.profile, config.N_PENALTY) if a.n_penalty is None else a.n_penalty}")

    pred, true, segs, has_spot, dates, nmax_used, ident = [], [], [], [], [], [], []
    amps, sids = [], []
    for i, r in enumerate(recs, 1):
        ne = estimate_n(r["y"], r["B0"], r["L0"], profile=a.profile,
                        n_max=config.N_MAX if a.fixed_n_max else None,
                        n_penalty=a.n_penalty)
        pred.append(ne.n_hat)
        nmax_used.append(ne.extra["n_max_used"])
        ident.append(ne.extra["identifiable"])
        amps.append(ne.extra["amp"])
        sids.append(r["sample_id"])
        true.append(r["truth"]["n_max"])
        segs.append(r["truth"]["seg"])
        has_spot.append(r["truth"]["has_spot"])
        dates.append(r["truth"]["win_end"])
        if i % 250 == 0 or i == len(recs):
            print(f"   {i}/{len(recs)}", flush=True)

    pred = np.asarray(pred, int)
    true = np.asarray(true, int)
    segs = np.asarray(segs)
    has_spot = np.asarray(has_spot)
    dates = np.asarray(dates)

    if a.save_pred:
        import json as _json
        os.makedirs(os.path.dirname(os.path.abspath(a.save_pred)), exist_ok=True)
        payload = dict(
            tag=a.tag or a.profile,
            profile=a.profile,
            n_penalty=(a.n_penalty if a.n_penalty is not None
                       else config.PROFILE_PENALTY.get(a.profile, config.N_PENALTY)),
            adaptive=(not a.fixed_n_max),
            rows=[dict(sample_id=str(s), seg=str(sg), date=str(dt),
                       amp=float(am), n_true=int(tv), n_pred=int(pd),
                       n_max_used=int(nm), identifiable=bool(idf),
                       has_spot=bool(hs))
                  for s, sg, dt, am, tv, pd, nm, idf, hs in zip(
                      sids, segs, dates, amps, true, pred, nmax_used,
                      ident, has_spot)],
        )
        with open(a.save_pred, "w", encoding="utf-8") as fh:
            _json.dump(payload, fh, ensure_ascii=False, indent=1)
        print(f"已写逐窗预测 → {a.save_pred}  ({len(payload['rows'])} 行)")

    keep = np.ones(len(pred), bool)
    if a.low_only:
        keep = (segs == LOW_SEG) & has_spot

    print("\n" + "=" * 96)
    print("总分（真值 = 活动最强帧的群数，即 d1 报告里的 n_at_peak）")
    print(_fmt(_summ("全部", pred[keep], true[keep], n_max_cap), cap=n_max_cap))

    print("\n按活动周相位（d2 segment）")
    for s in sorted(set(segs[keep])):
        m = keep & (segs == s)
        lab = f"{s} (众数={np.bincount(true[m]).argmax()})"
        print(_fmt(_summ(lab, pred[m], true[m], n_max_cap), cap=n_max_cap))

    print("\n低峰期分层（03_data = 2019–2021 极小期）")
    low = keep & (segs == LOW_SEG)
    print(_fmt(_summ("03_data 全部", pred[low], true[low], n_max_cap), cap=n_max_cap))
    print(_fmt(_summ("03_data 含黑子", pred[low & has_spot], true[low & has_spot],
                     n_max_cap), cap=n_max_cap))
    print(_fmt(_summ("03_data 无黑子", pred[low & ~has_spot], true[low & ~has_spot],
                     n_max_cap), cap=n_max_cap))
    e19 = low & (dates < "2020-01-01")
    print(_fmt(_summ("03_data 2019(早于d1测试)", pred[e19], true[e19], n_max_cap),
               cap=n_max_cap))
    print(_fmt(_summ("03_data 2020+", pred[low & ~(dates < '2020-01-01')],
                     true[low & ~(dates < '2020-01-01')], n_max_cap), cap=n_max_cap))

    print("\n真值分布 vs 预测分布（全部）")
    print("  真值 n_at_area_max:", dict(zip(*np.unique(true[keep], return_counts=True))))
    print("  预测 N_hat        :", dict(zip(*np.unique(pred[keep], return_counts=True))))
    if a.fixed_n_max:
        print("  强制 N_MAX:", n_max_cap)
    else:
        nm = np.asarray(nmax_used)[keep]
        print("  自适应 N_MAX:", dict(zip(*np.unique(nm, return_counts=True))))
    ida = np.asarray(ident)[keep]
    print(f"\n{'─'*96}")
    print("★ 分层结论（唯一可对外报告的口径）")
    print(f"{'─'*96}")
    ok = keep & ida
    no = keep & ~ida
    print(_fmt(_summ("可辨识窗 (amp≤2.5e-4)", pred[ok], true[ok]), cap=None))
    print("     → N 可作为准确值报告")
    print(_fmt(_summ("不可辨识窗 (amp>2.5e-4)", pred[no], true[no]), cap=None))
    print("     → 峰年期，32 帧内多源不可分离；只能报「有/无黑子」与下界")
    if ok.any():
        low_ok = ok & (segs == LOW_SEG)
        if low_ok.any():
            print(_fmt(_summ("  其中 03_data 低峰期", pred[low_ok], true[low_ok]), cap=None))
    print(f"{'─'*96}")
    print("英文字段说明: acc=精确命中率 has_spot=「要不要画黑子」 over/under=过检/漏检"
          " exact1=真值N=1时的召回")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
