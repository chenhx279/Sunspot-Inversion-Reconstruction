# -*- coding: utf-8 -*-
"""
bayes_n.py —— 用后验最优决策替代 argmin(χ²+penalty)
==================================================
`select_n.py` 的结论很难看但很重要：

    train 上选出的最佳模型在 test 上 48.0%，
    而「恒判 N=2」这个常数的天真基线是 68.1%。

原因不是模型没法拟合，而是**决策规则错了**：
数据自带真值里 190/279 = 68.1% 的窗 n_groups_max 就是 2。
要让「分类准确率」最优，正确做法不是 argmin BIC/AIC，而是

    N̂ = argmax_N  P(N | data)  =  argmax_N  P(data | N) · P(N)

取 -2ln 后：

    N̂ = argmin_N [ χ²_N − 2·ln P(N) ]

即把**类别先验**加进准则。BIC 里的 k·lnT 只是对「参数更多」的粗罚，
与真实类别分布无关，所以它会系统性地低估多数类 2。

先验必须来自 train split（不碰测试集）。

本脚本对比：
  · 纯 χ²（无罚）
  · AIC / BIC
  · AIC/BIC + train 先验
  · 纯先验（等价于「恒判众数」，作为基线）
并给出后验最优决策在 test 上的成绩，与 68.1% 基线对照。

用法：
    python spot_count/bayes_n.py
"""
import argparse
import collections
import json
import math
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_ROOT, "solar_dataset", "pinn_lc"))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import config              # noqa: E402
import count as counter    # noqa: E402
import phi as phi_mod      # noqa: E402

NMAX = 3
SIGMA_HAT = 1.05e-5
CACHE = os.path.join(_HERE, "_select_cache.json")   # select_n.py 的缓存


def load_rows(bo):
    """
    复用 select_n.py 的缓存（train + validate）。

    ⚠️ JSON 对象的键一定是字符串，反序列化后 chi2 是 {'0': .., '1': ..}。
       若不转回 int，`chi2.get(n)` 用整数查会全部返回 None，
       于是每个窗都退化成返回 min_n（实测：所有窗都输出 N=1，acc 16.1%）。
    """
    allc = json.load(open(CACHE, encoding="utf-8"))

    def _fix(rows):
        for r in rows:
            r["chi2"] = {int(k): float(v) for k, v in r["chi2"].items()}
        return rows

    return (_fix(allc[f"train_bo{bo}"]["rows"]),
            _fix(allc[f"validate_bo{bo}"]["rows"]))


def prior_from(rows, key="n_max", min_n=1):
    """
    经验先验 P(N)：train 上的类别频率。
    min_n>0 时把 N<min_n 的概率并到 min_n（d1 中 N=0 从不作为真值出现，
    但模型仍可能输出 0，故给 0 一个极小概率）。
    """
    t = np.array([r[key] for r in rows])
    cnt = collections.Counter(np.maximum(t, min_n).tolist())
    tot = sum(cnt.values())
    p = {int(k): v / tot for k, v in cnt.items()}
    for k in range(min_n, NMAX + 1):
        p.setdefault(k, 1e-9)
    if min_n > 0:
        p[0] = 1e-9
    return p


def decide(rows, rule, prior=None, min_n=1, prior_w=1.0):
    """rule: chi2 / aic / bic；prior: {N: P(N)}，prior_w 控制先验强度。"""
    cand = tuple(range(min_n, NMAX + 1))
    nh = []
    for r in rows:
        T = r["T"]
        vals = {}
        for n in cand:
            c2 = r["chi2"].get(n)
            if c2 is None:
                continue
            k = counter.n_params(n, r["bo"], r["ao"])
            if rule == "chi2":
                v = c2
            elif rule == "aic":
                v = c2 + 2.0 * k
            else:
                v = c2 + k * math.log(T)
            if prior is not None:
                v = v - 2.0 * prior_w * math.log(max(prior.get(n, 1e-9), 1e-12))
            vals[n] = v
        nh.append(min(vals, key=vals.get) if vals else min_n)
    return np.array(nh)


def report(name, rows, nh, key="n_max"):
    t = np.array([r[key] for r in rows])
    a = float(np.mean(t == nh))
    mae = float(np.mean(np.abs(t - nh)))
    d = dict(sorted(collections.Counter(nh.tolist()).items()))
    print(f"  {name:<38} acc {100*a:>5.1f}%   MAE {mae:>4.2f}   预测 {d}")
    return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bo", type=int, default=4,
                    help="base_ord（select_n.py 在 train 上选出 4）")
    a = ap.parse_args()

    if not os.path.exists(CACHE):
        print(f"缺少缓存 {CACHE}，请先跑 python spot_count/select_n.py")
        return
    tr, te = load_rows(a.bo)

    t_tr = np.array([r["n_max"] for r in tr])
    t_te = np.array([r["n_max"] for r in te])
    maj = int(collections.Counter(t_tr.tolist()).most_common(1)[0][0])
    print("=" * 96)
    print(f"base_ord={a.bo}   train {len(tr)} 窗 / test {len(te)} 窗")
    print(f"train 真值分布 {dict(sorted(collections.Counter(t_tr.tolist()).items()))}")
    print(f"test  真值分布 {dict(sorted(collections.Counter(t_te.tolist()).items()))}")
    print(f"train 众数 = {maj}；「恒判 {maj}」在 test 上 = "
          f"{100*np.mean(t_te==maj):.1f}%  ← 必须超过的基线")
    print("=" * 96)

    prior = prior_from(tr, "n_max", min_n=1)
    print(f"\ntrain 先验 P(N|n_groups_max)："
          f"{ {k: round(v,4) for k,v in sorted(prior.items())} }")

    print()
    print("=" * 96)
    print("决策规则对比（test，全部去掉 N=0 候选）")
    print("=" * 96)
    res = []
    for rule in ("chi2", "aic", "bic"):
        nh = decide(tr, rule, None, 1)
        report(f"train: {rule}（无先验）", tr, nh)
    print()
    for rule in ("chi2", "aic", "bic"):
        for w in (1.0,):
            nh_te = decide(te, rule, prior, 1, w)
            nm = f"test: {rule} + train 先验"
            res.append((report(nm, te, nh_te), nm, nh_te))
    print()
    for rule in ("chi2", "aic", "bic"):
        nh_te = decide(te, rule, None, 1)
        nm = f"test: {rule}（无先验）"
        res.append((report(nm, te, nh_te), nm, nh_te))
    print()
    # 纯先验基线
    nh_pri = np.full(len(te), maj)
    res.append((report(f"test: 纯先验（恒判 {maj}）", te, nh_pri), "prior", nh_pri))

    print()
    print("=" * 96)
    print("排名（test acc）")
    print("=" * 96)
    for a_, nm, _ in sorted(res, key=lambda z: -z[0]):
        print(f"  {nm:<38} {100*a_:>5.1f}%")

    best = max(res, key=lambda z: z[0])
    print()
    print("=" * 96)
    print(f"最佳：{best[1]}  acc {100*best[0]:.1f}%")
    print("=" * 96)
    nh = best[2]
    lim = max(t_te.max(), nh.max()) + 1
    M = np.zeros((lim, lim), int)
    for x, y in zip(t_te, nh):
        M[x, y] += 1
    print("        " + "".join(f"{j:>6}" for j in range(lim)))
    for i in range(lim):
        print(f"  真值{i} " + "".join(f"{M[i,j]:>6}" for j in range(lim)))
    for k in range(lim):
        m = t_te == k
        if m.any():
            print(f"    真值 N={k}: {m.sum():>3} 窗, 准确率 "
                  f"{100*np.mean(nh[m]==k):>5.1f}%")

    print()
    print("=" * 96)
    print("按黑子可见帧数分层（看模型在哪里真有信息）")
    print("=" * 96)
    # 需要 n_frames_spot：从 windows.jsonl 取
    import splits
    wins = splits.d1_windows("validate")
    nf = {w["sample_id"]: int((np.asarray(w["n_groups"], float) > 0).sum())
          for w in wins}
    fs = np.array([nf[r["sid"]] for r in te])
    for lo, hi in ((1, 5), (6, 20), (21, 40), (41, 10 ** 6)):
        m = (fs >= lo) & (fs <= hi)
        if not m.any():
            continue
        lab = f"{lo}-{hi if hi < 10**6 else '∞'} 帧"
        print(f"  {lab:>10} n={m.sum():>3}  最佳规则 acc {100*np.mean(t_te[m]==nh[m]):>5.1f}%"
              f"   恒判{maj} {100*np.mean(t_te[m]==maj):>5.1f}%")


if __name__ == "__main__":
    main()
