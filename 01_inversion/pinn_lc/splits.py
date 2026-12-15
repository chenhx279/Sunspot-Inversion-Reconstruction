# -*- coding: utf-8 -*-
"""
splits.py —— 训练/验证/测试划分的**唯一真源**
==============================================
所有涉及"用哪些几何/样本"的代码都必须从这里取，避免各自 `[:400]` / `[:60]`
切片造成的泄漏（历史 bug：评估用的 60 个几何正是训练池的前 60 个）。

两个数据源都自带**按时间**的划分；d1 在此之上改用**显式时间切点**重新划分
（`CUT_DATE`），不再沿用文件自带的 split 字段：

    d1  `processed/08_lightcurve/windows.jsonl`      CUT_DATE = 2020-01-01
        train     165 窗   2017.06.28 .. 2019.12.31
        test      279 窗   2020.01.07 .. 2020.10.12     ← held-out 测试集

    d2  `solar_lightcurve_dataset_2/06_dataset_index/dataset_index.jsonl`
        train     2718 样本  (01_data ~ 04_data)
        validate   322 样本  (05_data)                  ← held-out 测试集
        ⚠️ d2 的 03_data 有 320 个样本落在 d1 测试期内，扩训练须剔除。

    d2 的**黑子真值**（2026-08 补）
        `spot_count/build_d2_truth.py` 调 `recognition` 在 4096 原生 FITS 上
        逐帧分割成团 → 3275 帧 / 8750 群（经度 Stonyhurst/CMD、西正，面积
        去投影 MSH）；`build_d2_windows.py` 聚合到 3040 个窗口。
        因此 d2 **现在可以用于评估 N 判定**，详见 `spot_count/eval_d2.py`。
        ⚠️ 注意三个不同的真值口径，不要混用：
           · `n_at_target`    重建目标帧（d2 的窗末帧）的群数
           · `n_at_area_max`  **活动最强帧**的群数 = d1 报告的 n_at_peak 同义量
           · `n_peak`         窗内最大群数

⚠️ 为什么 d1 不再沿用文件自带 split
   原划分 train=2017.06-2018.08(141)、validate=2019.08-2020.10(303)，
   后者整段处于太阳活动极小期，多数窗信号幅度不足以检出黑子
   （`spot_count/diag_oracle.py`：可判定率仅 34%）。改用时间切点后训练集
   扩到 165 窗（吸收 2019.08-2019.12 的 24 窗），测试集 279 窗。
   切点必须保证窗口不重叠、几何不共享 —— `verify_disjoint()` 会断言。

⚠️ d1 数据存在空洞：2018.08.05 .. 2019.08.26 无数据，2020.10.12 之后无数据。
   因此任何"到 2021 年"的划分在 d1 上都不可实现。

约定
----
· `split="train"`  → 只用于**训练**（内部再切一小块做 checkpoint 选择）
· `split="validate"` → **held-out 测试集**，训练/选模/调参一律不得触碰，
                        只在最终评估时使用一次
· 几何（B0/L0 曲线）是泄漏的最小单位：合成 flux 每次都新采，但若几何见过，
  就说明网络见过该问题实例。

⚠️ 摊销网络只在**合成**数据上训练（真实数据没有逐源真值）。
   因此这里的"测试集"检验的是**泛化到未见几何**，而不是泛化到真实太阳。
   真实数据的评估仍受制于 recognition 的经度口径问题（见 doc 13 §3）。
"""
import importlib
import json
import os
import re
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_PROJECT = os.path.dirname(os.path.dirname(_HERE))
_SPOT_COUNT = os.path.join(_PROJECT, "spot_count")

TRAIN = "train"
TEST = "validate"          # 数据里叫 validate，语义上是 held-out 测试集
ALL_SPLITS = (TRAIN, TEST)

# 时间切点（ISO 日期）。早于它 → train；不早于它 → held-out 测试集。
CUT_DATE = "2020-01-01"

_D1_CACHE = None


# ------------------------------------------------------------------ 内部工具
def _with_spot_count(fn):
    """临时把 spot_count 加入 sys.path 后执行 fn（d2 的读取器在那里）。"""
    inserted = False
    if os.path.isdir(_SPOT_COUNT) and _SPOT_COUNT not in sys.path:
        sys.path.insert(0, _SPOT_COUNT)
        inserted = True
    try:
        return fn()
    finally:
        if inserted:
            sys.path.remove(_SPOT_COUNT)


# ------------------------------------------------------------------ d1
def _d1_all():
    """d1 全部窗口（不论文件自带 split），按 end_T_REC 升序。"""
    global _D1_CACHE
    if _D1_CACHE is None:
        import data_lc as D
        ws = D.load_windows(only_clean_n1=False, splits=("train", "validate"))
        ws.sort(key=lambda w: w["end_T_REC"])
        _D1_CACHE = ws
    return _D1_CACHE


def _date_of(w):
    return w["end_T_REC"][:10]


def _in_split(w, split):
    d = _date_of(w)
    return (d < CUT_DATE) if split == TRAIN else (d >= CUT_DATE)


def d1_windows(split=TRAIN):
    """d1 指定 split 的窗口 dict 列表（按 CUT_DATE 时间切分）。"""
    if split not in ALL_SPLITS:
        raise ValueError(f"未知 split: {split}（可选 {ALL_SPLITS}）")
    return [w for w in _d1_all() if _in_split(w, split)]


def d1_geoms(split=TRAIN):
    """d1 指定 split 的 (B0, L0) 几何列表。"""
    return [(np.asarray(w["B0"], float), np.asarray(w["L0"], float))
            for w in d1_windows(split)]


def d1_dates(split=TRAIN):
    """该 split 的日期范围（用于审计/写文档）。"""
    dates = sorted(_date_of(w) for w in d1_windows(split))
    return (dates[0], dates[-1]) if dates else (None, None)


def geom_key(B0, L0):
    """几何指纹：判定两条 B0/L0 曲线是否同一实例（泄露的最小单位）。"""
    return (tuple(np.round(np.asarray(B0, float), 6)),
            tuple(np.round(np.asarray(L0, float), 6)))


def _norm_date(s):
    """
    各种日期串 → "YYYY-MM-DD"。
    需同时吃下 d1 的 '2020.01.07'（取自 T_REC）与
    d2 的 '20200107_2020-0'（target_T_REC 的格式）。
    """
    s = str(s)
    m = re.match(r"^(\d{4})[-.]?(\d{2})[-.]?(\d{2})", s)
    if m:
        return f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
    return s[:10].replace(".", "-")


def verify_disjoint(verbose=True):
    """
    断言 train / test 不共享窗口、不共享几何。返回审计 dict。
    训练脚本与评估脚本都应在启动时调用一次。
    """
    tr, te = d1_windows(TRAIN), d1_windows(TEST)
    id_ov = sorted({w["sample_id"] for w in tr} & {w["sample_id"] for w in te})
    g_ov = ({geom_key(w["B0"], w["L0"]) for w in tr}
            & {geom_key(w["B0"], w["L0"]) for w in te})
    info = dict(n_train=len(tr), n_test=len(te),
                dates_train=d1_dates(TRAIN), dates_test=d1_dates(TEST),
                id_overlap=id_ov, geom_overlap=len(g_ov), cut=CUT_DATE)
    assert not id_ov, (f"❌ 窗口泄漏：{len(id_ov)} 个 sample_id 同时出现在 "
                       f"train 与 test，例如 {id_ov[:3]}")
    assert not g_ov, f"❌ 几何泄漏：{len(g_ov)} 条 B0/L0 曲线被两个 split 共享"
    if verbose:
        print(f"划分审计（CUT_DATE={CUT_DATE}）：")
        print(f"  train {info['n_train']:>4} 窗  "
              f"{info['dates_train'][0]} .. {info['dates_train'][1]}")
        print(f"  test  {info['n_test']:>4} 窗  "
              f"{info['dates_test'][0]} .. {info['dates_test'][1]}")
        print("  ✓ 窗口不重叠、几何不共享")
    return info


def d2_geom_overlap_with_test():
    """
    d2 中目标日期落在 d1 测试期内的 sample_id 列表。
    用 d2 扩训练时必须剔除这些几何。

    ⚠️ d2 的 `target_T_REC` 形如 '20200107_2020-0'，与 d1 的 '2020.01.07'
       格式不同，必须先归一化再比较——直接用字符串比较会得到错误结果。
    """
    lo, hi = (_norm_date(d) for d in d1_dates(TEST))
    if lo is None:
        return []
    p = os.path.join(_PROJECT, "solar_lightcurve_dataset_2",
                     "06_dataset_index", "dataset_index.jsonl")
    out = []
    if not os.path.exists(p):
        return out
    with open(p, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if lo <= _norm_date(r.get("target_T_REC", "")) <= hi:
                out.append(r["sample_id"])
    return out


# ------------------------------------------------------------------ d2
def d2_samples(split=TRAIN, limit=0):
    """d2 指定 split 的样本（含 y/B0/L0/truth）。"""
    def _load():
        data = importlib.import_module("data")
        cfg = importlib.import_module("config")
        return data.load(cfg.profile("d2"), splits=(split,), limit=limit)
    return _with_spot_count(_load)


def d2_geoms(split=TRAIN, limit=0):
    return [(np.asarray(s["B0"], float), np.asarray(s["L0"], float))
            for s in d2_samples(split, limit=limit)]


def d2_dates(split=TRAIN):
    dates = sorted(_norm_date(s["date"]) for s in d2_samples(split))
    return (dates[0], dates[-1]) if dates else (None, None)


# ------------------------------------------------------------------ 统一入口
def geoms(source="both", split=TRAIN, limit=0, d2_limit=0,
          d2_exclude_d1_test=True):
    """
    汇总几何池。

    source : "d1" / "d2" / "both"
    split  : "train"（训练用）或 "validate"（held-out 测试用）
    limit  : d1 的几何数上限（0=全部）
    d2_exclude_d1_test : 训练时剔除 d2 中与 d1 测试期同几何的样本。

    ⚠️ 为什么需要 d2_exclude_d1_test
       d2 的 `03_data`（2019.02 .. 2021.01）在时间上与 d1 测试集
       （2020.01.07 .. 2020.10.12）重叠 279 个样本。d2 自带 split 把
       03_data 整段划进 train，于是用 source="both" 训练摊销网络时，
       这些几何同时出现在训练池和 d1 测试期里 —— 按"几何是泄漏的最小
       单位"的约定，这构成泄漏。默认剔除；仅在明确要做对照实验时置 False。
    """
    out = []
    if source in ("d1", "both"):
        g = d1_geoms(split)
        out += g[:limit] if limit else g
    if source in ("d2", "both"):
        n = d2_limit or limit
        if split == TRAIN and d2_exclude_d1_test:
            bad = set(d2_geom_overlap_with_test())
            ss = [s for s in d2_samples(TRAIN) if s["sample_id"] not in bad]
            if n:
                ss = ss[:n]
            out += [(np.asarray(s["B0"], float), np.asarray(s["L0"], float))
                    for s in ss]
        else:
            out += d2_geoms(split, limit=n)
    if not out:
        raise RuntimeError(f"没有可用几何：source={source} split={split}")
    return out


def inner_val(geoms_list, frac=0.1, seed=0):
    """
    从**训练几何**内部切一小块做 checkpoint 选择（早停）。
    这不是测试集，只用于选模型；测试集仍然是 split="validate"。
    """
    g = list(geoms_list)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(g))
    n_val = max(1, int(len(g) * frac))
    va = [g[i] for i in idx[:n_val]]
    tr = [g[i] for i in idx[n_val:]]
    return tr, va


def describe(source="both", verbose=True):
    """打印/返回划分概况，供日志与文档使用。"""
    info = {}
    if source in ("d1", "both"):
        for sp in ALL_SPLITS:
            g = d1_geoms(sp)
            d0, d1 = d1_dates(sp)
            info[f"d1/{sp}"] = dict(n_geom=len(g), dates=[d0, d1],
                                    T=int(len(g[0][0])) if g else 0)
    if source in ("d2", "both"):
        for sp in ALL_SPLITS:
            g = d2_geoms(sp)
            d0, d1 = d2_dates(sp)
            info[f"d2/{sp}"] = dict(n_geom=len(g), dates=[d0, d1],
                                    T=int(len(g[0][0])) if g else 0)
    if verbose:
        print("划分（几何池）：")
        for k, v in info.items():
            tag = "  ← held-out 测试" if k.endswith(TEST) else ""
            print(f"  {k:12s} n={v['n_geom']:5d}  窗长={v['T']:3d}  "
                  f"{v['dates'][0]} .. {v['dates'][1]}{tag}")
    return info


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace") \
        if hasattr(sys.stdout, "reconfigure") else None
    describe("both")
