# -*- coding: utf-8 -*-
"""
api.py —— 数目判定的对外封装（供 PINN 侧调用）
===============================================
只暴露一个门面，PINN 侧不需要知道本项目的内部结构：

    from spot_count.api import estimate_n, NEstimate

    ne = estimate_n(y, B0, L0, profile="d2")
    ne.n_hat          # 可分辨亏损源数
    ne.n_candidates   # 建议逐个求解的 N 集合（含 n_hat）
    ne.seeds[2]       # 给定 N=2 时的初值 [{lon, lat, area}, ...]

⚠️ y 必须是「亏损为正」的时序（>0 表示比基线暗）。
   d1: y = +dF_rel;   d2: y = -F_norm
   可用 `deficit_d1()` / `deficit_d2()` 转换。

⚠️ 输出的 `seeds` 是**初值**，不是结论。多源参数的最终精度由 PINN 侧
   反演 + 可辨识性分析给出。
"""
import json
import os
import sys
from dataclasses import dataclass, field, asdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config
import count as counter
import phi as phi_mod

SCHEMA_VERSION = 1


# ------------------------------------------------------------------ 数据结构
@dataclass
class NEstimate:
    """数目判定的完整输出（可 JSON 往返）。"""
    n_hat: int
    p_n: dict                 # {N: P(N)}
    n_candidates: list        # 建议求解的 N 集合（升序，含 n_hat）
    n_lower: int              # ΔBIC 不可区分区间下界（"至少几个"）
    n_upper: int              # 上界
    ambiguous: bool           # ΔBIC < BIC_REL_TOL
    seeds: dict               # {N: [{"lon","lat","area"}, ...]}
    sigma: float              # 该窗噪声估计
    profile: str
    schema: int = SCHEMA_VERSION
    extra: dict = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        d = dict(d)
        schema = int(d.pop("schema", SCHEMA_VERSION))
        p_n = {int(k): float(v) for k, v in d["p_n"].items()}
        seeds = {}
        for k, v in d["seeds"].items():
            seeds[int(k)] = [dict(s) for s in v]
        d["p_n"] = p_n
        d["seeds"] = seeds
        d["n_candidates"] = [int(v) for v in d["n_candidates"]]
        if "extra" in d and isinstance(d["extra"], dict):
            d["extra"] = {k: ({int(kk): float(vv) for kk, vv in v.items()}
                              if isinstance(v, dict) and v
                              and all(str(x).lstrip("-").isdigit()
                                      for x in v) else v)
                          for k, v in d["extra"].items()}
        return cls(schema=schema, **d)

    def save(self, path):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)
        return path

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            return cls.from_dict(json.load(f))

    def summary(self):
        cand = ",".join(str(c) for c in self.n_candidates)
        return (f"N_hat={self.n_hat} P={self.p_n.get(self.n_hat, 0):.3f} "
                f"band=[{self.n_lower},{self.n_upper}] candidates={cand} "
                f"ambiguous={self.ambiguous}")


# ------------------------------------------------------------------ 换算
def deficit_d1(dF_rel):
    """d1 的 dF_rel 已经是「亏损为正」。"""
    return np.asarray(dF_rel, float)


def deficit_d2(f_norm):
    """d2 的 F_norm 是「亮度为正」，取负得亏损。"""
    return -np.asarray(f_norm, float)


def geometry_from_trecs(trecs, profile="d2"):
    """T_REC 列表 → (B0, L0)，单位度（带缓存，见 data.geom_from_trec）。"""
    import data
    return data.geom_from_trec(trecs, config.D2_GEOM_CACHE)


# ------------------------------------------------------------------ 主入口
def activity_amp(y):
    """窗内活动代理量：亏损时序的 p99−p1 稳健幅度（纯输入，推理时可得）。"""
    y = np.asarray(y, float)
    return float(np.percentile(y, 99) - np.percentile(y, 1))


def n_max_for(y, bands=None):
    """按活动代理量选 N_MAX。`bands` 默认取 config.ACT_BANDS。"""
    bands = bands or config.ACT_BANDS
    a = activity_amp(y)
    for hi, nm in bands:
        if a < hi:
            return int(nm)
    return int(bands[-1][1])


def _resolve_n_max(y, prof, n_max, adapt_n):
    """
    决定本窗的 N_MAX。

    优先级：显式 n_max > profile 的 n_max > profile 的 amp_bands（活动自适应）
            > config.N_MAX。
    ⚠️ amp_bands 只对**物理标定口径**有定义（见 config.AMP_BANDS_PHYSICAL）；
       z-score profile 的 amp 是 O(1) 量级，套物理阈值会把全部窗判成不可辨识。
    """
    if n_max is not None:
        return int(n_max)
    pn = prof.get("n_max")
    if pn is not None:
        return int(pn)
    bands = prof.get("amp_bands")
    if bands and adapt_n:
        return n_max_for(y, bands)
    return int(config.N_MAX)


def _resolve_identifiable(y, prof, bands):
    """
    本窗的 N 能否作为**准确值**报告（否则只是下界）。

    由 profile 的 `identifiable` 键决定：
      "always"  → 该 profile 已整体标定过（d1：56 帧 ≈ 2 个自转周期，
                  N_MAX=3 + λ=10 在 279 个 held-out 窗上验过）
      "by_amp"  → 只有 amp ≤ AMP_IDENTIFIABLE 的窗才算（d2p：
                  32 帧只有 1.2 个周期，峰年期多源不可分离）
      False     → 一律不可辨识（d2 的 z-score 口径，幅度无物理含义）
    """
    mode = prof.get("identifiable", False)
    if mode == "always":
        return True
    if mode == "by_amp":
        return activity_amp(y) <= config.AMP_IDENTIFIABLE
    return False


def estimate_n(y, B0, L0, profile="d2", n_max=None, min_p=0.05,
               n_penalty=None, adapt_n=True):
    """
    从一条亏损时序估计可分辨源数 → NEstimate。

    参数
    ----
    y     : (T,) 亏损时序（>0 = 比基线暗）
    B0/L0 : (T,) 逐帧几何角（度）
    profile : "d1"（物理幅度）/ "d2"（z-score）/ "d2p"（d2 的物理标定）
    n_max : 显式指定 N_MAX（None → 按 profile 的 n_max；再为 None 则按
            `adapt_n` 用 config.ACT_BANDS 由窗内 amp 决定）
    adapt_n : 仅当 profile 的 n_max 为 None 时生效。
    """
    prof = config.profile(profile)
    bands = prof.get("amp_bands")
    n_max = _resolve_n_max(y, prof, n_max, adapt_n)
    if n_penalty is None:
        n_penalty = prof.get("n_penalty")
    identifiable = _resolve_identifiable(y, prof, bands)
    phi = phi_mod.load(prof)

    r = counter.estimate(
        y, B0, L0, phi, n_max=n_max,
        use_phi=prof["use_phi_default"],
        base_ord=prof["base_ord"], amp_ord=prof["amp_ord"],
        area_bounds=prof["area_bounds"], sigma_floor=prof["sigma_floor"],
        base_bound=prof.get("base_bound"),
        criterion=prof.get("criterion", "bic"),
        min_n=prof.get("min_n", 0),
        n_penalty=n_penalty)

    p_n = {int(k): float(v) for k, v in r["P"].items()}
    n_hat = int(r["N_hat"])
    amb = [int(k) for k in r["N_ambiguous"]]

    # 候选 N：后验够大的 + 不可区分集合 + n_hat，去重升序
    mn = int(prof.get("min_n", 0))
    cand = {n for n, p in p_n.items() if p >= min_p}
    cand.update(amb)
    cand.add(n_hat)
    cand = sorted(n for n in cand if mn <= n <= n_max)
    if not cand:
        cand = [max(mn, min(n_hat, n_max))]

    seeds = {int(k): [dict(x) for x in v]
             for k, v in r["sources_by_n"].items()}
    # 面积降序、经度升序 → 槽位顺序稳定（PINN 侧再按共转经度规范排序）
    # ⚠️ 纬度在光变曲线上不可辨识，精修后常被推到边界（±45°）。作为**初值**
    #    必须钳回活动带，否则 PINN 的 40·tanh 起点饱和、梯度为 0。
    for k in seeds:
        for s in seeds[k]:
            s["lat"] = float(np.clip(s["lat"], -30.0, 30.0))
        seeds[k].sort(key=lambda s: s["lon"] % 360.0)

    return NEstimate(
        n_hat=n_hat, p_n=p_n, n_candidates=cand,
        n_lower=min(amb) if amb else n_hat,
        n_upper=max(amb) if amb else n_hat,
        ambiguous=bool(len(amb) > 1 or not identifiable),
        seeds=seeds, sigma=float(r["sigma_hat"]), profile=profile,
        extra=dict(chi2_per_T={int(k): float(v)
                               for k, v in r["chi2_per_T"].items()},
                   bic={int(k): float(v) for k, v in r["bic"].items()},
                   crit={int(k): float(v) for k, v in r["crit"].items()},
                   criterion=str(r.get("criterion", "bic")),
                   min_n=int(r.get("min_n", 0)),
                   n_exp=float(r["N_exp"]),
                   n_max_used=int(n_max),
                   n_penalty_used=(None if n_penalty is None
                                   else float(n_penalty)),
                   amp=activity_amp(y),
                   identifiable=bool(identifiable)))
