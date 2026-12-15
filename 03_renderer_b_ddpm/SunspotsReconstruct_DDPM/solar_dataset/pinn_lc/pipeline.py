# -*- coding: utf-8 -*-
"""
pipeline.py —— 端到端推理：光变曲线窗口 → (黑子数目, 各黑子参数)
=================================================================
两段式：

    ① 数目判定（spot_count，纯 numpy，无需训练）
       → N_hat、候选 N 集合、匹配滤波峰（经度种子）

    ② 多源反演（PINN，已知 N）
       初值 = 摊销网络（训练一次）+ 数目判定峰 融合
       精修 = 逐窗 PINN 短程优化（带"靠近摊销先验"的软约束）
       择优 = 候选 N 之间按 flux-BIC 选

用法
----
    from pipeline import SolarSpotInverter

    inv = SolarSpotInverter(profile="d2")
    out = inv.predict(flux, B0, L0)      # flux: (32,) 或 (56,)
    print(out["n"], out["sources"])

    # 批量
    res = inv.eval_windows(windows)      # windows: [(y, B0, L0), ...]

⚠️ 输出必须与 `sigma_lon / sigma_lat / sigma_logA` 一起读：
   多源位置在光变曲线上多数情形**不可辨识**（见 README「结论边界」）。
"""
import json
import math
import os
import sys

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))          # .../solar_dataset/pinn_lc
_PROJECT = os.path.dirname(os.path.dirname(_HERE))          # .../project_2026
_SPOT_COUNT = os.path.join(_PROJECT, "spot_count")
sys.path.insert(0, _HERE)
if os.path.isdir(_SPOT_COUNT) and _SPOT_COUNT not in sys.path:
    sys.path.insert(0, _SPOT_COUNT)

import config_lc as C
import solve_multi as S
from phi_lc import PhiCalib

try:
    import api as spot_api
except Exception:            # spot_count 不在预期位置时给出清晰报错
    spot_api = None

# sunspot_Sora 的格式常量（用于 to_sora_condition）
try:
    if _PROJECT not in sys.path:
        sys.path.insert(0, _PROJECT)
    from sora_bridge import format as FMT
except Exception:            # 桥接包缺失时不影响主流程
    FMT = None

# 位置精修的质量门：PINN 的 r² 允许比 parametric 低多少仍采用它。
# 不用 BIC 比较 —— PINN 的参数计数不可比（见 predict 里的说明）。
_POS_R2_TOL = 0.05


# ------------------------------------------------------------------ 工具
def _sigma_from(y, floor=C.SIGMA_OBS):
    y = np.asarray(y, float)
    if y.size < 5:
        return float(floor)
    d2 = np.diff(y, n=2)
    mad = 1.4826 * np.median(np.abs(d2 - np.median(d2)))
    return float(max(mad / math.sqrt(6.0), floor))


def _f(x):
    """float 化，非有限值 → None（保证输出是合法 JSON）。"""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _clean_json(obj):
    """递归把 NaN/Inf 换成 None。"""
    if isinstance(obj, dict):
        return {k: _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean_json(v) for v in obj]
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    return obj


def deficit_from_fnorm(f_norm):
    """d2：F_norm 亮度为正 → 亏损取负。"""
    return -np.asarray(f_norm, float)


def deficit_from_dF_rel(dF_rel):
    """d1：dF_rel 已经是亏损为正。"""
    return np.asarray(dF_rel, float)


# ------------------------------------------------------------------ 主类
class SolarSpotInverter:
    """
    参数
    ----
    profile      : "d1"（物理幅度）或 "d2"（z-score，无幅度标定）
    n_max        : 数目判定允许的最大源数
    use_amortized: 是否用摊销网络出初值（关闭则只用匹配滤波峰）
    refine_epochs: 精修步数（每窗）
    prior_weight : 精修时"靠近摊销先验"的权重（0=纯数据拟合）
    device       : "cuda"/"cpu"
    """

    def __init__(self, profile="d2", n_max=3, use_amortized=True,
                 refine_epochs=200, refine_lr=2e-3, prior_weight=0.3,
                 device=None, ckpt=None):
        if spot_api is None:
            raise ImportError("找不到 spot_count/api.py；请确认目录结构")
        self.profile = profile
        self.n_max = int(n_max)
        self.refine_epochs = int(refine_epochs)
        self.refine_lr = float(refine_lr)
        self.prior_weight = float(prior_weight)
        self.device = device or (C.DEVICE if torch.cuda.is_available() else "cpu")
        self.phi_calib = PhiCalib()
        self.alpha_eff = float(self.phi_calib.alpha_eff)

        self.amort = None
        if use_amortized:
            try:
                from amortized import AmortizedPrior
                self.amort = AmortizedPrior(ckpt=ckpt, device=self.device)
            except Exception as e:
                print(f"⚠️ 摊销网络不可用（{e}），回退到匹配滤波初值")

    # -------------------------------------------------------------- 初值
    def _seeds_for(self, y, B0, L0, n, sigma, ne):
        """融合摊销先验与匹配滤波峰（二者都给就取平均，冲突大时以摊销为准）。"""
        peaks = list(ne.seeds.get(int(n), []))
        if self.amort is None or n == 0:
            return peaks if peaks else None

        am = self.amort.predict(y, B0, L0, n, sigma, alpha_eff=self.alpha_eff)
        if not peaks or len(peaks) != len(am):
            return am
        # 按经度对齐后取平均（角距 > 60° 视为不一致 → 用摊销）
        merged = []
        for a, p in zip(am, peaks):
            d = abs(((a["lon"] - p["lon"] + 180) % 360) - 180)
            if d > 60.0:
                return am
            merged.append(dict(lon=(a["lon"] + p["lon"]) / 2.0,
                               lat=(a["lat"] + p["lat"]) / 2.0,
                               area=float(np.sqrt(max(a["area"], 1e-20)
                                                  * max(p["area"], 1e-20)))))
        merged.sort(key=lambda s: s["lon"] % 360.0)
        return merged

    # -------------------------------------------------------------- 单窗
    def predict(self, flux, B0, L0, return_all=False, verbose=False):
        """
        单个窗口 → dict。

        flux : (T,) 亏损时序（已换算；也可传 F_norm 并置 deficit=True）
        B0/L0: (T,) 度
        """
        y = np.asarray(flux, float)
        B0 = np.asarray(B0, float)
        L0 = np.asarray(L0, float)
        _p0 = spot_api.config.profile(self.profile)
        # σ 下限：物理标定口径（d1 / d2p）用实测 1.05e-5；z-score 口径用 1e-6
        _phys = self.profile in ("d1", "d2p")
        sigma = _sigma_from(y, floor=1.05e-5 if _phys else 1e-6)

        ne = spot_api.estimate_n(y, B0, L0, profile=self.profile,
                                 n_max=self.n_max)
        # N 的候选集合：用 **count 层实际采用的 N_MAX**（可能由活动自适应决定），
        # 不能用 self.n_max —— 后者在 profile 自适应时是 None/上限，与实际不符。
        nmax_eff = int(ne.extra.get("n_max_used", self.n_max or 3))
        cands = list(range(1, nmax_eff + 1))

        # ---- N 判定依据的参数（与 count 层保持完全一致）----
        # min_n / criterion 由 profile 决定（d1: min_n=1, criterion="aic"）。
        # ⚠️ profile() 返回的是 **dict**，必须用 .get()；用 getattr 会永远
        #    拿到默认值（实测：导致 min_n 恒为 0、criterion 恒为 bic）。
        _prof = spot_api.config.profile(self.profile)
        mn = int(_prof.get("min_n", 0))
        criterion = str(_prof.get("criterion", "bic"))
        bo = int(_prof.get("base_ord", 2))
        #: 稀疏惩罚（与 count.estimate 同源）：每多一个源的额外 χ² 罚。
        #: ⚠️ 必须取 **profile 级** n_penalty（d2p 是 0，d1 是 10），
        #:    否则 pipeline 的判据与 count 层不一致，N 会判错。
        _NPEN = float(_prof.get("n_penalty")
                      if _prof.get("n_penalty") is not None
                      else getattr(spot_api.config, "N_PENALTY", 0.0))

        def _pen(n):
            k = (bo + 1) + n * 4
            base = k * math.log(y.size) if criterion == "bic" else 2.0 * k
            # 与 count.estimate 保持一致的稀疏倾向（见 config.N_PENALTY）
            return base + _NPEN * int(n)

        trials = []
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        if mn <= 0:
            # 候选 N=0：纯基线（与 count 侧同一阶数）
            tau = np.linspace(0.0, 1.0, y.size)
            Xb = np.vander(tau, bo + 1)
            beta0 = np.linalg.lstsq(Xb, y, rcond=None)[0]
            base_fit = Xb @ beta0
            chi2_0 = float(np.sum(((base_fit - y) / sigma) ** 2))
            trials.append(dict(
                n=0, family="baseline", penalty=0.0, collapse=180.0,
                ident=None,
                bic=chi2_0 + (bo + 1) * math.log(y.size),
                crit=chi2_0 + _pen(0),
                res=dict(r2=1.0 - float(np.sum((base_fit - y) ** 2))
                         / max(ss_tot, 1e-30),
                         chi2=chi2_0, dof=max(y.size - (bo + 1), 1),
                         sources=[], y=y, dF_hat=base_fit, sigma=sigma)))

        # ---- ① 参数化族（count 侧的逐源常数拟合）----
        # 这一族的自由参数个数是**精确**的：基线 + 每源 (lon, lat, logA, slope)。
        # 因此只有它（与 baseline）适合做 N 的模型比较。
        for n in cands:
            psrc = [dict(s) for s in ne.seeds.get(n, [])]
            if len(psrc) == n and n > 0 and ne.extra.get("chi2_per_T"):
                chi2_p = float(ne.extra["chi2_per_T"].get(n, np.nan)) * y.size
                k_p = (bo + 1) + n * 4     # 基线 + 每源(lon,lat,logA,slope)
                if np.isfinite(chi2_p):
                    trials.append(dict(
                        n=n, family="parametric", penalty=0.0,
                        collapse=_min_pair_sep(psrc), ident=None,
                        bic=chi2_p + k_p * math.log(y.size),
                        crit=chi2_p + _pen(n),
                        res=dict(r2=1.0 - chi2_p * sigma ** 2 / max(ss_tot, 1e-30),
                                 chi2=chi2_p, dof=max(y.size - k_p, 1),
                                 sources=[dict(
                                     # 经度统一为 **Stonyhurst/CMD@t0**；
                                     # lon 保留共转经度 Λ 以兼容旧下游
                                     cmd=float(s.get("cmd", 0.0)),
                                     lon=float(s["lon"]) % 360.0,
                                     lon_carr=float(s["lon"]) % 360.0,
                                     lon_t0=float(s["lon"]) % 360.0,
                                     lat=float(s["lat"]),
                                     area=float(s["area"]),
                                     area_umbra=float(s["area"]) * C.AREA_RATIO,
                                     area_penumbra=float(s["area"]) * (1 - C.AREA_RATIO),
                                     visible_frames=y.size,
                                     amp_ratio=float(s.get("amp_ratio", 1.0)))
                                     for s in psrc],
                                 y=y, dF_hat=None, sigma=sigma)))

        # ---- ② N 判定：只用参数计数精确的族 ----
        # ⚠️ PINN 族不能参与 N 的 BIC 比较。它的 lon/lat/Au/Ap 都是 (K, T) 的
        #    逐帧张量（model_lc.py 的 head_* 输出），真实自由度 ~4·K·T；
        #    但 solve_multi.py 只按 k_nom = 4n+3 计罚（T=56、n=1 时罚 7 vs 实际 ~224），
        #    于是 PINN 的 BIC 系统性偏低，会压过更高 N 的方案。
        #    实测（279 测试窗）：让 PINN 参与后 N 准确率从 30.1% 掉到 12.5%，
        #    63 个窗里 60 个被**降档**，其中 49 个原本判对。
        exact = [t for t in trials if t["family"] in ("baseline", "parametric")]
        n_trial = min(exact or trials, key=lambda t: t.get("crit", t["bic"]))
        n_sel = int(n_trial["n"])
        pos_src = n_trial

        # ---- ③ PINN 只在该 N 上做一次位置精修 ----
        if n_sel > 0:
            seeds = self._seeds_for(y, B0, L0, n_sel, sigma, ne)
            r = S.solve_window(
                y, B0, L0, n_sel, self.phi_calib, seeds=seeds,
                epochs=self.refine_epochs, lr=self.refine_lr,
                use_phi=True, phi0=0.0, sigma=sigma, device=self.device)
            collapse = _min_pair_sep(r["sources"])
            ident = None
            try:
                ident = S.identifiability_multi(r, self.phi_calib)
            except Exception as e:
                if verbose:
                    print(f"    [N={n_sel}] 可辨识性失败: {e}")
            # PINN 的 BIC 不可用于比较，改用 r² 做质量门：明显更差则回退
            # 到 parametric 的解（其 lon/lat 是 count 的初值，但至少拟合不差）。
            p_r2 = float(n_trial["res"].get("r2", np.nan))
            ok = (not r.get("diverged", False)
                  and np.isfinite(r.get("r2", np.nan))
                  and (n_sel == 1 or collapse >= C.MIN_SEP_DEG)
                  and (not np.isfinite(p_r2) or r["r2"] >= p_r2 - _POS_R2_TOL))
            pin = dict(n=n_sel, family="pinn", res=r, ident=ident,
                       collapse=collapse, penalty=0.0, bic=r["bic"])
            trials.append(pin)
            if ok:
                pos_src = pin

        best = pos_src
        param_src = n_trial
        r = best["res"]

        # ---- 同 N 下两族各自的解（供复核/离线消融，不参与默认输出）----
        fam_alt = {}
        if n_sel > 0:
            for t in trials:
                if t["n"] == n_sel and t["family"] in ("parametric", "pinn"):
                    fam_alt.setdefault(t["family"], []).append(t)
        srcs = []
        L0m = float(np.mean(L0))
        B0m = float(np.mean(B0))
        for k, s in enumerate(r["sources"]):
            d = dict(s)
            if best["ident"] and k < len(best["ident"]["per_source"]):
                q = best["ident"]["per_source"][k]
                d.update(sigma_lon=_f(q["lon"]), sigma_lat=_f(q["lat"]),
                         sigma_logA=_f(q["log_area"]))
            else:
                d.setdefault("sigma_lon", None)
                d.setdefault("sigma_lat", None)
                d.setdefault("sigma_logA", None)
            # 纬度是否可信：必须是 (a) 没贴边界 **且** (b) Fisher 1σ 足够小。
            # 仅看边界是不够的 —— 纬度本就与面积简并，1σ 常达 10²–10³ 度。
            # parametric 族不给 Fisher ⇒ 一律标 False（不能声称纬度已定）。
            bound = 29.5 if best["family"] == "parametric" else C.LAT_MAX - 1.0
            sl = d.get("sigma_lat")
            d["lat_determined"] = bool(
                abs(d.get("lat", 0.0)) < bound
                and sl is not None and np.isfinite(sl) and sl < 15.0)
            # ---- sunspot_Sora 需要的量（两族都补齐）----
            # parametric 族的源是手工构造的，没有 cmd / area_msh / mu，
            # 用 sora_bridge.format 的同一套公式在这里补。
            if "cmd" not in d:
                d["cmd"] = (float(FMT.carr_to_cmd(d["lon"], L0m))
                            if FMT is not None else ((d["lon"] - L0m + 180.0)
                                                     % 360.0 - 180.0))
            if "mu" not in d:
                d["mu"] = (float(FMT.mu_of(d["cmd"], d["lat"], B0m))
                           if FMT is not None else float("nan"))
            if "area_msh" not in d:
                d["area_msh"] = (float(FMT.frac_to_msh(d["area"], d["mu"]))
                                 if FMT is not None else float("nan"))
            # cmd_best：该源最可见时刻的 CMD（见 count.unpack_sources 的说明）。
            # 窗长 2 个自转周期时，源在 t0 完全可能在背面；用最可见时刻表述
            # 才有物理意义，也才能与真值的可见帧中位比较。
            if d.get("cmd_best") is None:
                d["cmd_best"] = d["cmd"]
            if d.get("mu_best") is None:
                d["mu_best"] = d.get("mu")
            srcs.append(d)

        out = dict(
            n=int(param_src["n"]),
            source_model=str(best["family"]),
            n_model_bic=str(param_src["family"]),
            n_conf=float(ne.p_n.get(param_src["n"], 0.0)),
            n_count_hat=int(ne.n_hat),
            n_candidates=sorted({int(t["n"]) for t in trials}),
            n_band=[int(ne.n_lower), int(ne.n_upper)],
            n_ambiguous=bool(ne.ambiguous),
            # N 能否作为**准确值**报告（False = 只是下界）。来自 spot_count 的
            # 活动自适应判据，见 spot_count/config.py 的 ACT_BANDS。
            n_identifiable=bool(ne.extra.get("identifiable", False)),
            n_max_used=int(ne.extra.get("n_max_used", self.n_max or 3)),
            activity_amp=float(ne.extra.get("amp", np.nan)),
            sources=srcs,
            # 同一 N 下两族各自的解（供离线比较/复核，不参与默认输出）
            family_alt={f: dict(bic=float(v[0]["bic"]),
                                r2=float(v[0]["res"]["r2"]),
                                sources=[dict(x) for x in v[0]["res"]["sources"]])
                        for f, v in fam_alt.items()},
            flux_r2=float(r["r2"]),
            chi2_per_dof=float(r["chi2"] / r["dof"]),
            sigma=float(sigma),
            ident_cond=float(best["ident"]["cond"]) if best["ident"] else None,
            collapsed=bool(best["n"] > 1
                           and best["collapse"] < C.MIN_SEP_DEG),
            peak_snr=[float(v) for v in (r.get("peak_snr") or [])
                      if np.isfinite(v)],
            profile=self.profile,
        )
        if return_all:
            out["trials"] = [dict(n=t["n"], family=t["family"],
                                  bic=float(t["bic"]),
                                  r2=float(t["res"]["r2"]),
                                  collapse=float(t["collapse"]))
                             for t in trials]
            out["n_estimate"] = ne.to_dict()
            if best["n"] > 0:
                out["dF_hat"] = (r["dF_hat"].tolist() if r["dF_hat"] is not None
                                 else None)
            out["dF_obs"] = r["y"].tolist()
            # per-frame 序列，供导出 sunspot_Sora 的逐帧 token
            T_ = int(r["y"].size)
            seq_keys = ("cmd", "area_msh", "mu", "area_frac", "lon", "lat")
            if best["family"] == "pinn" and r.get("cmd") is not None:
                for key in seq_keys:
                    v = r.get(key)
                    if v is not None:
                        out[f"seq_{key}"] = np.asarray(v).tolist()
            elif srcs:
                # parametric 族：解在窗内是时间常数 → 平铺成 (K,T)
                for key, sk in (("cmd", "cmd"), ("area_msh", "area_msh"),
                                ("mu", "mu"), ("area_frac", "area"),
                                ("lon", "lon"), ("lat", "lat")):
                    col = np.array([float(s.get(sk, 0.0)) for s in srcs], float)
                    out[f"seq_{key}"] = np.repeat(col[:, None], T_,
                                                  axis=1).tolist()
        if verbose:
            print(f"  count N_hat={ne.n_hat} P={ne.p_n.get(ne.n_hat,0):.2f} "
                  f"→ 择优 N={best['n']}  R²={r['r2']:.3f}")
        return out

    # -------------------------------------------------------------- Sora 对接
    def to_sora_condition(self, flux, B0, L0, out=None, n_max=15,
                          flux_z=None, mu_min=0.10, snr_min=3.0):
        """
        一次推理 → sunspot_Sora 的完整条件向量。

        返回 dict:
            condition   (T + T*46,) float32   = [flux(T), token_0..token_{T-1}]
            tokens      (T,46)   float32      逐帧黑子 token
            flux        (T,)     float32      条件里用的通量（已按需 z-score）
            n           int                   判定的黑子数（全部源）
            n_written   int                   实际写进 token 的源数
            sources     list                  逐源的物理量（含 cmd / area_msh）

        参数
        ----
        flux_z  : 若给出 (mean, std)，先把 flux 变换成 Sora 的「亮度 z-score」口径:
                  z = (−flux − mean)/std。
                  ⚠️ 本项目 flux 是**亏损**（亏损为正），Sora 的 data 是**亮度**
                     （亮为正），故需要对 flux 取负再 z-score。
        mu_min  : 只写 μ > mu_min 的源（可见性）。
        snr_min : 只写**峰值贡献/σ ≥ snr_min** 的源（可检出性）。

        ⚠️ 两道门都是必要的：
           · μ 门：反演允许 |CMD|≤LON_CMD_MAX，但临边（μ→0）的源对图像几乎
             无影响，Sora 的条件空间里也没有这种样本。
           · SNR 门：实测 41% 的解**贴在经度边界上且面积被压低一个量级**——
             那是「窗口里没有可检出的黑子」时优化器的退化停靠点。
             不加这道门会把这些空源当作真实黑子喂给扩散模型。
        """
        if out is None:
            out = self.predict(flux, B0, L0, return_all=True)
        f = np.asarray(flux, float)
        if flux_z is not None:
            mean, std = float(flux_z[0]), float(flux_z[1])
            f = (-f - mean) / max(std, 1e-30)
        f = f.astype(np.float32)

        T = f.size
        p99 = float(FMT.P99_A_SPOT_MSH) if FMT is not None else 1191.4254365671309
        tokens = np.zeros((T, 1 + 3 * int(n_max)), dtype=np.float32)
        n_written = 0
        if out.get("n", 0) > 0 and "seq_cmd" in out:
            cmd = np.asarray(out["seq_cmd"], float)
            lat = np.asarray(out["seq_lat"], float)
            amsh = np.asarray(out["seq_area_msh"], float)
            mu = np.asarray(out.get("seq_mu", np.ones_like(amsh)), float)
            snr = np.asarray(out.get("peak_snr") or [], float)
            if cmd.ndim == 2 and cmd.shape[1] == T:
                K = cmd.shape[0]
                for ti in range(T):
                    vis = []
                    for k in range(K):
                        if mu[k, ti] <= mu_min or amsh[k, ti] <= 0:
                            continue
                        if snr.size and k < snr.size:
                            if not np.isfinite(snr[k]) or snr[k] < snr_min:
                                continue
                        vis.append(k)
                    vis.sort(key=lambda k: -amsh[k, ti])      # 面积降序
                    tokens[ti, 0] = float(np.clip(
                        np.log1p(min(len(vis), n_max)) / np.log1p(n_max),
                        0.0, 1.0))
                    for slot, k in enumerate(vis[:int(n_max)]):
                        o = 1 + 3 * slot
                        tokens[ti, o + 0] = float(np.clip(
                            cmd[k, ti] / 90.0, -1.0, 1.0))
                        tokens[ti, o + 1] = float(np.clip(
                            lat[k, ti] / 90.0, -1.0, 1.0))
                        tokens[ti, o + 2] = float(np.clip(
                            np.sqrt(amsh[k, ti]) / np.sqrt(p99), 0.0, 3.0))
                    if vis:
                        n_written = max(n_written, len(vis[:int(n_max)]))
        cond = np.concatenate([f, tokens.reshape(-1)]).astype(np.float32)
        return dict(condition=cond, tokens=tokens, flux=f,
                    n=int(out.get("n", 0)), n_written=int(n_written),
                    mu_min=float(mu_min), snr_min=float(snr_min),
                    sources=out.get("sources", []))
    # -------------------------------------------------------------- 批量
    def eval_windows(self, windows, verbose=True):
        """windows: [(y, B0, L0), ...] → list[dict]"""
        out = []
        for i, (y, B0, L0) in enumerate(windows):
            out.append(self.predict(y, B0, L0))
            if verbose and (i + 1) % 20 == 0:
                print(f"  {i+1}/{len(windows)}", flush=True)
        return out


def _min_pair_sep(sources):
    """源间最小球面角距（度）。用共转经度（不可用内部 lon）。"""
    if len(sources) < 2:
        return 180.0
    best = 180.0
    for i in range(len(sources)):
        for j in range(i + 1, len(sources)):
            a, b = sources[i], sources[j]
            la = a.get("lon_carr", a["lon"])
            lb = b.get("lon_carr", b["lon"])
            d = math.sin(math.radians(a["lat"])) * math.sin(math.radians(b["lat"])) \
                + math.cos(math.radians(a["lat"])) * math.cos(math.radians(b["lat"])) \
                * math.cos(math.radians(la - lb))
            best = min(best, math.degrees(math.acos(max(-1.0, min(1.0, d)))))
    return best


# ------------------------------------------------------------------ CLI
def _load_sample(profile, idx):
    """按 profile 取第 idx 个样本（含几何）→ (y, B0, L0, meta)。"""
    import importlib
    for p in (_SPOT_COUNT, _HERE):
        if p not in sys.path:
            sys.path.insert(0, p)
    data = importlib.import_module("data")
    sc = importlib.import_module("config")
    prof = sc.profile(profile)
    s = data.load(prof, limit=idx + 1)[idx]
    return s["y"], s["B0"], s["L0"], s["sample_id"]


def main():
    import argparse
    ap = argparse.ArgumentParser(description="光变曲线 → 黑子数目与参数")
    ap.add_argument("--profile", default="d2p", choices=["d1", "d2", "d2p"])
    ap.add_argument("--idx", type=int, default=0, help="样本序号")
    ap.add_argument("--no-amortized", action="store_true")
    ap.add_argument("--refine-epochs", type=int, default=200)
    ap.add_argument("--n-max", type=int, default=3)
    ap.add_argument("--json", default="", help="把结果写到该路径")
    args = ap.parse_args()

    sys.stdout.reconfigure(encoding="utf-8", errors="replace") \
        if hasattr(sys.stdout, "reconfigure") else None
    y, B0, L0, sid = _load_sample(args.profile, args.idx)
    inv = SolarSpotInverter(profile=args.profile,
                            use_amortized=not args.no_amortized,
                            n_max=args.n_max,
                            refine_epochs=args.refine_epochs)
    out = inv.predict(y, B0, L0, return_all=True, verbose=True)

    print(f"\n样本 {sid}   profile={args.profile}")
    print(f"  数目 N={out['n']}  (count N_hat={out['n_count_hat']}, "
          f"P={out['n_conf']:.2f}, band={out['n_band']}, "
          f"ambiguous={out['n_ambiguous']})")
    print(f"  flux R²={out['flux_r2']:.3f}  chi²/dof={out['chi2_per_dof']:.2f}  "
          f"塌缩={out['collapsed']}")
    print(f"  {'#':>2} {'lon':>8} {'±':>7} {'lat':>7} {'±':>7} "
          f"{'area':>10} {'±logA':>6}  纬度可信")
    for k, s in enumerate(out["sources"], 1):
        sl = s.get("sigma_lon")
        sa = s.get("sigma_lat")
        sg = s.get("sigma_logA")
        f1 = (lambda v: f"{v:7.1f}") if sl is not None else (lambda v: "   n/a ")
        f2 = (lambda v: f"{v:7.1f}") if sa is not None else (lambda v: "   n/a ")
        f3 = (lambda v: f"{v:6.2f}") if sg is not None else (lambda v: "  n/a ")
        print(f"  {k:>2} {s['lon']:8.1f} {f1(sl)} {s['lat']:7.1f} {f2(sa)} "
              f"{s['area']:10.3e} {f3(sg)}  "
              f"{'是' if s.get('lat_determined') else '否'}")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(_clean_json(out), f, ensure_ascii=False, indent=2)
        print(f"\n✓ -> {args.json}")


if __name__ == "__main__":
    main()
