# -*- coding: utf-8 -*-
"""
export_spot_params.py —— 黑子参数 → sunspot_Sora 的 46 维 token CSV
==================================================================
输出与对端 `spot_params/spot_params_tokens.csv` 完全同构::

    <out>/spot_params_tokens.csv     47 列 = timestamp + 46（UTF-8 BOM）
    <out>/norm_stats.json            归一化常数与口径说明

两种来源（--source）
--------------------
truth : 直接用 `lightcurve.csv` 的真值列（dom_* / a_total / n_groups），逐帧。
        · lon = CMD = wrap180(Λ − L0)，Λ = 2·L0 − dom_lon（本项目真值口径修正）
        · A_spot_msh = a_total × 5e5 / μ_dom
        用于校验桥接是否正确、以及给对端做「真值条件」的对照实验。

pinn  : 端到端主路径。读 `sora_export/**/brightness/L16-S8/*.npz` 的每个窗口，
        把 z-score 通量还原成本项目的亏损口径，交给 PINN 反演，
        逐帧取 (cmd, lat, A_spot_msh) 写 token。
        ⚠️ 只写 μ > mu_min 的源（见 pipeline.to_sora_condition 的说明），
           因此某些窗（尤其 parametric 族给出背面解时）token 全 0。

用法
----
    python -m sora_bridge.export_spot_params --source truth --out sora_export
    python -m sora_bridge.export_spot_params --source pinn  --out sora_export
    python -m sora_bridge.export_spot_params --source pinn --ckpt <weight>
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _ROOT)

from sora_bridge import format as F   # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

LC_CSV = os.path.join(_ROOT, "solar_dataset", "processed", "08_lightcurve",
                      "lightcurve.csv")
PINN_DIR = os.path.join(_ROOT, "solar_dataset", "pinn_lc")


def _token_header(n_max=F.SPOT_N_MAX):
    cols = ["timestamp", "n_groups"]
    for k in range(1, n_max + 1):
        for f in F.SPOT_FIELDS:
            cols.append(f"g{k:02d}_{f}")
    return cols


def write_csv(path, rows, n_max=F.SPOT_N_MAX):
    """rows: [(ts, token(46)), ...]。写 UTF-8-BOM，与对端一致。"""
    cols = _token_header(n_max)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for ts, tok in rows:
            tok = np.asarray(tok, np.float32).reshape(-1)
            assert tok.size == 1 + 3 * n_max, tok.size
            w.writerow([ts] + [f"{float(v):.10g}" for v in tok])
    return len(rows)


def write_norm_stats(path, extra=None):
    d = dict(
        parameterization="1 + 3*N per frame (n_groups + per-group lon/lat/A_spot_msh)",
        N_MAX=F.SPOT_N_MAX,
        per_spot_fields=list(F.SPOT_FIELDS),
        area_unit=("MSH (1e-6 solar hemisphere); de-projected true area "
                   "sum(pixel_area/mu), independent of disk position"),
        tokens_per_frame=F.SPOT_TOKEN_DIM,
        p99_A_spot_msh=F.P99_A_SPOT_MSH,
        transform=dict(
            n_groups=f"log1p(min(x,{F.SPOT_N_MAX}))/log1p({F.SPOT_N_MAX}), clipped [0,1]",
            lon="x/90, clipped [-1,1] (signed; Stonyhurst/CMD, west positive)",
            lat="x/90, clipped [-1,1] (signed)",
            A_spot_msh="sqrt(x)/sqrt(p99_A_spot_msh), clipped [0,3]",
            padding="0 for all fields"),
        spot_sorting="A_spot_msh descending; empty slots all zeros; "
                     "validity flag = A_spot_msh > 0",
        converter="本项目 sora_bridge/export_spot_params.py",
        area_conversion="A_msh = a_frac * 5e5 / mu  "
                        "(a_frac 为本项目『全群阈值像素计数/日面』)",
        lon_conversion="lon = wrap180(Lambda - L0)   "
                       "(Lambda 为共转经度；真值取 Lambda = 2*L0 - dom_lon)",
    )
    if extra:
        d.update(extra)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, indent=2)


def _fnum(v, default=float("nan")):
    """CSV 字段 → float；空串 / 'nan' / 无法解析 → default。"""
    try:
        if v is None or str(v).strip() == "":
            return float(default)
        return float(v)
    except (TypeError, ValueError):
        return float(default)


# ------------------------------------------------------------------ truth
def export_truth(outdir, mu_fallback=0.75):
    rows, skipped = [], 0
    n_nospot = 0
    with open(LC_CSV, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            ts = F.ts_from_trec(r["T_REC"])
            L0 = _fnum(r.get("L0"))
            if not np.isfinite(L0):
                skipped += 1          # L0 缺失则连几何都没有，只能丢
                continue
            ng = int(_fnum(r.get("n_groups"), 0.0))
            a_tot = _fnum(r.get("a_total"), 0.0)
            if not np.isfinite(a_tot):
                a_tot = 0.0
            mu = _fnum(r.get("mu_dom"), mu_fallback)
            if not np.isfinite(mu) or mu <= 0:
                mu = mu_fallback
            # 真值经度口径修正：Λ = 2·L0 − dom_lon；再转 Stonyhurst
            groups = []
            if ng > 0:
                dom_lon = _fnum(r.get("dom_lon"))
                dom_lat = _fnum(r.get("dom_lat"))
                if np.isfinite(dom_lon) and np.isfinite(dom_lat):
                    lam = (2.0 * L0 - dom_lon) % 360.0
                    cmd = float(F.carr_to_cmd(lam, L0))
                    a_msh = float(F.frac_to_msh(max(a_tot, 0.0), mu))
                    if a_msh > 0:
                        groups.append(dict(lon=cmd, lat=dom_lat,
                                           A_spot_msh=a_msh))
            else:
                n_nospot += 1          # 无黑子帧：token 全零
            rows.append((ts, F.frame_token(groups, n_groups=ng)))
    rows.sort(key=lambda z: z[0])
    p = os.path.join(outdir, "spot_params_tokens.csv")
    n = write_csv(p, rows)
    write_norm_stats(os.path.join(outdir, "norm_stats.json"),
                     dict(source="truth (lightcurve.csv)",
                          n_frames=n, n_skipped=skipped,
                          n_nospot_frames=n_nospot,
                          mu_source="mu_dom；空/无效时回退 %.2f" % mu_fallback))
    print(f"[truth] 写出 {n} 帧 → {p}")
    print(f"  其中无黑子（token 全零）{n_nospot} 帧；因 L0 缺失丢弃 {skipped} 帧")
    return n


# ------------------------------------------------------------------ pinn
def export_pinn(outdir, ckpt=None, mu_min=0.10, limit=0):
    sys.path.insert(0, PINN_DIR)
    sys.path.insert(0, os.path.join(_ROOT, "spot_count"))
    import importlib
    pipeline = importlib.import_module("pipeline")
    data_mod = importlib.import_module("data")

    stats_p = os.path.join(outdir, "stats.json")
    if not os.path.exists(stats_p):
        raise SystemExit(f"缺少 {stats_p}；请先跑 export_dataset")
    st = json.load(open(stats_p, encoding="utf-8"))
    mean, std = float(st["mean"]), float(st["std"])
    W, S = int(st["window"]), int(st["stride"])

    inv = pipeline.SolarSpotInverter(profile="d1", use_amortized=True,
                                     refine_epochs=200, ckpt=ckpt)
    print(f"[pinn] 权重={os.path.basename(inv.amort.ckpt) if inv.amort else '未使用'}"
          f"  μ_min={mu_min}")

    npz_files = []
    for split in ("training", "validation"):
        d = os.path.join(outdir, split, "brightness", f"L{W}-S{S}")
        if os.path.isdir(d):
            npz_files += [(split, os.path.join(d, f))
                          for f in sorted(os.listdir(d)) if f.endswith(".npz")]
    if limit:
        npz_files = npz_files[:limit]
    print(f"[pinn] 待处理窗口 {len(npz_files)}")

    rows = {}
    n_vis = n_zero = n_err = 0
    for i, (split, p) in enumerate(npz_files):
        z = np.load(p, allow_pickle=True)
        zf = np.asarray(z["data"], float)
        ts_list = [str(t) for t in z["timestamps"]]
        # 还原成本项目亏损口径：z = (−dF − mean)/std  ⇒  dF = −(z·std + mean)
        dF = -(zf * std + mean)

        try:
            B0, L0 = data_mod.geom_from_trec([F.ts_to_trec(t) for t in ts_list])
        except Exception as e:
            print(f"  [warn] 几何失败 {os.path.basename(p)}: {e}")
            n_err += 1
            continue
        try:
            out = inv.predict(dF, B0, L0, return_all=True)
            c = inv.to_sora_condition(dF, B0, L0, out=out, flux_z=(mean, std),
                                      mu_min=mu_min)
        except Exception as e:
            print(f"  [warn] 推理失败 {os.path.basename(p)}: {e}")
            n_err += 1
            continue

        toks = c["tokens"]
        if c.get("n_written", 0) > 0:
            n_vis += 1
        else:
            n_zero += 1
        # 同一 timestamp 可能被多个重叠窗覆盖 → 保留首次（stride<S 会重叠）
        for ti, ts in enumerate(ts_list):
            if ts not in rows:
                rows[ts] = toks[ti]
        if (i + 1) % 20 == 0:
            print(f"  {i+1}/{len(npz_files)}  可见源窗 {n_vis}  零token窗 {n_zero}",
                  flush=True)

    items = sorted(rows.items())
    p = os.path.join(outdir, "spot_params_tokens.csv")
    n = write_csv(p, items)
    frac_zero = 100.0 * n_zero / max(len(npz_files), 1)
    write_norm_stats(os.path.join(outdir, "norm_stats.json"),
                     dict(source="pinn (SolarSpotInverter)",
                          n_frames=n, n_windows=len(npz_files),
                          n_windows_with_token=n_vis,
                          n_windows_zero_token=n_zero,
                          zero_token_frac=round(frac_zero, 2),
                          n_errors=n_err, mu_min=mu_min, snr_min=3.0,
                          ckpt=os.path.basename(inv.amort.ckpt)
                          if inv.amort else None))
    print(f"[pinn] 写出 {n} 帧 → {p}")
    print(f"  窗口：总数 {len(npz_files)}，有黑子 token {n_vis}，"
          f"token 全零 {n_zero} ({frac_zero:.1f}%)，失败 {n_err}")
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="truth", choices=["truth", "pinn"])
    ap.add_argument("--out", default=os.path.join(_ROOT, "sora_export"))
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--mu-min", type=float, default=0.10)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--mu-fallback", type=float, default=0.75,
                    help="真值模式 μ_dom 无效时的回退值（实测中位 0.73）")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.source == "truth":
        export_truth(a.out, mu_fallback=a.mu_fallback)
    else:
        export_pinn(a.out, ckpt=a.ckpt, mu_min=a.mu_min, limit=a.limit)


if __name__ == "__main__":
    main()
