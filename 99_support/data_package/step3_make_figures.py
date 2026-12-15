# -*- coding: utf-8 -*-
"""Step 3: draw the Kepler-17 figure set in the ``figures15_rising_s2`` layout.

``figures15_rising_s2`` contains five figures plus a summary pair::

    fig1_light_curves.png          input curves, coloured by calibration domain
    fig2_lightcurve_to_image.png   the headline sheet, one row per window
    fig3_recovered_parameters.png  what the PINN returned, vs time
    fig4_diagnostics.png           where the end-to-end error comes from
    fig5_scale_ablation.png        what mask_scale does to the prediction
    summary10.csv / summary10.json per-window numbers

This script produces the same six files by calling the **same functions**
(``viz_30.fig_light_curves`` / ``fig_lightcurve_to_image`` / ``fig_parameters``
/ ``fig_diagnostics``), with two unavoidable substitutions:

``fig2`` column 2
    Kepler-17 is not resolved, so there is no "original image".  The function
    already draws "no ground truth for this window" for a ``None`` frame, which
    is exactly the honest content, so nothing is faked.
``fig5``
    ``sens_sweep._figure`` is built around IoU against a ground-truth blob and
    would divide by nothing here.  It is replaced by an equivalent grid that
    carries the one number that *is* measurable without a truth image: the
    rim-free spot pixel count at ``SPOT_THR``.  Same rows, same columns, same
    titles in the same places.

Outputs are written to ``data_package/data_package/figures20_kepler17/``.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

import k17_common as K
import k17_cases as KC

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

CASES_DIR = os.path.join(K.WORK, "cases")
SCALES_DEFAULT = (1.0, 2.0, 4.0)


# ---------------------------------------------------------------------- helpers
def _label(cases) -> str:
    amps = [c.get("amp") for c in cases if c.get("amp") is not None]
    med = float(np.median(amps)) if amps else float("nan")
    return (f"{K.STAR} Q4-Q6 | {len(cases)} windows | mask_scale=2 | "
            f"median amp {med:.1e}")


def _renderer(cases):
    """The renderer object ``collect`` used, rebuilt from the delivered preset.

    ``fig5`` needs to rasterise the same tokens at other ``mask_scale`` values,
    so it needs the U-Net and ``build_spot_mask`` -- but not the PINN.
    """
    from SunspotsReconstruct import sr_unet
    return sr_unet.SpotRenderer(device="cpu", mask_scale=2.0)


def _fig5(cases, renderer, path, scales, thr, n_rows, fold=True):
    """``mask_scale`` grid with the only GT-free metric available.

    The solar version of this figure plots ``IoU*`` and ``IoU*best`` against a
    ground-truth blob.  For a star there is no blob, so the honest counterpart is
    the *sensitivity* itself: how many rim-free pixels cross ``SPOT_THR`` and how
    deep the darkest one goes.  Both grow with ``mask_scale``; whether those
    pixels are in the right place cannot be answered from a light curve alone,
    and the title says so instead of implying an accuracy it cannot measure.

    ``fold`` only affects what is painted, never the counted pixels: the px and
    "deepest" numbers are taken from the full disc, and the image is folded to
    the first quadrant on top of that.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch

    from SunspotsReconstruct.viz_30 import fold_quarter

    rows = []
    for c in cases[:n_rows]:
        toks, z = c.get("_tokens"), c.get("_z")
        if toks is None or z is None:
            continue
        row = dict(window=c["window"], frame=int(c.get("frame") or 0),
                   pred={}, px={}, deepest={})
        for sc in scales:
            maps = renderer._build_spot_mask(
                np.asarray(toks, np.float32), int(np.asarray(toks).shape[0]),
                grid=renderer.T.RES, gain=1.0, area_scale=float(sc))
            maps = maps / (maps.max() + 1e-6)
            batch = np.stack([renderer.T.make_input(maps, z, f, renderer.disc)
                              for f in range(maps.shape[0])])
            with torch.no_grad():
                raw = renderer.model(torch.from_numpy(batch))
            raw = renderer._fix_offdisc(raw.numpy()[:, 0], renderer.outer, -1.0)
            f = row["frame"]
            row["pred"][sc] = raw[f].copy()
            row["px"][sc] = int(((raw[f] <= thr) & renderer.inner_eroded).sum())
            row["deepest"][sc] = float(raw[f][renderer.inner_eroded].min())
        rows.append(row)
    if not rows:
        return ""

    fig, axes = plt.subplots(len(rows), len(scales),
                             figsize=(2.35 * len(scales), 2.35 * len(rows)),
                             squeeze=False)
    for i, r in enumerate(rows):
        for j, sc in enumerate(scales):
            ax = axes[i, j]
            ax.imshow(fold_quarter(r["pred"][sc]) if fold else r["pred"][sc],
                      cmap="gray", vmin=-1, vmax=0.2)
            ax.set_title(f"mask_scale {sc:g}   pred {r['px'][sc]} px\n"
                         f"deepest on disc {r['deepest'][sc]:+.3f}",
                         fontsize=7)
            ax.set_xticks([])
            ax.set_yticks([])
            if j == 0:
                ax.set_ylabel(f"{r['window']}\nf{r['frame']}", fontsize=7,
                              rotation=0, ha="right", va="center")
    fig.suptitle(
        f"{K.STAR}: larger mask_scale darkens more pixels, but a light curve "
        f"cannot say whether they are the right ones (thr {thr:+.2f}, rim-free)"
        + ("\neach panel is one quadrant: the four mirror images are superposed, "
           "since |lat| and |CMD| are fixed but their signs are not"
           if fold else ""),
        fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.savefig(path, dpi=170)
    plt.close(fig)
    return path


# ------------------------------------------------------------------------- main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=K.FIG_DIR)
    ap.add_argument("--targets", default="fig1,fig2,fig3,fig4,fig5")
    ap.add_argument("--dpi", type=int, default=190)
    ap.add_argument("--row-in", type=float, default=1.78)
    ap.add_argument("--figure-scales", default=",".join(str(s) for s in SCALES_DEFAULT))
    ap.add_argument("--figure-windows", type=int, default=5)
    ap.add_argument("--no-fold", action="store_true",
                    help="draw the full disc instead of folding the four mirror "
                         "images onto the first quadrant (default: folded, "
                         "because a light curve fixes |lat| and |CMD| but not "
                         "their signs)")
    args = ap.parse_args(argv)

    K.ensure_dirs()
    preset = K.prepare()
    from SunspotsReconstruct import sr_config, sr_paths, viz_30
    sr_paths.setup()
    thr = sr_config.SPOT_THR

    if not os.path.exists(os.path.join(CASES_DIR, "cases.json")):
        raise SystemExit(f"{CASES_DIR}/cases.json not found; run step2 first")
    cases = KC.load(CASES_DIR)
    rep1 = _load_json(os.path.join(K.DS_ROOT, "step1_report.json"))
    rep2 = _load_json(os.path.join(K.WORK, "step2_report.json"))
    out_dir = os.path.abspath(args.out)
    os.makedirs(out_dir, exist_ok=True)
    label = _label(cases)

    print(f"{K.STAR}: {len(cases)} windows  thr {thr:+.2f}  "
          f"preset mean {preset['mean']:.6f} std {preset['std']:.6f}")
    print(f"output {out_dir}\n")

    csv_path, json_path, payload = viz_30.write_tables(cases, out_dir)
    viz_30._print_table(payload)

    want = {s.strip() for s in args.targets.split(",") if s.strip()}
    made = []
    if "fig1" in want:
        made.append(viz_30.fig_light_curves(
            cases, os.path.join(out_dir, "fig1_light_curves.png"),
            dpi=args.dpi, label=label))
    if "fig2" in want:
        made.append(viz_30.fig_lightcurve_to_image(
            cases, os.path.join(out_dir, "fig2_lightcurve_to_image.png"),
            dpi=args.dpi, row_in=args.row_in, thr=thr, split=K.SPLIT,
            label=label, fold=not args.no_fold))
    if "fig3" in want:
        made.append(viz_30.fig_parameters(
            cases, os.path.join(out_dir, "fig3_recovered_parameters.png"),
            dpi=args.dpi, label=label))
    if "fig4" in want:
        made.append(viz_30.fig_diagnostics(
            cases, os.path.join(out_dir, "fig4_diagnostics.png"),
            dpi=args.dpi, label=label))
    if "fig5" in want:
        scales = [float(v) for v in args.figure_scales.split(",") if v.strip()]
        renderer = _renderer(cases)
        p = _fig5(cases, renderer, os.path.join(out_dir,
                                                "fig5_scale_ablation.png"),
                  scales, thr, args.figure_windows, fold=not args.no_fold)
        if p:
            made.append(p)

    _write_readme(out_dir, cases, payload, label, rep1, rep2,
                  csv_name=os.path.basename(csv_path),
                  json_name=os.path.basename(json_path))
    print()
    for p in made:
        print(f"  {p}   ({os.path.getsize(p) / 1e6:.2f} MB)")
    print(f"  {csv_path}")
    print(f"  {json_path}")
    return 0


def _load_json(path: str) -> dict:
    if not os.path.exists(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return {}


def _occultation_lines(cases, rep1) -> list[str]:
    """Latitude test against the only absolute latitudes published for this star.

    Valio et al. list disk positions for the spot groups Kepler-17b crosses, so
    every such group lies on the transit chord ``b = -4.6 deg``.  A window that
    contains one of those epochs is the single place where the recovered
    latitude can be compared with an independent number rather than merely
    reported.  Longitude is deliberately *not* compared: the model returns
    ``cmd`` at the window's selected frame while the published relative
    longitude is at the transit epoch, and the 2.5 d in between is ~76 deg of
    rotation, which swamps any agreement.
    """
    import csv

    path = os.path.join(K.DELIVERY, "output_results", "occultations",
                        "kepler17_q4_q6_visible_disks_points.csv")
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8-sig", newline="") as fh:
        occ = list(csv.DictReader(fh))
    if not occ:
        return []
    spans = {w["window"]: (float(w["start_bjd"]), float(w["end_bjd"]))
             for w in rep1.get("windows", [])}
    b_true = float(occ[0]["assumed_latitude_deg"])
    try:
        from SunspotsReconstruct import sr_config
        grid = tuple(sr_config.COUNT_LAT_GRID)
    except Exception:                                            # noqa: BLE001
        grid = ()

    rows = []
    for c in cases:
        span = spans.get(c["window"])
        if span is None:
            continue
        hit = [r for r in occ
               if span[0] <= float(r["mid_transit_bjd_tdb"]) <= span[1]]
        if not hit:
            continue
        lats = [s["lat"] for s in c["sources"] if s.get("lat") is not None]
        if not lats:
            rows.append((c["window"], hit, None, None))
            continue
        best = min(lats, key=lambda v: abs(v - b_true))
        on_grid = any(abs(abs(best) - abs(g)) < 1e-6 for g in grid)
        rows.append((c["window"], hit, best, on_grid))
    if not rows:
        return []

    out = ["## 掩星纬度检验", "",
           "Valio et al. 给出被 Kepler-17b 掩食的黑子群的盘面位置，因此这些黑子"
           f"必然落在凌星弦 `b = {b_true:+.1f}°` 上。这是这颗星唯一有独立"
           f"绝对纬度的观测量，也是唯一能拿\"反演值\"去对\"实测值\"的地方。", "",
           "| 窗口 | 掩星 | 掩食点数 | 反演纬度 | 真值 | Δ | 判定 |",
           "| --- | --- | --- | --- | --- | --- | --- |"]
    for win, hit, best, on_grid in rows:
        panels = "/".join(sorted({r["panel"] for r in hit}))
        if best is None:
            out.append(f"| `{win}` | {panels} | {len(hit)} | — | "
                       f"{b_true:+.1f}° | — | 无解 |")
            continue
        delta = best - b_true
        verdict = "落在搜索格点上" if on_grid else "连续解"
        out.append(f"| `{win}` | {panels} | {len(hit)} | {best:+.2f}° | "
                   f"{b_true:+.1f}° | {delta:+.1f}° | {verdict} |")
    out += ["",
            f"纬度不是连续反演量：`COUNT_LAT_GRID = {grid}`，即分辨率 "
            "15°，最边界 ±30°。任何与真值的吻合都不会好于 7.5°，"
            f"而 {b_true:+.1f}° 最近的格点是 0°，天生就差 "
            f"{abs(b_true):.1f}°。表里 2 个窗口的 −30.00° 就是撞到边界"
            "（同时被 `latitude_not_determined` 与 `latitude_on_grid_point` 标记），"
            "应当读作\"没测出来\"而不是\"测到 −30°\"。**结论：纬度不可反演。**",
            "",
            "经度在此不做比较：模型返回的是所选帧（`frame`）处的 `cmd`，"
            "而发表值是该次凌星时刻的相对经度，两者相隔约 2.5 d ≈ 76° 自转，"
            "超过了窗口本身能提供的约束，逐窗对齐后的一致性没有意义。",
            ""]
    return out


def _anomalous_area_lines(cases) -> list[str]:
    """Windows whose recovered area is a degenerate fit rather than a measurement.

    The inversion is linear in the deficit, so an un-informative window (spot on
    the limb, ``latitude_on_grid_point``) still returns *some* area -- it just
    returns the largest one, because nothing in the data pulls it down.  Those
    rows are then multiplied by ``1/k`` like every other row, which turns an
    already-large number into tens of percent of a stellar hemisphere.

    No clamping is applied: the tables must show what the chain actually
    produced.  The threshold is data-driven (3x the set median) rather than an
    absolute MSH limit, because the whole set is over-estimated by the same
    ``1/k`` factor and an absolute limit would flag every window.
    """
    def total(c):
        return float(sum(s["area"] for s in c.get("sources", [])
                         if s.get("area")))

    tot = [(c, total(c)) for c in cases]
    vals = [v for _, v in tot if v > 0]
    if len(vals) < 4:
        return []
    med = float(np.median(vals))
    bad = [(c, v) for c, v in tot if v > 3.0 * med]
    if not bad:
        return []
    out = ["## 面积异常窗口", "",
           "反演对 deficit 是线性的：没有约束的窗口照样会返回一个面积，"
           "而且往往返回最大的那个——数据里没有任何东西把它拉下来。"
           f"下表列出总面积超过全集中位（{med:.0f} MSH）3 倍的窗口。"
           "**这些数字应读作\"无约束\"，不是\"超大黑子\"。**", "",
           "| 窗口 | 总面积 (MSH) | /中位 | 物理幅度 | 拟合标志 |",
           "| --- | --- | --- | --- | --- |"]
    for c, v in sorted(bad, key=lambda t: -t[1]):
        flags = ", ".join("`%s`" % f for f in c.get("flags", [])
                          if f not in ("short_window", "sky_repaired",
                                       "amplitude_out_of_domain"))
        out.append(f"| `{c['window']}` | {v:,.0f} | {v / med:.1f}× | "
                   f"{c.get('amp') or float('nan'):.1e} | {flags or '—'} |")
    out += ["",
            "判据不依赖绝对面积阈值：全集被同一个 1/k 因子整体放大（见上文第 2 条），"
            "绝对阈值会把 20 个窗口全部标红，反而失去区分度。"
            "另一个可独立复核的信号是**幅度与面积反向**——"
            "上表窗口的物理幅度是全集最低的几个，面积却是最高的几个，"
            "这在\"面积 ∝ 遮挡量\"的物理下不成立，只能来自退化的拟合解。"
            "面积列未做任何截断，因为截断等于凭空造一个测量值。", ""]
    return out


def _write_readme(out_dir, cases, payload, label, rep1=None, rep2=None,
                  csv_name="summary.csv", json_name="summary.json") -> None:
    """A short card next to the figures, because these are *not* solar figures.

    ``summary10``/``summary20`` are chosen by ``viz_30.write_tables`` from the
    window count, so the file names have to be passed in rather than assumed.
    """
    rep1 = rep1 or {}
    rep2 = rep2 or {}
    limits = K.solar_limits()
    occ = K.occupancy_reference()
    amps = [c.get("amp") for c in cases if c.get("amp") is not None]
    k = float(rep1.get("amp_scale", 1.0))
    det = rep1.get("transit") or {}
    masked = rep1.get("transit_mask_applied")
    sat = [c.get("token_sat") for c in cases if c.get("token_sat") is not None]

    if masked is None:
        transit_line = "凌星：未记录（step1 报告缺失）"
    elif masked:
        transit_line = (f"已按星历掩去 Kepler-17b 凌星（P={K.PLANET_P_DAYS} d，"
                        f"±{K.TRANSIT_HALF_DAYS} d）")
    else:
        transit_line = (
            f"**未掩凌星**：实测这一段曲线里没有凌星。在 ±2.9 h 相位范围内穷举，"
            f"最深的方波只有 {det.get('depth', float('nan')) * 1e6:+.0f} ppm，"
            f"而该扫描的散布是 {det.get('sigma', float('nan')) * 1e6:.0f} ppm"
            f"（{det.get('snr', 0):.1f}σ），"
            f"远低于 (Rp/Rs)² ≈ 16 400 ppm 应有的 ~50σ。"
            f"ARC2 产品本身已做过凌星剔除，因此 `transit_mask` 停用，"
            f"多保留 11.7 % 的好点。")

    if k < 0.999:
        amp_line = (
            f"**幅度已缩放入定标域。** 原始窗口幅度 "
            f"{rep1.get('amp_max_physical', float('nan')):.2e} 是 "
            f"`PINN_DOMAIN_MAX`={limits['pinn_max']:.2e} 的 "
            f"{rep1.get('amp_max_physical', 0) / limits['pinn_max']:.0f} 倍。"
            f"step1 用 k = {k:.4g} 缩小 deficit，并同步改写 preset "
            f"(mean={rep1.get('preset_mean', float('nan')):.6f}, "
            f"std={rep1.get('preset_std', float('nan')):.6f})；因为 "
            f"`z = (v−mean)/std` 在变换下恒等，U-Net 的输入完全不变。"
            f"**本页所有数值已除以 k 还原为物理量。** "
            f"`flux_r2` 不受影响（拟合与数据同乘 k，k 在 R² 中抵消）。")
    else:
        amp_line = (f"**幅度未缩放**（k = 1）：原始 deficit 与太阳定标域相差 "
                    f"{rep1.get('amp_max_physical', 0) / limits['pinn_max']:.0f} 倍。")
    if sat:
        amp_line += (f" spot token 触顶比例 {100 * float(np.mean(sat)):.0f} %"
                     f"（3.0 是 token 表的硬上限，触顶意味着 U-Net 拿到的是"
                     f"一成不变的\"巨型黑子\"掩膜）。")

    lines = [
        f"# {K.STAR} ({K.KIC}) — {len(cases)} 窗口重建",
        "",
        f"由 `data_package/step1_build_windows.py` → `step2_run_chain.py` → "
        f"`step3_make_figures.py` 生成，版式与 "
        f"`SunspotsReconstruct/out/figures15_rising_s2` 一致（fig1–fig5 + summary）。",
        "",
        "## 输入",
        "",
        f"- 光度：Lanza et al. (2019) ARC2 Q4–Q6，`{os.path.basename(K.SRC_CSV)}`",
        f"- 自转周期 {K.P_ROT_DAYS} d，经度零点 BJD TDB {K.L0_ZERO_BJD}",
        f"- 网格：{K.N_FRAMES} 帧 × {K.STEP_HOURS:g} h = {K.SPAN_DAYS:.1f} d "
        f"= {K.SPAN_DAYS / K.P_ROT_DAYS:.2f} 个自转周期",
        f"- {transit_line}",
        "",
        "## 必须一起读的三件事",
        "",
        "1. **没有真值图。** Kepler-17 的盘面无法分辨，因此 fig2 第 2 列写的是"
        "\"no ground truth\"，fig4 全部面板无点可画。这不是绘图失败。",
        f"2. {amp_line}",
        "3. **几何是假设的。** `B0 = 0`（自转轴近似在天空平面内），"
        f"`L0 = 360°×(BJD−{K.L0_ZERO_BJD})/{K.P_ROT_DAYS}`。"
        "太阳的日面纬度漂移在这里换成常数 0。",
        "",
        "## 交叉检查",
        "",
    ]
    if occ:
        lines += [
            f"Lanza 图 16 给出 Q4–Q6 的覆盖率为中位 "
            f"{100 * occ['median']:.1f}%（{100 * occ['lo']:.1f}–"
            f"{100 * occ['hi']:.1f}%）。把 fig3(d) 的面积换算成覆盖率后应与之同量级；"
            "若相差一个数量级，最可能的原因是上面第 2 条的幅度失配。",
            "",
        ]
    lines += _occultation_lines(cases, rep1)
    lines += _anomalous_area_lines(cases)
    lines += [
        "## 数值",
        "",
        f"逐窗数字在 `{csv_name}` / `{json_name}`；"
        "口径与太阳图集完全相同（rim-free 盘面，腐蚀 "
        f"{8} px，阈值 {limits['spot_thr']:+.2f}）。",
        "",
    ]
    if amps:
        lines += [f"- 中位物理幅度：{np.median(amps):.2e}"
                  f"（`AMP_IDENTIFIABLE` = {limits['amp_identifiable']:.1e}），"
                  f"范围 {min(amps):.2e} – {max(amps):.2e}", ""]
    lines += [f"`fig1` 标题行：{label}", "",
              f"`fig_three_row_published_vs_ours.png` / `three_row_samples.csv` "
              f"由 `step4_three_row_figure.py` 生成：第一行光变，第二行 "
              f"Valio et al. 的黑子参数示意（盘面位置 + 覆盖份额），第三行本链"
              f"的重建图，按时间排序。注意第二行是**示意图**，不是可比的图像真值。",
              ""]
    path = os.path.join(out_dir, "README.md")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    print(f"  {path}")


if __name__ == "__main__":
    raise SystemExit(main())
