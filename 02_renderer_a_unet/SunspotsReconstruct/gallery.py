# -*- coding: utf-8 -*-
"""Build a self-contained HTML contact sheet for every figure set.

The figure sets live in sibling folders and each one is 5 PNGs; comparing them
means opening 25 tabs.  This writes one page with every set side by side, plus
the honest-metric table so the pictures are never read without the numbers.

Run after any ``viz_30`` / ``sens_sweep`` run::

    python -m SunspotsReconstruct.gallery
"""
from __future__ import annotations

import argparse
import html
import json
import os

#: (folder, summary filename, heading, one-line reading)
SETS = [
    ("figures30", "summary30.json",
     "2024 峰期 · 30 窗 · mask_scale=1（基线）",
     "validation split，模型未见。真值黑子最大的一组分。"),
    ("figures30_s2", "summary30.json",
     "2024 峰期 · 30 窗 · mask_scale=2（敏感性对照）",
     "同一批窗、同一份权重，只改推理期掩膜面积。"),
    ("figures15_rising", "summary15.json",
     "第 25 周上升段 · 15 窗 · mask_scale=1（基线）",
     "低活动但有黑子。落在 U-Net 的 training split 里，属样本内。"),
    ("figures15_rising_s2", "summary15.json",
     "第 25 周上升段 · 15 窗 · mask_scale=2（敏感性对照）",
     "样本内都采不到，说明不是泛化问题。"),
    ("figures15_trough", "summary15.json",
     "2020 极小期 · 15 窗 · mask_scale=1（负对照）",
     "太阳上没有可分辨黑子；用来检查模型会不会凭空捏造。"),
    ("figures15_trough_s2", "summary15.json",
     "2020 极小期 · 15 窗 · mask_scale=2（负对照 + 对照）",
     "三个 scale 的 pred_px 全为 0 —— 放大掩膜也不会无中生有。"),
]

FIGS = [
    ("fig1_light_curves.png", "图 1 · 输入光变曲线"),
    ("fig2_lightcurve_to_image.png", "图 2 · 光变曲线窗口 / 原始图 / 重建图 / 送入 U-Net 的 spotmap"),
    ("fig3_recovered_parameters.png", "图 3 · PINN 反演出的黑子参数"),
    ("fig4_diagnostics.png", "图 4 · 诊断（含 corr 与自身 null 的对照）"),
    ("fig5_scale_ablation.png", "图 5 · mask_scale 消融（真值 / 1 / 2 / 4）"),
]

#: Keys read out of the summary json, in display order.  ``None`` means "compute
#: it from the rows" -- the trough set has no scorable GT spot at all, so the
#: contrast fields are legitimately missing and must print as n/a.
FIELDS = [
    ("n_windows", "窗数", ""),
    ("gt_px_median", "真值黑子 px 中位", ""),
    ("pred_px_median", "预测黑子 px 中位", ""),
    ("contrast_matched_mean", "contrast<sub>matched</sub>", "+"),
    ("iou_best_mean", "iou<sub>best</sub>", ""),
    ("corr_flat_mean", "corr<sub>flat</sub>", "+"),
    ("corr_null_mean", "corr<sub>null</sub>", "+"),
    ("iou_upstream_mean", "上游 IoU（勿引用）", ""),
    ("flux_r2_mean", "光变拟合 R²", ""),
]


def _fmt(v, nd=3, sign=""):
    if v is None:
        return "n/a"
    if isinstance(v, int):
        return str(v)
    return f"{v:{sign}.{nd}f}"


def _row(name, data):
    cells = []
    for key, _, sign in FIELDS:
        v = data.get(key)
        nd = 0 if key in ("n_windows",) else (1 if "px_median" in key else 3)
        cells.append(f"<td>{html.escape(_fmt(v, nd, sign))}</td>")
    return f"<th scope='row'>{html.escape(name)}</th>" + "".join(cells)


def _nav_label(title: str) -> str:
    """``"2024 峰期 · 30 窗 · mask_scale=2（敏感性对照）"`` -> ``"2024 峰期 ×2"``."""
    parts = [p.strip() for p in title.split("·")]
    regime = parts[0]
    scale = next((p.split("=")[-1].split("（")[0] for p in parts
                  if "mask_scale" in p), "1")
    return f"{regime} ×{scale}"


def build(out_dir: str, path: str) -> str:
    sections, rows = [], []
    for folder, summary, title, note in SETS:
        d = os.path.join(out_dir, folder)
        if not os.path.isdir(d):
            continue
        jp = os.path.join(d, summary)
        data = {}
        if os.path.exists(jp):
            with open(jp, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            rows.append(_row(folder, data))
        cards = []
        for fn, cap in FIGS:
            if not os.path.exists(os.path.join(d, fn)):
                continue
            cards.append(
                f"<figure><a href='{folder}/{fn}' target='_blank'>"
                f"<img src='{folder}/{fn}' loading='lazy' alt='{html.escape(cap)}'>"
                f"</a><figcaption>{html.escape(cap)}</figcaption></figure>")
        sections.append(
            f"<section id='{folder}'><h2>{html.escape(title)}</h2>"
            f"<p class='note'>{html.escape(note)}</p>"
            f"<div class='grid'>{''.join(cards)}</div></section>")

    head = "".join(f"<th>{html.escape(lbl, quote=False)}</th>"
                   for _, lbl, _ in FIELDS)
    body = f"""<!doctype html><html lang="zh"><head><meta charset="utf-8">
<title>SunspotsReconstruct — 图集</title>
<style>
:root {{ color-scheme: light dark; }}
body {{ font-family: "Segoe UI", "Microsoft YaHei", system-ui, sans-serif;
        margin: 0 auto; max-width: 1500px; padding: 24px 20px 80px;
        background: #14161a; color: #e6e8eb; }}
h1 {{ font-size: 22px; margin: 0 0 4px; }}
h2 {{ font-size: 17px; margin: 44px 0 2px; border-left: 4px solid #4a9eff;
      padding-left: 10px; }}
.sub {{ color: #9aa3ad; font-size: 13px; margin: 0 0 18px; }}
.note {{ color: #9aa3ad; font-size: 13px; margin: 6px 0 14px; }}
nav {{ font-size: 13px; margin: 14px 0 6px; }}
nav a {{ color: #6cb6ff; text-decoration: none; margin-right: 14px; }}
nav a:hover {{ text-decoration: underline; }}
table {{ border-collapse: collapse; font-size: 12.5px; margin: 10px 0 6px;
         width: 100%; }}
th, td {{ border-bottom: 1px solid #2a2f36; padding: 6px 8px;
          text-align: right; white-space: nowrap; }}
thead th {{ color: #9aa3ad; font-weight: 600; text-align: right; }}
tbody th {{ text-align: left; font-weight: 600; color: #cdd3da; }}
tbody tr:hover {{ background: #1b1f25; }}
.grid {{ display: grid; grid-template-columns: repeat(auto-fit,
         minmax(460px, 1fr)); gap: 18px; }}
figure {{ margin: 0; background: #1b1f25; border: 1px solid #262c34;
          border-radius: 8px; padding: 10px; }}
figure img {{ width: 100%; height: auto; display: block; border-radius: 4px;
              background: #fff; }}
figcaption {{ font-size: 12px; color: #9aa3ad; margin-top: 8px; }}
.warn {{ border-left: 3px solid #e0a030; padding: 8px 12px; font-size: 13px;
         background: #221d12; color: #dcb877; margin: 18px 0; }}
</style></head><body>
<h1>SunspotsReconstruct — 光变曲线 → 黑子参数 → 日面重建图</h1>
<p class="sub">六个图集：三个活动期 × 两个 <code>mask_scale</code>。
每集 5 张图，点开可看原图。</p>

<nav>{''.join(f"<a href='#{f}'>{html.escape(_nav_label(t))}</a>"
                for f, _, t, _ in SETS if os.path.isdir(os.path.join(out_dir, f)))}</nav>

<div class="warn"><b>读数须知。</b>上游 <code>frame_metrics</code> 的 IoU / contrast
含临边环，而临边环是 U-Net 唯一会走到底阈值以下的地方，所以那一列量的是"临边环画得像不像"。
只看 <code>contrast<sub>matched</sub></code>、<code>iou<sub>best</sub></code>，以及
<code>corr<sub>flat</sub> − corr<sub>null</sub></code>（跨窗 null 本身就有 +0.29…+0.37）。</div>

<table><thead><tr><th>图集</th>{head}</tr></thead>
<tbody>{''.join(rows)}</tbody></table>

{''.join(sections)}
</body></html>"""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(body)
    return path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", default="",
                    help="folder holding the figure sets (defaults to ./out)")
    ap.add_argument("--page", default="gallery.html")
    args = ap.parse_args(argv)
    here = os.path.dirname(os.path.abspath(__file__))
    out_dir = args.out_dir or os.path.join(here, "out")
    page = args.page if os.path.isabs(args.page) else os.path.join(out_dir,
                                                                   args.page)
    p = build(out_dir, page)
    print(f"-> {p}  ({os.path.getsize(p) / 1e3:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
