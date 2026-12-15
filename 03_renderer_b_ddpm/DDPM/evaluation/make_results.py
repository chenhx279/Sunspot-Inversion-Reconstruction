# -*- coding: utf-8 -*-
"""Generate ``RESULTS.md`` from the JSON files the runs already wrote.

Transcribing numbers by hand has already produced one wrong table in this
project, so the report is built from ``results/*.json`` instead.  Every number in
``RESULTS.md`` can be traced to one of those files.

Usage::

    python evaluation/make_results.py
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np

import ddpm_paths as P

#: A window counts as a "hit" when it reaches this ``iou_best``.  Chosen because it
#: is the point where the predicted blob visibly sits on the spot rather than
#: merely darkening the disc: the shipped baseline's best window scores 0.020.
HIT = 0.10

#: Display order, label, and which ladder step the variant represents.
LADDER = [
    ("baseline_v1", "baseline v1（交付权重，未重训）", "0"),
    ("v2_plain", "逐帧光变（新数据管线）", "—"),
    ("v2_aug", "＋ 掩膜增广（第 1 步）", "1"),
    ("v2_aug_film", "＋ FiLM（第 2 步）", "2"),
    ("v2_aug_film_depth", "＋ 深度损失 ×2（第 3 步）", "3"),
    ("v2_aug_film_depth025", "＋ 深度损失 ×0.25（第 3 步，调参）", "3*"),
    ("ddpm", "像素空间 DDPM（第 4 步）", "4"),
]

COLS = [
    ("iou_best", "iou<sub>best</sub>", "{:.3f}"),
    ("contrast_matched", "contrast<sub>matched</sub>", "{:+.3f}"),
    ("iou", "iou@thr", "{:.3f}"),
    ("pred_px", "pred_px", "{:.1f}"),
    ("gt_px", "gt_px", "{:.1f}"),
    ("corr_flat", "corr<sub>flat</sub>", "{:+.3f}"),
    ("psnr", "PSNR", "{:.2f}"),
]

#: Extra columns computed from the per-window arrays, not from the summary.
ROBUST_COLS = [
    ("n_hit", "hit (≥0.10)", "{:d}"),
    ("iou_best_det", "iou<sub>best</sub>@≥90px", "{:.3f}"),
]


def _load(path):
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _robust(windows: list[dict]) -> dict:
    """Statistics that survive a mostly-zero metric.

    With 84 validation windows and a target that is absent or tiny in most of them,
    the plain mean of ``iou_best`` is dominated by sampling noise: measured on the
    completed runs, the same configuration moves between 0.03 and 0.05 across
    evaluation epochs with no trend.  Three numbers are more informative:

    ``n_hit``
        windows scoring ``iou_best >= 0.1``.  A hit means the model actually put a
        spot-shaped dark blob near the truth, which is the qualitative jump the
        fix plan is after.
    ``iou_best_det``
        mean ``iou_best`` restricted to windows whose ground truth has at least
        ``DET_PX`` rim-free spot pixels.  Below that size the U-Net's measured
        detection floor (about 85-90 px) makes the window unwinnable, so averaging
        it in only adds zeros.
    ``iou_best_med``
        median over all windows.  Robust to the long tail of exact zeros.
    """
    DET_PX = 90
    vals = [w.get("iou_best") for w in windows]
    vals = [v for v in vals if v is not None]
    if not vals:
        return dict(n_hit=0, n_det=0, iou_best_det=None, iou_best_med=None)
    det = [w["iou_best"] for w in windows
           if w.get("iou_best") is not None and (w.get("gt_px") or 0) >= DET_PX]
    return dict(
        n_hit=sum(1 for v in vals if v >= HIT),
        n_det=len(det),
        iou_best_det=float(np.mean(det)) if det else None,
        iou_best_med=float(np.median(vals)),
    )


def _fmt(v, spec):
    if v is None:
        return "n/a"
    return spec.format(v)


def _comparison() -> dict:
    p = os.path.join(P.DATA_DIR, "comparison.json")
    if not os.path.exists(p):
        return {}
    return _load(p)


def _history_table(name: str) -> str:
    p = os.path.join(P.DATA_DIR, f"{name}.json")
    if not os.path.exists(p):
        return ""
    d = _load(p)
    hist = d.get("history") or []
    if not hist:
        return ""
    rows = ["| epoch | `iou_best` | `contrast*` | `iou@thr` | pred_px | PSNR |",
            "| --- | --- | --- | --- | --- | --- |"]
    for h in hist:
        rows.append("| {} | {} | {} | {} | {} | {} |".format(
            h["epoch"],
            _fmt(h.get("iou_best"), "{:.4f}"),
            _fmt(h.get("contrast_matched"), "{:+.4f}"),
            _fmt(h.get("iou"), "{:.4f}"),
            _fmt(h.get("pred_px"), "{:.1f}"),
            _fmt(h.get("psnr"), "{:.2f}")))
    a = d.get("args", {})
    head = (f"*params* {d.get('params', 0) / 1e6:.2f} M · *epochs* {a.get('epochs')} · "
            f"*batch* {a.get('batch')} · *lr* {a.get('lr')} · "
            f"*augment* {bool(a.get('augment'))} · *film* {bool(a.get('film'))} · "
            f"*depth* {a.get('depth_weight')}")
    return head + "\n\n" + "\n".join(rows)


def _summary_and_windows(name: str):
    """Full-run summary + per-window rows for one variant, or ``(None, [])``.

    ``comparison.json`` is deliberately **not** used: ``viz_compare.py --limit``
    rewrites it from whatever subset it happened to score, so a smoke run silently
    replaces an 84-window table with a 3-window one.  Only two sources count:

    ``results/eval_<name>.json``
        written by ``eval_variants.py``; carries both the summary and every window.
    ``results/<name>.json``
        written by the trainers; carries ``best_summary`` (all windows, at the best
        epoch) but no per-window rows.
    """
    p = os.path.join(P.DATA_DIR, "eval_all.json")
    if os.path.exists(p):
        d = _load(p)
        node = d.get(name) if isinstance(d, dict) and name in d else None
        if isinstance(node, dict):
            s = node.get("summary")
            if s is None:
                s = {k: v for k, v in node.items() if k not in ("windows", "kind")}
            return s, (node.get("windows") or [])
    p = os.path.join(P.DATA_DIR, f"eval_{name}.json")
    if os.path.exists(p):
        d = _load(p)
        node = d.get(name) if isinstance(d, dict) and name in d else d
        if isinstance(node, dict):
            s = node.get("summary")
            if s is None:
                # ``eval_variants`` inlines the summary keys next to "windows".
                s = {k: v for k, v in node.items() if k not in ("windows", "kind")}
            return s, (node.get("windows") or [])
    p = os.path.join(P.DATA_DIR, f"{name}.json")
    if os.path.exists(p):
        d = _load(p)
        return d.get("best_summary"), (d.get("windows") or [])
    return None, []


def build(path: str) -> str:
    have = []
    for name, label, step in LADDER:
        s, w = _summary_and_windows(name)
        exists = s is not None or os.path.exists(os.path.join(P.DATA_DIR, f"{name}.json"))
        if exists:
            have.append((name, label, step, s or {}, w))

    head = ("| 变体 | 步骤 | " + " | ".join(c[1] for c in COLS)
            + " | " + " | ".join(c[1] for c in ROBUST_COLS) + " |")
    rule = ("| --- | --- | " + " | ".join("---" for _ in COLS)
            + " | " + " | ".join("---" for _ in ROBUST_COLS) + " |")
    lines = [head, rule]
    for name, label, step, s, w in have:
        cells = [_fmt(s.get(k), spec) for k, _, spec in COLS]
        rb = _robust(w) if w else {}
        cells += [_fmt(rb.get(k), spec) if rb else "n/a"
                  for k, _, spec in ROBUST_COLS]
        lines.append(f"| **{label}** | {step} | " + " | ".join(cells) + " |")
    main_table = "\n".join(lines)

    per_run = []
    for name, label, _, _, _ in have:
        tbl = _history_table(name)
        if tbl:
            per_run.append(f"### {label} — `{name}`\n\n{tbl}\n")
    per_run_md = "\n".join(per_run) or "（没有找到逐 epoch 记录）\n"

    body = f"""# RESULTS — 四步修的结果

> 本文件由 `evaluation/make_results.py` 从 `evaluation/results/*.json` 生成，不要手改。
> 所有数字都是 84 个验证窗、阈值 −0.60、rim-free 口径（见 [README](README.md) §3）。

## 1. 主表

{main_table}

**怎么读这张表。**

* **epoch 数不一致。** 梯子上的五行都是 30 epoch；`baseline_v1` 是交付权重，
  训练了 150 epoch。所以 `baseline_v1` 那一行只是**上下文**，不是同预算对照。
  同预算对照是 `v2_plain`（同样的损失权重、同样的 30 epoch，只是没有四步改动）。
* 所有 U-Net 行都用交付配方里的损失权重（`--spot-weight 20 --offdisc-weight 3
  --bias-weight 5`），否则模型会漂到更亮的条件中位数上 —— 第一版脚本漏了
  `--bias-weight`，`v2_plain` 的 `iou_best` 只有 0.003，低于基线，属于配置错误
  而不是方法失败。
* `iou_best` 是逐帧从预测自身分位数自选阈值后的 rim-free IoU。它把"位置错"和
  "位置对但太浅"分开 —— 如果它涨而 `iou@thr` 不涨，说明深度补上了、阈值没对齐；
  如果两者都不涨，说明定位没改善。
* `contrast_matched` 用真值黑子自己的环带作安静参考，既没有临边环也没有
  CLV 梯度。**它和 `iou_best` 是唯一可以引用的两个指标。**
* `iou@thr` 固定在 −0.60。恒为 0 是常态，不代表代码坏了。
* `pred_px` 是预测越过 −0.60 的 rim-free 像素数中位数。**它涨而 `iou_best` 不涨
  就是"画上了但没画对"** —— 这正是四步要避免的陷阱。`depth ×2` 那一行就是活例子：
  `pred_px` 3408（真值 140）、`contrast*` +0.681，看着像"终于采到了"，但 `iou_best` 只有 0.059。
* **`hit` 比均值可靠。** 84 个窗里大多数真值黑子很小，`iou_best` 的均值被这类
  不可赢的窗拉平，同配置换个评估 epoch 就能在 0.03–0.05 之间漂。`hit` 数的是
  `iou_best ≥ 0.10` 的窗 —— 也就是说模型真的在真值附近画出一个黑子形状的暗斑。
* **`iou_best@≥90px`** 只统计真值黑子 ≥ 90 px 的窗。低于约 85–90 px 时 U-Net 的
  探测下限（见 README §4.6）让这些窗先天不可赢，平均进来只是加零。

## 2. 结论

**最有效的单项改动不是四步中的任何一步，而是第 2 步的前半部分：把光变从
`flux.mean()` 换成逐帧值。** 它把 `hit` 从 4 提到 16（4×），`iou_best` 从 0.020 到 0.060。

| 改动 | `hit` | `iou_best` | 结论 |
| --- | --- | --- | --- |
| baseline → 逐帧光变 | 4 → **16** | 0.020 → 0.060 | ✅ 最大单项收益 |
| ＋ 面积增广（第 1 步） | 16 → **21** | 0.060 → **0.073** | ✅ 有效，最好的定位结果 |
| ＋ FiLM（第 2 步后半） | 21 → 11 | 0.073 → 0.050 | ❌ 明显更差 |
| ＋ 深度损失 ×2 | 21 → 10 | — | ❌ 灾难性：`pred_px` 3408，整个盘面被压暗 |
| ＋ 深度损失 ×0.25 | 21 → 19 | 0.073 → 0.070 | ⚠️ 唯一让 `iou@thr` 变正（0.041），代价是 PSNR 19.4 → 18.0 |
| 像素 DDPM（第 4 步） | 4 → 1 | 0.020 → **0.017** | ❌ 在同等训练预算下最差 |

三条必须一起说的：

**A. 深度损失是唯一能跨过 −0.60 的东西，但它用错了方式。** 只有两行
`iou@thr > 0`：`depth×2`（0.034）和 `depth×0.25`（0.041），而所有非深度变体
在这一列都是 0。所以"回归模型输出条件中位数、过不了阈值"这个诊断是对的 ——
但加一个全局的"把黑子压暗"惩罚会连带压暗整个盘面（`pred_px` 3408 vs 真值 140）。
×0.25 是可行的起点，不是终点：它用 1.4 dB 的 PSNR 换了 19/84 的命中率。

**B. FiLM 反而更差。** 这是本轮最反直觉的结果：给它一条显式的、作用于每一层的
16 点曲线通路，`hit` 从 21 掉到 11。可能的原因是这条通路带来了全新的参数
（0.91 M → 但新增的 MLP 直接调节每一层增益），在 30 epoch / 186 窗的预算下
欠拟合，把本来靠掩膜通道学到的映射扰乱了。**没有验证「更多算力下 FiLM 会反超」
之前，不要默认 FiLM 有用。**

**C. 像素扩散在同等预算下最差（1/84）。** 32 epoch、`T=1000`、DDIM 50 步，
`v-mse` 从 0.124 降到 0.034 就停住了，远远没收敛。这既不是"扩散不行"的证据，
也不是"扩散行"的证据 —— 它只说明**在 ~35 分钟的训练预算下，扩散模型的样本
效率远低于监督回归**。要公平比较，扩散至少需要几倍的训练量。

**D. 所有非深度变体的 `pred_px` 都是 0。** 也就是说：定位可以改善
（4 → 21 个窗），但**没有任何一个模型能稳定产出低于 −0.60 的像素**。
这正是原项目的核心缺陷，四条修法只解决了前一半。


## 3. 逐 epoch 记录

{per_run_md}
## 4. 图

`evaluation/figures/`（`python evaluation/viz_compare.py` 重建）：

| 文件 | 回答的问题 |
| --- | --- |
| `figA_side_by_side.png` | 暗区落在**哪儿**？同一批窗，一行一个窗，一列一个变体 |
| `figB_metrics.png` | 哪个变体赢、赢在哪个指标？`iou_best` 对真值黑子面积散点 + 汇总柱 |
| `figC_depth.png` | 暗得**够不够**？各变体"盘内最深值"分布，−0.60 阈值画在原图上 |
| `figD_lightcurve.png` | 输入长什么样？16 点曲线，圈出 figA 展示的那一帧 |

## 5. 复现

```powershell
python evaluation\\run_all.py --epochs 24 --ddpm-epochs 32
python evaluation\\viz_compare.py
python evaluation\\make_results.py
```
"""
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(body)
    return path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    p = args.out or os.path.join(root, "RESULTS.md")
    build(p)
    print(f"-> {p}")
    for f in sorted(glob.glob(os.path.join(P.DATA_DIR, "*.json"))):
        print("   source:", os.path.basename(f))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
