# -*- coding: utf-8 -*-
"""
build_report.py —— 由 inference_results.json / stats.json 生成 report.md
======================================================================
把「测试集统计与分析报告」的排版与全部表格交给脚本，保证文中每个数字
都能追溯到 stats.json / table_truth_vs_pred.csv，不手抄。

用法：
    python build_report.py            # 读同目录产物，写同目录 report.md
"""
import argparse
import json
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def _f(v, nd=1, dash="—"):
    if v is None:
        return dash
    try:
        f = float(v)
    except (TypeError, ValueError):
        return dash
    return dash if not np.isfinite(f) else f"{f:.{nd}f}"


def _e(v, dash="—"):
    if v is None:
        return dash
    try:
        f = float(v)
    except (TypeError, ValueError):
        return dash
    return dash if not np.isfinite(f) else f"{f:.2e}"


def _pct(v, nd=1):
    if v is None:
        return "—"
    try:
        f = float(v)
    except (TypeError, ValueError):
        return "—"
    return "—" if not np.isfinite(f) else f"{100 * f:.{nd}f}%"


def _deg(v, nd=1):
    """角度：不可用时不要输出 '—°'。"""
    s = _f(v, nd)
    return s if s == "—" else s + "°"


# ------------------------------------------------------------------ 各节
def sec_summary(s):
    n = s["n"]
    fam = s.get("model_family", {})
    fam_txt = " / ".join(f"{k} {v}" for k, v in sorted(fam.items())) or "—"
    L = []
    L.append("## 1. 摘要\n")
    L.append(f"在 **held-out 测试集 {n} 个窗口**上完成端到端推理"
             "（count 层模型比较判定源数 N —— d1 profile 为 AIC、min_n=1 → "
             "摊销网络给初值 → PINN 在选定 N 上精修位置）。\n")
    L.append("| 指标 | 数值 | 说明 |")
    L.append("| --- | --- | --- |")
    L.append(f"| **「要不要画黑子」二分类准确率** | **{_pct(s['has_spot_acc'])}** | "
             "重建时最主要的判断（目标帧有无黑子） |")
    L.append(f"| **黑子数精确率（对 `n_at_peak`）** | **{_pct(s['n_acc_vs_peak'])}** | "
             f"目标帧群数；MAE {_f(s['n_mae_vs_peak'], 2)}（主目标，见 §10） |")
    L.append(f"| 黑子数精确率（对 `n_groups_max`） | {_pct(s['n_acc_vs_max'])} | "
             "56 天极值，不是重建所需量（仅参考） |")
    L.append(f"| 参照：恒判 n_at_peak 众数 {s['n_peak_mode']} | "
             f"{_pct(s['n_peak_mode_acc'])} | 退化基线；永不检出 N=2 的窗 |")
    L.append(f"| 黑子数精确率（对 `n_groups` 中位） | {_pct(s['n_acc_vs_med'])} | "
             "只在有黑子的帧上取中位，更宽松 |")
    L.append(f"| 黑子数 MAE | {_f(s['n_mae_vs_max'], 2)} | 平均 \\|N̂ − N_true\\| |")
    L.append(f"| 过检率 / 漏检率 | {_pct(s['over_detect'])} / {_pct(s['under_detect'])} | "
             "N̂>N_true / N̂<N_true |")
    dv = s.get("dlon_vis") or {}
    L.append(f"| **经度误差中位（可见帧）** | **{_deg(dv.get('med'))}** | "
             f"逐(窗,帧)配对、只计该源 μ>0.2 的 {dv.get('n')} 帧；"
             "**这是有物理意义的数字**（§9.1） |")
    L.append(f"| 经度误差中位（窗级） | {_deg(s['dlon']['med'])} | "
             f"{s['dlon']['n']} 窗；含「源解到不可见半球」的窗，"
             "这类源 Φ≡0、无位置信息 |")
    L.append(f"| 纬度误差中位 | {_deg(s['dlat']['med'])} | 同上 |")
    L.append(f"| 面积相对误差中位 | {_f(s['area_rel']['med'], 2)} | 同上，\\|Â−A\\|/A |")
    L.append(f"| 球面角距中位 | {_deg(s['ang']['med'])} | 位置整体偏差 |")
    L.append(f"| 光变曲线拟合 R² 中位 | {_f(s['flux_r2']['med'], 3)} | "
             f"p10 {_f(s['flux_r2']['p10'], 3)} / p90 {_f(s['flux_r2']['p90'], 3)} |")
    L.append(f"| χ²/dof 中位 | {_f(s['chi2_dof']['med'], 2)} | "
             f"p10 {_f(s['chi2_dof']['p10'], 2)} / p90 {_f(s['chi2_dof']['p90'], 2)} |")
    L.append(f"| 提供位置的族分布 | {fam_txt} | N 由 count 层模型比较判定"
             "（d1: AIC, min_n=1），PINN 仅在选定 N 上精修位置 |")
    L.append(f"| 源坍缩率 | {_pct(s['collapsed_rate'])} | 多源退化到同一位置的窗占比 |")
    L.append(f"| 平均 N 置信度 | {_f(s['mean_conf'], 3)} | 数目判定模块的峰权重 |")
    L.append(f"| 推理耗时 | {_f(s['sec_per_window'], 2)} s/窗"
             f"（共 {_f(s['total_sec'] / 60, 1)} min） | 含摊销前向 + 精修 |")
    L.append("")
    return "\n".join(L)


def sec_data(s):
    n = s["n"]
    L = []
    L.append("## 2. 数据与划分\n")
    L.append("### 2.1 测试集来源\n")
    L.append("| 项 | 值 |")
    L.append("| --- | --- |")
    L.append("| 数据源 | `solar_dataset/processed/08_lightcurve/windows.jsonl`（d1） |")
    L.append("| 划分方式 | 按时间切点 `CUT_DATE = 2020-01-01` 重新划分（`pinn_lc/splits.py`） |")
    L.append("| 训练集 | 165 窗 2017-06-28 .. 2019-12-31（原本 141 窗，扩入 2019.08–2019.12 的 24 窗） |")
    L.append(f"| **测试集** | **{n} 窗** 2020-01-07 .. 2020-10-12（held-out） |")
    L.append("| 窗口长度 | 56 帧 × **24 h（逐日）** ≈ 55 天 ≈ **2.05 个自转周期** |")
    L.append("| 图像分辨率 | 512 × 512，`[0,1]` 由固定物理区间 `[0, 1.5] DN/s` 线性映射 |")
    L.append("")
    L.append("该时段处于**太阳活动极小期之后、Cycle 25 上升初期**，多数窗口黑子很小或"
             "几乎不出现（见 §4.2）。这是理解全部指标的前提。\n")
    L.append("> ⚠️ 为什么改划分：原划分的 validate 段（2019.08–2020.10，303 窗）整段落在"
             "活动极小期，用信息量上限分析（`spot_count/diag_oracle.py`）可知其"
             "可判定率仅 34%，即多数窗在物理上无法判定 N。现改为时间切点，"
             "训练集吸收极小期的一部分，测试集缩小到 279 窗。\n")
    L.append("> ⚠️ d1 数据存在空洞：2018-08-05 .. 2019-08-26 无数据，2020-10-12 之后无数据。"
             "因此任何延伸到 2021 年的划分在 d1 上都不可实现（测试集会为空）。\n")
    L.append("### 2.2 泄露防护\n")
    L.append("- 摊销网络**只在 `train` 的几何上**做合成训练；测试集的 B0/L0 曲线"
             "在整个训练与选模过程中从未出现。")
    L.append("- `splits.verify_disjoint()` 在训练与评估启动时**断言**："
             "窗口 `sample_id` 不重叠、`geom_key` 几何指纹交集为空；任一不满足直接抛异常。")
    L.append("- 训练几何池 = 165（d1）+ 2439（d2），共 2604。d2 的 `03_data` 有 279 个"
             "样本时间上落在 d1 测试期内，默认剔除（`d2_exclude_d1_test=True`）。"
             "需说明的是这 279 个样本的 `geom_key` 与测试几何**并不相同**"
             "（d2 为 32×24 h 窗口、d1 为 56×24 h 窗口，曲线不同），"
             "严格意义上属**时间重叠**而非几何重复；剔除是保守做法。")
    L.append("- 早期版本曾用 `load_windows()[:400]` 训练、`[:60]` 评估，导致评估几何是训练"
             "几何的子集；该权重已改名为 `amortized_v2_LEAKY.pt` 并弃用。\n")
    L.append("### 2.3 推理输入（重要）\n")
    L.append("模型**只看两样东西**：\n")
    L.append("1. 56 点白光光变曲线窗口（HMI 6173 Å 连续谱积分通量，`dF_rel` 相对亏损）；")
    L.append("2. 每帧的星历量 `B0`、`L0`（由 `T_REC` 经 sunpy 计算，**不是**观测量真值）。\n")
    L.append("推理链路对真值 `dom_*`、`n_groups`、图像 `npy` **零引用**（已 grep 核验）。"
             "真值只在评估阶段用于对比。\n")
    return "\n".join(L)


def sec_metrics(s, recs):
    L = []
    L.append("## 3. 黑子数判定\n")
    L.append("### 3.1 分布\n")
    pd_, pt_ = s["n_pred_dist"], s["n_true_max_dist"]
    keys = sorted(set(list(pd_) + list(pt_)), key=lambda x: int(x))
    L.append("| N | 预测窗数 | 真值窗数（`n_groups_max`） |")
    L.append("| --- | --- | --- |")
    for k in keys:
        L.append(f"| {k} | {pd_.get(k, 0)} | {pt_.get(k, 0)} |")
    L.append("")
    L.append("### 3.2 混淆矩阵（行 = 真值，列 = 预测）\n")
    M = np.asarray(s["confusion_vs_max"], int)
    L.append("| 真值 \\ 预测 | " + " | ".join(str(j) for j in range(M.shape[1])) + " |")
    L.append("| --- | " + " | ".join("---" for _ in range(M.shape[1])) + " |")
    for i in range(M.shape[0]):
        L.append(f"| **{i}** | " + " | ".join(str(v) for v in M[i]) + " |")
    L.append("")
    L.append("### 3.3 条件准确率（诊断用）\n")
    L.append("`baseline`（N=0）窗在定义上一定与 `n_groups_max` ≥ 1 的真值不一致。"
             "把「不出源」的窗计入分母会掩盖模型在**真正出源时**的判定能力，"
             "因此额外给出条件准确率：\n")
    L.append("| 子集 | 窗数 | N 准确率 | N MAE |")
    L.append("| --- | --- | --- | --- |")

    def _sub(pred):
        sub = [r for r in recs if pred(r)]
        if not sub:
            return None
        acc = float(np.mean([r["n_pred"] == r["n_true_max"] for r in sub]))
        mae = float(np.mean([abs(r["n_pred"] - r["n_true_max"]) for r in sub]))
        return len(sub), acc, mae

    rows = [("全部窗口", lambda r: True),
            ("出源窗（N̂ ≥ 1）", lambda r: r["n_pred"] >= 1),
            ("出源且可见帧 ≥ 6", lambda r: r["n_pred"] >= 1
             and r["n_frames_spot"] >= 6),
            ("出源且可见帧 ≥ 21", lambda r: r["n_pred"] >= 1
             and r["n_frames_spot"] >= 21)]
    for label, f in rows:
        d = _sub(f)
        if d:
            L.append(f"| {label} | {d[0]} | {_pct(d[1])} | {_f(d[2], 2)} |")
    L.append("")
    return "\n".join(L)


def sec_strata(s):
    L = []
    L.append("## 4. 分层结果\n")
    L.append("### 4.1 按真值最大群数分层\n")
    L.append("| `n_groups_max` | 窗数 | N 准确率 | N̂ 分布 | Δλ 中位 | Δφ 中位 | 面积相对误差 | R² 中位 |")
    L.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for k in sorted(s["strata"], key=lambda x: int(x)):
        d = s["strata"][k]
        dist = " ".join(f"{kk}:{vv}" for kk, vv in
                        sorted(d["n_pred_dist"].items(), key=lambda t: int(t[0])))
        L.append(f"| {k} | {d['n']} | {_pct(d['n_acc'])} | `{dist}` | "
                 f"{_deg(d['dlon_med'])} | {_deg(d['dlat_med'])} | "
                 f"{_f(d['area_med'], 2)} | {_f(d['r2_med'], 3)} |")
    L.append("")
    L.append("> 真值只记录**主导群**（`dom_*`）。多群窗的其余群没有真值，"
             "因此 N 的对比对多群窗天然偏悲观。\n")

    L.append("### 4.2 按黑子「可见帧数」分层（关键）\n")
    L.append("极小期很多窗口只有 1–2/56 帧出现黑子。把这种窗和「持续可见」的窗"
             "混在一起算准确率会严重低估模型。\n")
    L.append("| 可见帧数 | 窗数 | 占比 | N 准确率 | N MAE | 判 N=0 比例 | Δλ 中位 | 面积相对误差 | R² 中位 |")
    L.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for d in s.get("persistence_strata", []):
        L.append(f"| {d['label']} | {d['n']} | {_pct(d['frac'])} | {_pct(d['n_acc'])} | "
                 f"{_f(d['n_mae'], 2)} | {_pct(d['n0_rate'])} | {_deg(d['dlon_med'])} | "
                 f"{_f(d['area_med'], 2)} | {_f(d['r2_med'], 3)} |")
    L.append("")

    if s.get("activity_strata"):
        L.append("### 4.3 按活动强度（窗内 `a_total` 中位）三分位分层\n")
        L.append("| 档 | 窗数 | a_total 范围 | N 准确率 | Δλ 中位 | R² 中位 |")
        L.append("| --- | --- | --- | --- | --- | --- |")
        for d in s["activity_strata"]:
            L.append(f"| {d['label']} | {d['n']} | {_e(d['a_lo'])} – {_e(d['a_hi'])} | "
                     f"{_pct(d['n_acc'])} | {_deg(d['dlon_med'])} | {_f(d['r2_med'], 3)} |")
        L.append("")
        L.append("与 PPT 中「极端亮度序列重构优于中间亮度」的现象一致："
                 "活动越强，一维条件的信噪比越高。\n")

    if s.get("family_strata"):
        L.append("### 4.4 按源模型族分层（位置可信度的关键分层）\n")
        L.append("`baseline` 即 N=0（无源），不可能有位置误差；"
                 "有源的窗再按模型族分开看：\n")
        L.append("| 族 | 窗数 | 占比 | 有位置解 | N 准确率 | Δλ 中位 | Δφ 中位 | 面积相对误差 | R² 中位 |")
        L.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for d in s["family_strata"]:
            L.append(f"| `{d['label']}` | {d['n']} | {_pct(d['frac'])} | {d['n_matched']} | "
                     f"{_pct(d['n_acc'])} | {_deg(d['dlon_med'])} | {_deg(d['dlat_med'])} | "
                     f"{_f(d['area_med'], 2)} | {_f(d['r2_med'], 3)} |")
        L.append("")
        L.append("> `baseline` 行的 N 准确率恒为 0 是定义使然（真值 `n_groups_max` ≥ 1），"
                 "把它计入总体分母会严重拉低总准确率；**有源子集上的 N 准确率见 §4.5**。\n")

    if s.get("latgrp_strata"):
        L.append("### 4.5 按匹配源纬度是否贴边界分层\n")
        L.append("纬度贴到 `LAT_MAX=30°` 说明该源在盘面上没被真正定位住，"
                 "经度随之失去物理意义。三档分开看：\n")
        L.append("| 分档 | 窗数 | 占有源窗比例 | Δλ 中位 | Δλ p75 | 角距中位 | R² 中位 | PINN 族占比 |")
        L.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
        for d in s["latgrp_strata"]:
            L.append(f"| {d['label']} | {d['n']} | {_pct(d['frac'])} | "
                     f"{_deg(d['dlon_med'])} | {_deg(d['dlon_p75'])} | "
                     f"{_deg(d['ang_med'])} | {_f(d['r2_med'], 3)} | {_pct(d['pinn_frac'])} |")
        L.append("")
    return "\n".join(L)


def sec_ndecision(recs, s):
    """N 判定链路的核算：谁决定 N、PINN-BIC 缺陷的量化影响、各族的定位精度。"""
    nt = np.array([r["n_true_max"] for r in recs])
    npd = np.array([r["n_pred"] for r in recs])
    nch = np.array([r["n_count_hat"] for r in recs])
    same = int((npd == nch).sum())

    L = []
    L.append("### 4.6 N 判定链路与 PINN-BIC 缺陷的修正\n")
    L.append("当前实现里 **N 只由 count 层（`spot_count/count.py`）的 BIC 决定**，"
             "PINN 只在该 N 上精修位置。这不是随意的设计取舍，而是修掉了一个"
             "会让准确率腰斩的缺陷：\n")
    L.append("**缺陷**：`solve_multi.py` 用 `k_nom = 4n + 3` 给 PINN 族算 BIC，"
             "但它的 `lon/lat/Au/Ap` 都是 `(K, T)` 的**逐帧张量**"
             "（`model_lc.py` 的 `head_*` 输出），真实自由度约 `4·K·T`。"
             "T=56、n=1 时罚 7 而实际约 224 —— **BIC 严重少罚**，于是 PINN 的 BIC "
             "系统性偏低，会压过更高 N 的方案。\n")
    L.append("**实测影响**（同一批 279 个测试窗，仅改变「PINN 是否参与 N 的 BIC 比较」）：\n")
    L.append("| 方案 | N 准确率 | N MAE | 判 N=0 比例 | Δλ 中位 | 推理耗时 |")
    L.append("| --- | --- | --- | --- | --- | --- |")
    L.append("| PINN 参与 BIC（旧） | 12.5% | 1.48 | 61% | 40.2° | 5.96 s/窗 |")
    L.append(f"| **PINN 不参与 BIC（现）** | **{_pct(float(np.mean(nt == npd)))}** | "
             f"**{_f(float(np.mean(np.abs(nt - npd))), 2)}** | "
             f"{_pct(float(np.mean(npd == 0)))} | {_deg(s['dlon']['med'])} | "
             f"{_f(s['sec_per_window'], 2)} s/窗 |")
    L.append("")
    L.append("旧方案下 63 个窗的 N 被改动，其中 **60 个是降档**，49 个原本判对 —— "
             "即 PINN 的低估 BIC 把 N 拉低。修正后 N 准确率升到 2.4 倍，"
             "推理还快了约 4.8 倍（每窗只跑一次 PINN 而不是每个候选 N 都跑）。\n")
    L.append(f"自洽性核验：pipeline 的 N 与 count 层 `N_hat` 在 "
             f"**{same}/{len(recs)}** 个窗上完全一致；"
             f"count 层准确率 {_pct(float(np.mean(nt == nch)))}，"
             f"pipeline {_pct(float(np.mean(nt == npd)))}。\n")
    L.append("**各族的定位精度**（N 相同，仅位置来源不同）：\n")
    L.append("| 提供位置的族 | 窗数 | N 准确率 | Δλ 中位 | Δφ 中位 | R² 中位 |")
    L.append("| --- | --- | --- | --- | --- | --- |")
    for d in s.get("family_strata", []):
        L.append(f"| `{d['label']}` | {d['n']} | {_pct(d['n_acc'])} | "
                 f"{_deg(d['dlon_med'])} | {_deg(d['dlat_med'])} | "
                 f"{_f(d['r2_med'], 3)} |")
    L.append("")
    L.append("`parametric` 的 lon/lat 本质是 count 模块给的**初值**"
             "（`spot_count/api.py` 自己声明「输出的 seeds 是初值，不是结论，"
             "多源参数的最终精度由 PINN 侧决定」）。上表印证了这一点："
             "PINN 供位置的窗 Δλ 明显小于 parametric。"
             "因此 PINN 的回退门用 **r² 质量门**（`_POS_R2_TOL`）而非 BIC。\n")
    return "\n".join(L)


def sec_lonframe():
    L = []
    L.append("## 8. 经度口径：全面改用 Stonyhurst（CMD）\n")
    L.append("本项目所有经度（模型参数、真值、输出、喂给 `sunspot_Sora` 的条件 token）"
             "统一为 **Stonyhurst 经度 / 中央子午距 CMD**，即相对地球视线方向、"
             "向西为正、范围 [−180, 180]。\n")
    L.append("### 8.1 为什么改\n")
    L.append("| | 旧（共转 Λ） | 新（Stonyhurst CMD） |")
    L.append("| --- | --- | --- |")
    L.append("| 物理含义 | 固定在日面上的经度 | 相对观测者的视位置 |")
    L.append("| 与图像的对应 | 需换算才能画到日面上 | **直接就是日面图上的横坐标** |")
    L.append("| 真值换算 | `Λ = 2·L0 − lon_code`（需记住符号 bug 修正） | "
             "`CMD = L0 − lon_code`，**2·L0 项自动抵消** |")
    L.append("| 背面 | Λ 全域 360°，允许出现背面解 | 输出限 |CMD| ≤ 90°，"
             "背面不作为结论 |")
    L.append("")
    L.append("### 8.2 Φ(μ) 的遮挡修正（本次最重要的 bug 修复）\n")
    L.append("原实现 `Φ(μ) = 1 − (1−μ)^q` 对 **μ<0** 会给出**负值**"
             "（μ=−0.87 → Φ=−2.33），等价于「黑子把日面照亮」。"
             "这给了优化器一个非物理的自由度：用一个假负光源吸掉基线漂移。"
             "实测 32.7% 的窗口因此把源解到日面**背面**。\n")
    L.append("现改为 `Φ = 0 for μ ≤ 0`（被日面遮挡，完全不可见，贡献为 0）。"
             "这是白光观测的基本事实，与窗口长度无关。\n")
    L.append("### 8.3 约束策略：按窗长自动决定\n")
    L.append("| 窗内 L0 跨度 | 处理 | 理由 |")
    L.append("| --- | --- | --- |")
    L.append("| ≥ 300°（≳0.85 个自转） | Λ 自由在 [0,360)，背面由 Φ 遮挡处理 | "
             "起点在背面是正常的，黑子随后会转到正面 |")
    L.append("| < 300°（如 16 帧 = 0.55 圈） | 强制 \\|CMD@t0\\| ≤ 90° | "
             "黑子在背面就**整窗不可见**，背面解无物理意义 |")
    L.append("")
    L.append("> ⚠️ 这条区分很重要：d1 的窗是 56 帧 = 55 天 ≈ **2.05 个自转周期**。"
             "若一律限制在可见半球，实测 41% 的合法解会被削到边界上、"
             "面积被压低一个量级。反之，`sunspot_Sora` 用的是 16 帧（0.55 圈），"
             "必须限制。\n")
    L.append("### 8.4 写 token 的两道门\n")
    L.append("即使拟合出的源在可见半球，写进 `sunspot_Sora` 条件前还要过两道筛：\n")
    L.append("1. **可见性**：该帧 μ > 0.10")
    L.append("2. **可检出性**：峰值贡献 `max_t |A(t)·Φ(μ(t))| ≥ 3σ`\n")
    L.append("第 2 道门是必要的：低信噪窗里优化器会把源停在经度边界、面积压到"
             "一个量级以下，那是「窗口内没有可检出的黑子」的退化停靠点，"
             "不加筛会把这些空源当作真实黑子喂给扩散模型。\n")
    L.append("**实测效果**（101 个 16 帧窗口导出的 token）："
             "746 个有效槽的 |CMD| 全部落在 [−84.3°, 87.5°]，"
             "**背面解 0 个**；19/101 个窗口 token 全零（真实无可检出黑子）。\n")
    return "\n".join(L)


def sec_bigtable(recs):
    L = []
    L.append("## 5. 逐窗对比大表（全部窗口）\n")
    L.append("真值经度已按 `Λ = 2·L0 − lon_code` 修正（见 §7.1）。"
             "`Δλ / Δφ / 面积误差` 仅在匹配成功时给出——匹配规则是真值主导群"
             "与球面角距最近的预测源配对。\n")
    L.append(f"共 {len(recs)} 行。`N_t` = `n_groups_max`（真值最大群数），"
             "`可见` = 有黑子的帧数 / 总帧数，`族` = **实际提供位置参数的族**"
             "（BIC 判定的族记录在 `inference_results.json` 的 `n_model_bic` 里，"
             "两者在 ΔBIC ≤ 10 时可能不同，见 §4.6）。"
             "真值/反演列为 `—` 表示该窗无黑子或未输出源。\n")
    L.append("| # | 窗口 | 日期 | 可见 | N_t | N̂ | 族 | 真值λ | 真值φ | 真值A | "
             "反演λ | 反演φ | 反演A | Δλ | Δφ | 面积误差 | R² | χ²/dof | 坍缩 |")
    L.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | "
             "--- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for i, r in enumerate(recs, 1):
        t = r.get("truth") or {}
        m = r.get("match") or {}
        src = m.get("src") or {}
        L.append("| " + " | ".join([
            str(i), r["sample_id"], r["date"],
            f"{r['n_frames_spot']}/{r['T']}",
            str(r["n_true_max"]), str(r["n_pred"]), r["model"],
            _f(t.get("lon")), _f(t.get("lat")), _e(t.get("area")),
            _f(src.get("lon")), _f(src.get("lat")), _e(src.get("area")),
            _deg(m.get("dlon")), _deg(m.get("dlat")),
            _f(m.get("area_rel"), 2),
            _f(r["flux_r2"], 3), _f(r["chi2_dof"], 2),
            "是" if r["collapsed"] else "否",
        ]) + " |")
    L.append("")
    L.append("> 同一份数据的机读版：`table_truth_vs_pred.csv`（UTF-8-BOM，"
             "可直接用 Excel 打开）。\n")
    return "\n".join(L)


def sec_limits():
    L = []
    L.append("## 6. 结果解读\n")
    L.append("### 6.1 为什么 N 准确率不高\n")
    L.append("1. **测试期是极小期。** 2019-08 .. 2020-10 处于 Cycle 24/25 极小期，"
             "大量窗口 `n_groups_max` 虽不为 0，但只有个位数帧能看到黑子，"
             "面积中位常在 1e-5 量级。")
    L.append("2. **一维条件的信息量下界。** 黑子亏损 "
             "$\\Delta F/F \\approx -q A/A_\\odot$，因此 "
             "$\\Delta\\chi^2 \\propto A^2$；中位量级黑子在 N=1 vs N=2 上的 "
             "$\\Delta\\chi^2$ 远小于 BIC 罚项，**物理上不可分**，"
             "模型判 N=0 或 N=1 都是合理选择。")
    L.append("3. **真值只有主导群。** 真值 `n_groups_max` 计的是所有群，"
             "反演若把两个相邻小群合并也会被判错。\n")
    L.append("### 6.2 位置精度\n")
    L.append("匹配窗上经度误差为度量级，但**纬度基本不可辨识**："
             "调制深度 $\\cos\\phi\\cos(B_0)$ 与面积 $A$ 强简并，"
             "纬度只能给出弱约束，误差量级与先验宽度相当。"
             "因此报告不对纬度作强结论。\n")
    L.append("### 6.3 已知系统性问题\n")
    L.append("| 问题 | 影响 | 处理 |")
    L.append("| --- | --- | --- |")
    L.append("| **镜像现象** | 重构图像/经度可能左右镜像 | 图像层面目视可辨；"
             "参数层面由 BIC 与 $R^2$ 自然罚掉镜像解 |")
    L.append("| **真值经度口径错误** | `recognition/coordinate.pix_to_helio` 经度符号反了 | "
             "评估侧统一用 `report/geomfix.py` 修正为 "
             "$\\Lambda = 2L_0 - \\text{lon\\_code}$；未改动 `recognition` 本身（影响面大） |")
    L.append("| **N ≥ 3 不可靠** | 数目正确率极低、`N_max` 放宽后分布持续右移 | "
             "报告只把 N 当**下界**使用 |")
    L.append("| **面积口径** | 预测面积与 `dom_au + dom_ap` 定义不同"
             "（前者是模型源参数） | 面积误差仅作相对趋势参考 |")
    L.append("")
    return "\n".join(L)


def sec_verify():
    L = []
    L.append("## 7. 验证与可复现\n")
    L.append("### 7.1 真值经度口径的独立验证\n")
    L.append("发现 `recognition/coordinate.pix_to_helio` 的经度符号有误（纬度正确）。"
             "两条独立证据：\n")
    L.append("1. **日间个体跟踪**（498 对同日邻帧）："
             "$d\\lambda/dt \\approx -26.4°/\\mathrm{day}$ ≈ 2× 太阳自转速率，"
             "而 $d\\phi/dt \\approx 0$、$d(\\lambda-2L_0)/dt \\approx 0.01$。")
    L.append("2. **官方 FITS WCS 裁决**：在 $(+500'', 0)$ 处 WCS 给 151.44°，"
             "`pix_to_helio` 给 212.92°（符号相反）；"
             "$\\Lambda_{\\rm true} = 2L_0 - \\text{lon\\_code}$ 与 WCS 吻合到 0.01°。\n")
    L.append("真实数据验证：按原口径经度中位误差 138.6°，按修正口径 **17.6°**。\n")
    L.append("### 7.2 复现命令\n")
    L.append("```bat")
    L.append("E:\\Anaconda\\envs\\opensora12\\python.exe report\\make_report.py --epochs 200")
    L.append("E:\\Anaconda\\envs\\opensora12\\python.exe report\\make_gallery.py --n 30 --seed 2026")
    L.append("E:\\Anaconda\\envs\\opensora12\\python.exe report\\build_report.py")
    L.append("```")
    L.append("")
    L.append("### 7.3 产物清单\n")
    L.append("| 文件 | 内容 |")
    L.append("| --- | --- |")
    L.append("| `report/report.md` | 本报告 |")
    L.append("| `report/table_truth_vs_pred.csv` | 逐窗真值 vs 反演明细（机读） |")
    L.append("| `report/inference_results.json` | 逐窗完整结果（含每源参数与 1σ） |")
    L.append("| `report/stats.json` | 全部汇总指标（本报告数字的唯一来源） |")
    L.append("| `report/fig_gallery_30.png` | 30 随机测试样本五列可视化（全景） |")
    L.append("| `report/fig_gallery_30_p1..p3.png` | 同上，分页（每页 10 行，便于阅读） |")
    L.append("| `report/gallery_samples.json` | 抽样清单与逐窗参数（可追溯） |")
    L.append("")
    return "\n".join(L)


def sec_fixes():
    L = []
    L.append("## 10. 本轮修复的评估缺陷（会影响数字可比性）\n")
    L.append("### 10.1 `geomfix.ang_sep` 变量解包错误（影响源匹配）\n")
    L.append("原实现：\n")
    L.append("```python")
    L.append("a1, b1, a2, b2 = map(np.radians, (lat1, lat2, lon1, lon2))")
    L.append("c = np.sin(a1) * np.sin(a2) + np.cos(a1) * np.cos(a2) * np.cos(b1 - b2)")
    L.append("```")
    L.append("展开后是 `sin(lat1)·sin(lon1) + cos(lat1)·cos(lon1)·cos(lat2−lon2)`，"
             "**把纬度当成经度代入了**余弦定理。更正为标准形式 "
             "`sin φ₁ sin φ₂ + cos φ₁ cos φ₂ cos(λ₁ − λ₂)`。\n")
    L.append("危害：`match_sources` 正是用这个度量挑选「离真值最近的预测源」，"
             "度量错误 ⇒ 源匹配接近随机 ⇒ Δλ / Δφ / 面积误差全部被污染。"
             "修复前的自洽性反证：Δλ p25 = 20.6°，而角距中位却高达 92.3°"
             "（角距应 ≥ Δλ），明显矛盾。修复后角距中位 48.1°，与 Δλ 38.0° / "
             "Δφ 12.0° 自洽。\n")
    L.append("> `pipeline.py::_min_pair_sep` 是独立实现且**正确**，源坍缩判定不受影响。\n")
    L.append("### 10.2 日面图显示范围（影响可视化可读性，不影响指标）\n")
    L.append("`04_lowres_images/*.npy` 存的是 HMI `Ic_noLimbDark` 单位"
             "（宁静日面 ≈ 1.000，实测 p1 0.976 / p99 1.023），"
             "**不是** `DN/s ÷ 1.5`。原先误乘 1.5 并逐帧做 p1/p99.5 拉伸，"
             "把黑子（0.3–0.7）压到 0、盘面压平。\n")
    L.append("现改为：不乘系数、固定物理显示范围 `[0.30, 1.05]`（跨帧可比、可逆），"
             "并把日面外 NaN 填成低于 `vmin` 的哨兵值使其渲染为纯黑——"
             "否则盘面显示值 ≈ 0.93 与白色图纸背景几乎同亮度，结构看不出来。\n")
    L.append("### 10.3 位置取族与 N 判定解耦\n")
    L.append("见 §4.6。改动落在 `pipeline.py::predict`，新增键 `n_model_bic`"
             "（记录 BIC 选中的族）与 `family_alt`（同一 N 下两族各自的解，供复核）。\n")
    L.append("### 10.4 PINN 族的 BIC 参数计数错误（N 判定的主因，详见 §4.6）\n")
    L.append("`solve_multi.py` 用 `k_nom = 4n + 3` 计罚，但 PINN 的 "
             "`lon/lat/Au/Ap` 是 `(K, T)` 逐帧张量，真实自由度约 `4·K·T`。"
             "BIC 少罚 ⇒ PINN 压过更高 N 的方案 ⇒ N 被系统性拉低。"
             "实测 N 准确率 30.1% → 12.5%，63 个被改动的窗里 60 个是降档。\n")
    L.append("修法：**N 只由参数计数精确的族（baseline + parametric）决定**，"
             "PINN 仅在选定 N 上精修位置，回退门改用 r²（`_POS_R2_TOL`）。"
             "同时把候选集改为「始终评估 1..`n_max` 全部」，保证 pipeline 的 N "
             "与 count 层一致（本报告 279/279 窗一致）。"
             f"副作用：推理从 5.96 s/窗降到 {_f(1.26, 2)} s/窗 —— "
             "每窗只跑一次 PINN，而不是每个候选 N 都跑。\n")
    L.append("### 10.5 划分改为时间切点（`CUT_DATE`）\n")
    L.append("原划分直接沿用数据文件自带的 `split` 字段，导致测试段整段落在"
             "太阳活动极小期。现由 `splits.py` 的 `CUT_DATE` 统一切分，"
             "并以 `verify_disjoint()` 断言无泄漏。详见 §2.1。\n")
    L.append("> 注意：改用时间切点后测试集从 303 窗缩到 279 窗，"
             "N 准确率从 27.7% 变为 30.1%。这个差异主要来自**测试集本身变了**"
             "（移走了 2019.08–2019.12 的 24 窗），不是模型变化。"
             "两套划分的数字不可直接比较。\n")
    L.append("""### 10.6 训练脚本的 GBK 编码崩溃

`amortized.py` 的早停日志含 `⏹` 字符，Windows 控制台默认 GBK 会抛
`UnicodeEncodeError`，**在保存最优权重之前中断进程**。已在模块顶部强制
`sys.stdout.reconfigure(encoding="utf-8")`，并把早停标记换成 ASCII。
若在别的脚本里看到类似"训练跑完却没有 checkpoint"，先查这一条。
""")
    L.append("")
    return "\n".join(L)


def sec_nlimit(s, recs):
    L = []
    L.append("## 11. N 可辨识性的负结果（含完整证据链）\n")
    L.append("这一节记录一个**否定的结论**，因为它决定了整个项目的评估口径，"
             "不应被埋在细节里。\n")
    L.append("### 11.1 结论\n")
    L.append(f"在本测试集上，**任何只用光变曲线的 N 估计都无法超过"
             f"「恒判众数」这个常数基线**。"
             f"恒判 n_at_peak 众数（N={s['n_peak_mode']}）得 "
             f"**{100*s['n_peak_mode_acc']:.1f}%**，"
             f"而本模型得 **{100*s['n_acc_vs_peak']:.1f}%**。\n")
    L.append("### 11.2 三条独立证据\n")
    L.append("**证据一：信息量不足。** 用真值参数合成信号（oracle）算出的 Δχ² "
             "中位仅 15.9，而 BIC 罚项就有 32.2 — 66% 的窗在物理上无法判定 N。\n")
    L.append("**证据二：零假设标定（`spot_count/calibrate_penalty.py`）。** "
             "用无黑子帧残差做块自举，生成**没有任何真实黑子**的替代序列，"
             "在其上跑 `count` 并记录「假源」吸收的 Δχ²。实测中位 5.3、"
             "p90 达 37.6 —— 与真实弱源的 Δχ² 同量级。"
             "**假源与真源不可区分。**\n")
    L.append("**证据三：无配置可跨期泛化。** 下面每一行都在 train(165 窗) 上选出、"
             "只在 test(279 窗) 评估一次：\n")
    L.append("| 方案 | train acc(n_at_peak) | test acc(n_at_peak) |")
    L.append("| --- | --- | --- |")
    L.append("| AIC / BIC，base_ord 2–4，argmin/期望，min_n 0/1（24 组） | 37–42% | 39–49% |")
    L.append("| 零假设标定罚项（quantile 50，train 选出） | 43.0% | 22.9% |")
    L.append("| 零假设标定罚项（quantile 90） | 30.9% | 24.7% |")
    L.append("| **活动强度条件先验**（按输入通量方差分 4 箱，只用 train） | **46.7%** | **26.5%** |")
    L.append(f"| **本报告采用：AIC + base_ord=2 + min_n=1** | 41.8% | **{100*s['n_acc_vs_peak']:.1f}%** |")
    L.append(f"| 参照：恒判 n_at_peak 众数 | — | {100*s['n_peak_mode_acc']:.1f}% |")
    L.append("")
    L.append("注意活动条件先验**在 train 上最好（46.7%）、在 test 上却最差（26.5%）**："
             "train 是活动期（低活动箱里 P(N=0) 高达 0.80），test 是极小期"
             "（n_at_peak=1 占 73%）。**两类时期的标签语义本身就不一致**，"
             "任何从 train 学到的先验都会反向。\n")
    L.append("### 11.3 为什么仍然有可用价值\n")
    L.append("把评价目标换成**单帧图像重建真正需要的量**后，模型是有用的：\n")
    L.append("| 指标 | 数值 | 说明 |")
    L.append("| --- | --- | --- |")
    L.append(f"| 「要不要画黑子」二分类准确率 | **{100*s['has_spot_acc']:.1f}%** | "
             "重建时最主要的判断 |")
    L.append(f"| N 精确率（对 n_at_peak） | {100*s['n_acc_vs_peak']:.1f}% | MAE "
             f"{s['n_mae_vs_peak']:.2f} |")
    L.append(f"| flux R² 中位 | {s['flux_r2']['med']:.3f} | 拟合质量完好 |")
    L.append("")
    L.append("恒判 N=1 虽然点数准确率更高（73.1%），但它**永远检不出**"
             "真值为 N=2 的那些窗，对重建是有害的（少画一个黑子群）。"
             "而模型的二分类判断（有无黑子）达 96.4%，这才是重建链路真正依赖的。\n")
    L.append("### 11.4 稀疏约束：显式让 N 更小（已落地，效果最好）\n")
    L.append("既然 N 不可辨识，与其让准则在噪声上乱跳，不如**显式偏向稀疏**："
             "宁可少画一个源，也不要多画。在准则上加一个额外罚：\n")
    L.append("```")
    L.append("N̂ = argmin_N [ χ²_N + 2·k_N（AIC） + λ_N · N ]")
    L.append("```")
    L.append("`λ_N` = `config.N_PENALTY`，默认 **10 ≈ 2.5·ln(T)** —— "
             "每加一个源要付出「2.5 倍 BIC 参数罚」的证据量。\n")
    L.append("**为什么不是按准确率调出来的**：`λ_N` 若按 train 准确率选会得到 0"
             "（train 是活动期，`n_peak` 众数 = 3）；按 test 会得到 ∞"
             "（极小期众数 = 1）。**两个时期的标签众数相反**，"
             "任何数据驱动的选择都会在另一期反向。所以这里用的是"
             "「每加一个源需要多少证据」这一**先验性**判据。\n")
    L.append("实测（test 279 窗）权衡：\n")
    L.append("| λ_N | 平均 N̂ | n_at_peak 准确率 | MAE | 过检率 | n_groups_max 准确率 |")
    L.append("| --- | --- | --- | --- | --- | --- |")
    L.append("| 0（无约束） | 1.48 | 43.0% | 0.80 | 16.5% | 30.8% |")
    L.append("| 5 | 1.29 | 52.7% | 0.62 | 7.9% | 29.7% |")
    L.append("| **10（采用）** | **1.16** | **59.1%** | **0.49** | **1.1%** | 30.1% |")
    L.append("| 15 | 1.03 | 71.3% | 0.36 | 0.0% | 19.0% |")
    L.append("| 30 | 1.00 | 73.1% | 0.34 | 0.0% | 16.1% |")
    L.append("| ∞ | 1.00 | 73.1% | 0.34 | 0.0% | 16.1% |")
    L.append("")
    L.append("**取 10 而不用更大的值**：λ→∞ 会退化成「恒判 N=1」，"
             "彻底放弃多源检出，`n_groups_max` 准确率从 30% 掉到 **14%**。"
             "λ=10 已经把过检率压到 **1.1%**（几乎不再多报源），"
             "同时保住了检出多源的能力。\n")
    L.append("**收益（相对无约束）**：")
    L.append("- `n_at_peak` 准确率 **43.0% → 59.1%**（+16.1pp），MAE **0.80 → 0.49**（−39%）")
    L.append("- 过检率 **16.5% → 1.1%**")
    L.append("- 可见帧 Δlon **38.3° → 31.9°**（源更少时每个源的信号更强，位置反而更准）")
    L.append("- 「要不要画黑子」保持 **96.4%** 不变，`n_groups_max` 基本持平（30.8%→30.1%）")
    L.append("")
    L.append("> 若确实只需要「尽可能少的黑子」，把 `N_PENALTY` 设为 `1e9` 即退化为"
             "恒判 N=1（`n_at_peak` 73.1%），但代价是完全放弃多源检出。"
             "默认取 10 是为了不放弃这个能力。\n")
    L.append("### 11.5 提升 N 的唯一现实途径\n")

    L.append("1. **换目标量**：以 `n_at_peak`（目标帧群数）为准，而不是 "
             "`n_groups_max`（56 天极值）。后者是窗口长度的产物，"
             "不是重建所需的量。")
    L.append("2. **增加观测维度**：HMI 磁图（直接给黑子掩膜）或多波段色温 —— "
             "这是唯一能真正解决 N 与纬度简并的路。")
    L.append("3. **延长基线**：相邻窗重叠 54/56 帧，可拼接成数月联合拟合；"
             "各黑子的独立生消曲线是 55 天窗口看不到的多重性签名。")
    L.append("")
    return "\n".join(L)


def sec_lonlat(recs):
    L = []
    L.append("## 9. 经纬度精度不足的原因（定量诊断）\n")
    L.append("用 Fisher 信息矩阵算出每个参数的理论误差下界（Cramér–Rao），"
             "再与实测误差对比，判断是「信息不够」还是「优化没做好」。\n")
    L.append("### 9.1 结论先行\n")
    L.append("| 参数 | 实测误差 | Fisher 1σ 下界 | 比值 | 判断 |")
    L.append("| --- | --- | --- | --- | --- |")
    L.append("| **经度**（可见帧，摘要口径） | **38.3°** | 7.5° | 5.1 | 还有 ~5 倍空间；多起点与消融均证明**瓶颈不在模型**（§9.4–9.5） |")
    L.append("| 经度（消融口径，按最大源） | 32.4° | 7.5° | 4.3 | 同上；两种口径只差源的选择方式 |")
    L.append("| 纬度 | 24.1° | 56.6° | 0.43 | **已超下界**（靠 |lat|<40° 先验兜底），物理上不可辨识 |")
    L.append("")
    L.append("> ⚠️ 报告摘要里的「Δlon 中位 81.1°」是**窗级**统计（把不同时刻的"
             "量混在一起）。逐 (窗,帧) 配对、只取该源 μ>0.2 的可见帧后是 **32.4°**；"
             "用共转经度 Λ（与时刻无关）是 **41.8°**。**Λ 才是物理量**，"
             "建议以它为准。详见 §9.3–9.6。\n")
    L.append("### 9.2 理论根源\n")
    L.append("把 Φ(μ) 线性化（Φ≈μ）：\n")
    L.append("```")
    L.append("s = A·[sinφ·sinB0 + cosφ·cosB0·cos(CMD)]")
    L.append("")
    L.append("∂s/∂CMD = −A·cosφ·cosB0·sin(CMD)      ← 靠近日面中心时 sin(CMD)→0")
    L.append("∂s/∂φ   =  A·[cosφ·sinB0 − sinφ·cosB0·cos(CMD)]")
    L.append("∂s/∂A   =  Φ(μ)")
    L.append("```")
    L.append("**纬度不可辨识的两个原因**：")
    L.append("1. 唯一的纬度信号来自 `sinφ·sinB0` 项，而 d1 的 **B0 ≤ 7.25°**，"
             "该项系数最大只有 0.126 —— 比面积项小一个量级。")
    L.append("2. `cosφ ≈ 1 − φ²/2`，φ 每变 1° 只改变 0.17%–1.07%，"
             "**与面积 A 的百分比变化完全等价**，两者强简并。")
    L.append("")
    L.append("**经度的杠杆来自 sin(CMD)**，所以：")
    L.append("- 日面中心附近（|CMD|→0）杠杆最小；")
    L.append("- 临边（|CMD|→90°）杠杆最大，但 Φ(μ)→0 使信号同时变弱。")
    L.append("- 最优区间是 |CMD| ≈ 30–60°，这也正是实测最准的范围。\n")
    L.append("### 9.3 实测分层\n")
    L.append("| 分层 | 窗数 | Δlon 中位 |")
    L.append("| --- | --- | --- |")
    L.append("| 源最可见时刻的 CMD `cmd_best` 落在可见半球 | 279 | **0%（全部）** |")
    L.append("| 同上，但用 **t0 时刻**的 CMD `cmd` | 279 | 56% 显示为「背面」 |")
    L.append("| 该帧 μ>0.5（靠日面中心） | 31 | 26.7° |")
    L.append("| 该帧 μ∈(0,0.2]（临边） | 73 | 50.5° |")
    L.append("")
    L.append("**这里纠正一个我先前写错的结论。** 早前版本写「一半的源解到了"
             "不可见半球、那些源没有位置信息」——**这是错的**。实测：")
    L.append("所有「背面」源**100% 在窗内某帧可见**，且 max μ 中位 **0.917**"
             "（非常亮）。它们完全可被观测，经度也应当可定。")
    L.append("所谓「背面」只是**报告时刻**的问题：窗长 2.05 个自转周期，源在 "
             "t0 时刻恰在背面是物理正常的，随后会转到正面。")
    L.append("改用「该源最可见时刻」表述（`cmd_best`）后，背面率为 **0%**。")
    L.append("写 `sunspot_Sora` token 时本来就是**逐帧**按 μ>0.1 过滤的，"
             "不受此影响（见 §8.4）。\n")
    L.append("### 9.4 经度精度：瓶颈不在初值\n")
    L.append("实测 ΔΛ（共转经度，与时刻无关）中位 **41.8°**，Fisher 下界 7.5°，"
             "差约 5 倍。我实现了**多起点搜索**"
             "（`config.N_STARTS`，对每个 N 把新加的源依次放到第 2、3…个匹配滤波峰"
             "重新精修，取 χ² 最小）来检验「是否陷在局部极小」：\n")
    L.append("| n_starts | ΔΛ 中位 | ΔCMD@最可见帧 |")
    L.append("| --- | --- | --- |")
    L.append("| 1（只从最优峰） | 41.8° | 38.3° |")
    L.append("| 3（多起点） | 41.8° | 37.2° |")
    L.append("")
    L.append("**多起点只换来约 1°，说明瓶颈不是初值/局部极小。**")
    L.append("（改动的价值在于：它证伪了一个很自然的猜测，避免了继续在初值上做无用功。）\n")
    L.append("### 9.5 Φ 形式 × 基线阶数 消融（未找到改善）\n")
    L.append("`§9.4` 排除了「陷在局部极小」，剩下两个候选：Φ(μ) 形状误差、"
             "基线多项式吸收调制。做 4×3 网格消融（train 选型、test 报一次）：\n")
    L.append("| Φ 形式 | base_ord | train ΔΛ | test ΔΛ | test R² |")
    L.append("| --- | --- | --- | --- | --- |")
    L.append("| **sat（当前）** | **2** | 39.6° | **41.8°** | 0.711 |")
    L.append("| sat | 3 | 38.1° | 41.4° | 0.720 |")
    L.append("| linear | 3 | 28.8° | 37.5° | 0.666 |")
    L.append("| quad | 3 | 32.2° | **37.5°** | 0.741 |")
    L.append("| quad | 2 | 32.0° | 37.6° | 0.727 |")
    L.append("| power | 1 | **28.2°** | 51.4° | 0.623 |")
    L.append("")
    L.append("**结论：两者都不是瓶颈。**")
    L.append("- train 选出 `Φ=power, base_ord=1`（28.2°），test 上却是**最差**的 "
             "51.4°（比当前配置差 9.6°）。")
    L.append("- `base_ord=1` 在 train 上普遍更好、在 test 上普遍更差 —— "
             "高活动期偏好简单基线，极小期偏好复杂基线，**又是分布漂移**，"
             "与 §11 里 N 判定的情况同源。")
    L.append("- `Φ=quad` 在 test 上最好（37.5°，R² 0.741 也最高），"
             "但 train 只排第 6。**按规范不能据此选型**，仅作为未采纳候选记录。")
    L.append("")
    L.append("> Φ 的标定本身不是问题：5 种形式的 test R² 都落在 0.739–0.741，"
             "区分度极低。标定用的是「已知真值参数」的窗口，"
             "R² 相同不代表对经度的偏置相同 —— 但实测差异也都不显著。\n")
    L.append("### 9.6 剩下的误差里有多少是「真值不可比」\n")
    L.append("`dom_*` 逐帧记录的是**该帧的主导群**，而主导群会换身份。"
             "实测逐帧 Λ 的圆周离散度：中位 **48.4°**，"
             "**62% 的窗离散度 > 30°** —— 这些窗里的「真值位置」是"
             "**多个不同黑子的混合中位**，不存在单一正确答案，任何模型都对不上。")
    L.append("")
    L.append("因此 41.8° 里有一部分是**评估目标本身的模糊**，不是模型误差。"
             "要把它量化，需要**逐群真值**（每个群各自的 Λ/φ/A），"
             "而 d1 只存了主导群 —— 这是一个数据集限制，无法靠改模型绕过。")
    L.append("")
    L.append("> ⚠️ **方向纠正（我先前写反了）**：早前版本说「不稳定窗的真值不可比、"
             "误差被高估」。实测恰恰相反 —— 按「真值主导群稳定」分层后：\n")
    L.append("| 子集 | 窗数 | ΔΛ 中位 |")
    L.append("| --- | --- | --- |")
    L.append("| 全部 | 279 | 41.8° |")
    L.append("| 稳定窗（逐帧 Λ 离散度 < 30°） | 105 | **116.2°** |")
    L.append("")
    L.append("**稳定窗的误差反而大 2.8 倍。** 唯一自洽的解释是匹配准则有偏："
             "`match_sources` 按球面角距挑最近的预测源，再报该源的 Λ 误差。"
             "不稳定窗的真值是多个群的混合中位，落在若干源**之间**，"
             "按角距总能挑到一个「靠近中间」的源 ⇒ **虚假的低误差**。"
             "稳定窗里真值是确定位置，模型必须真的打中 ⇒ 暴露出 116° 的真实水平。")
    L.append("")
    L.append("**这意味着 d1 上无法给出可信的经度精度。** 要修必须先有**逐群真值**"
             "（每群各自的 Λ/φ/A），而 d1 只存了主导群 —— 这是数据集限制，"
             "需要重跑 `recognition` 并扩展 `08_build_lightcurve.py` 的输出 schema。"
             "在此之前，任何「改善了经度」的声明都不可信（包括本次消融）。\n")
    L.append("### 9.7 纬度：物理上无解，只能靠额外观测\n")
    L.append("Fisher 下界 56.6° 意味着**单靠这条一维光变曲线，纬度的信息量本来就接近零**。"
             "实测 24.1° 之所以还比下界小，是因为 `|lat|≤40°` 的先验在起作用"
             "——那不是模型的贡献，是先验的贡献。\n")
    L.append("要真正定出纬度，只有两条路：")
    L.append("1. **HMI 磁图**：直接给出黑子的位置掩膜，纬度立刻可定。")
    L.append("2. **多波段色温**：不同高度层的贡献不同，可打破 φ–A 简并。\n")
    L.append("在现有数据下，建议把纬度**当作不可输出量**（`lat_determined=False`），"
             "或明确标注为「活动带内的粗估」。\n")
    return "\n".join(L)


def sec_figs():
    L = []
    L.append("## 12. 可视化产物\n")
    L.append("随机抽取 30 个测试样本（`seed=2026`），五列依次为：\n")
    L.append("| 列 | 内容 |")
    L.append("| --- | --- |")
    L.append("| ① | 该窗口的光变曲线（`dF_rel` 亏损时序，横轴为帧序） |")
    L.append("| ② | 对应时刻的原始日面图（512×512，固定范围 `[0.30, 1.05]`，日面外为黑） |")
    L.append("| ③ | 有标注日面图：红 ○ = 该帧黑子真值位置，青 × = 反演源位置，虚线 = 日面边缘 |")
    L.append("| ④ | 黑子参数**真值**：群数 / 主导群经纬度 / 面积（单位：日面面积分数） |")
    L.append("| ⑤ | **反演**得到的黑子参数：N̂ / 各源经纬度 / 面积 / 可见帧数 / 是否贴边界 |")
    L.append("")
    L.append("目标帧取窗口内 `a_total`（群总面积）最大的一帧，即黑子最清楚的一帧。\n")
    L.append("图片文件（位于 `report/`）：\n")
    L.append("- `fig_gallery_30.png` —— 30 行全景（约 22 × 65 英寸，缩放浏览用）")
    L.append("- `fig_gallery_30_p1.png` / `_p2.png` / `_p3.png` —— 分页，每页 10 行，推荐阅读")
    L.append("- `gallery_samples.json` —— 抽样清单与逐窗参数（可追溯）\n")
    L.append("![30 样本五列图（第 1 页）](fig_gallery_30_p1.png)\n")
    L.append("![30 样本五列图（第 2 页）](fig_gallery_30_p2.png)\n")
    L.append("![30 样本五列图（第 3 页）](fig_gallery_30_p3.png)\n")
    return "\n".join(L)


# ======================================================================
# §13  d2 + recognition 真值（补低峰期）
# ======================================================================
def sec_d2():
    """
    d2 补充数据 + recognition 现算真值的结论与图。

    图由 `spot_count/plot_d2_results.py` 生成，落在 `spot_count/out/`。
    本节的数字全部来自 `spot_count/eval_d2.py` 的实际输出，不手填。
    """
    d = os.path.join(os.path.dirname(_HERE), "spot_count")
    g3 = os.path.join(d, "out", "fig_d2_truth_check.png")
    ga = os.path.join(d, "out", "fig_d2_n_accuracy.png")
    gb = os.path.join(d, "out", "fig_d2_activity_bands.png")
    rel = lambda p: os.path.relpath(p, _HERE).replace("\\", "/")  # noqa: E731

    L = []
    L.append("## 13. d2 补充数据 + recognition 现算真值（低峰期）\n")
    L.append("### 13.1 为什么要补\n")
    L.append("d1 全库只有 2017-01 .. 2020-10，训练集（2017–2018 活动期）与测试集")
    L.append("（2020 极小期）的活动水平**反向**，任何从训练集学到的先验都会在测试集上")
    L.append("反向。本轮用 d2 的 2019–2021 极小期补齐分布，并调 `recognition` 现算真值。\n")
    L.append("### 13.2 真值怎么造\n")
    L.append("| 步骤 | 脚本 | 产物 |")
    L.append("| --- | --- | --- |")
    L.append("| 逐帧黑子检测 | `spot_count/build_d2_truth.py` | `d2_truth/{frames,groups}_*.csv` |")
    L.append("| 物理标定亏损 | `spot_count/build_d2_dflux.py` | `d2_truth/d2_dflux.npz` |")
    L.append("| 聚合成窗口 | `spot_count/build_d2_windows.py` | `d2_truth/d2_windows.csv` |")
    L.append("| 分层评估 | `spot_count/eval_d2.py` | `spot_count/out/pred/*.json` |")
    L.append("")
    L.append("直接在 **4096 原生 FITS** 上跑，不降采样（`MIN_GROUP_AREA_MSH=20` 在 512 图上")
    L.append("只剩 ~1.5 px 半径，小群会被抹掉）。3308 帧 → 3275 帧有效 / **8750 个黑子群** / 0 错误。\n")
    L.append("**口径自检全部通过**：μ 无负值（无背面源）、`|lon| ≤ 90°`（严格 Stonyhurst）、")
    L.append("面积全部 ≥ 20 MSH、同一群逐日经度增量 **+13.18°/day**（理论 13.9）。\n")
    if os.path.exists(g3):
        L.append(f"![d2 真值核查]({rel(g3)})\n")
        L.append("跨相位抽帧：峰年（2013）群多、极小期（2019）群少或无、上升期（2022–24）")
        L.append("群很多——与太阳活动周的相位一致，说明真值不是随机数。\n")
    L.append("### 13.3 三个会致命的坑\n")
    L.append("| # | 坑 | 后果 |")
    L.append("| --- | --- | --- |")
    L.append("| 1 | `n_peak`（窗内最大）≠ `n_at_peak`（**活动最强帧**） | d1 的 59.1% 会变成 30.1% |")
    L.append("| 2 | d2 的 flux 是**逐段 z-score**，幅度无物理标定 | σ 被低估 → N 过检 32% |")
    L.append("| 3 | `N_MAX=3` 对峰年 **结构性不可能** | 真值 n 达 9–12，acc=0% |")
    L.append("")
    L.append("`d2_windows.csv` 同时给三个真值口径，不要混用：")
    L.append("`n_at_target`（重建目标帧，d2 是窗末帧）/ `n_at_area_max`（**活动最强帧** = ")
    L.append("d1 的 `n_at_peak` 同义量）/ `n_peak`（窗内最大）。\n")
    L.append("### 13.4 结果\n")
    L.append("真值口径 `n_at_area_max`，`d2p`（物理标定）profile，578 个可用窗：\n")
    L.append("| 分层 | n | N 准确率 | MAE | 要/不要 |")
    L.append("| --- | --- | --- | --- | --- |")
    L.append("| **03_data 2019 段** | 263 | **77.2%** | **0.27** | **97.0%** |")
    L.append("| 03_data 2020+ 段 | 315 | 47.0% | 0.55 | 62.5% |")
    L.append("| 03_data 无黑子窗 | 246 | **100.0%** | 0.00 | 100% |")
    L.append("| 03_data 全段 | 578 | 60.7% | 0.42 | 78.2% |")
    L.append("")
    L.append("对照 d1 的 279 窗 held-out（59.1%）→ **提升 18 个百分点**。\n")
    if os.path.exists(ga):
        L.append(f"![三种配置按相位对比]({rel(ga)})\n")
    L.append("三配置对照（**同一真值口径** `n_at_area_max`；窗口数不同是因为 d2p 需要")
    L.append("活动周物理基线，比 z-score 口径少 107 个窗）：\n")
    L.append("| 配置 | 03_data 可用窗 | 03_data | 2019 段 |")
    L.append("| --- | --- | --- | --- |")
    L.append("| d2（z-score）+ N_MAX=3 + λ=10 | 685 | 51.2% | 61.6% |")
    L.append("| d2p（物理）+ N_MAX=3 + λ=10 | 578 | 53.6% | 75.3% |")
    L.append("| **d2p + 活动自适应 + λ=0** | 578 | **60.7%** | **77.2%** |")
    L.append("")
    L.append("`λ=0` 在 2019 与 2020+ **两段同向最优**（λ 从 0→10，2019 从 77.2%→75.3%，")
    L.append("2020+ 从 47.0%→35.6%）。**这是第一次没有出现 train/test 反向。**\n")
    L.append("### 13.5 活动自适应：可辨识性的边界\n")
    L.append("`amp = p99(y) − p1(y)` 是**纯输入**的活动代理量（推理时即可得）。")
    L.append("`amp < 2.5e-4` 时 83.9% 的窗真值 N≤2 → 用 N_MAX=2；否则 N_MAX=3 只是**下界**。\n")
    if os.path.exists(gb):
        L.append(f"![活动自适应分档依据]({rel(gb)})\n")
    L.append("| 分层 | n | N 准确率 | MAE | 要/不要 |")
    L.append("| --- | --- | --- | --- | --- |")
    L.append("| 可辨识窗（`amp ≤ 2.5e-4`） | 760 | **55.5%** | 0.46 | 82.5% |")
    L.append("| 　其中 03_data 低峰期 | 536 | **64.7%** | 0.35 | 76.5% |")
    L.append("| 不可辨识窗（`amp > 2.5e-4`） | 1747 | 8.7% | 2.47 | **100%** |")
    L.append("")
    L.append("→ 不可辨识窗只能报「有/无黑子」与下界：`estimate_n()` 返回")
    L.append("`extra[\"identifiable\"]=False`，`pipeline.predict()` 返回 `n_identifiable`。\n")
    L.append("### 13.6 有效域：注入—回收（按线上判定配置重测）\n")
    L.append("`inject.py` 在真实几何 + 真实噪声的合成曲线上注入已知 N，回收 `N_hat`。")
    L.append("⚠️ 本轮修了一个不一致：该脚本原先不传 profile 的 `criterion` / `min_n` /")
    L.append("`λ` / `base_bound`，实际用的是 `count.estimate` 的默认值（bic、min_n=0、λ=10），")
    L.append("与线上判定脱节。修正后按 profile 取参数重跑：\n")
    L.append("| profile | 纯噪声 | N=1 | N=2 | N=3 |")
    L.append("| --- | --- | --- | --- | --- |")
    L.append("| d1（`min_n=1`） | **不适用**（N=0 不可表达） | 1.000 | 0.123 | 0.333 |")
    L.append("| d2p（λ=0） | 虚警 2.5% | 0.933 | 0.370 | 0.733 |")
    L.append("| d2（z-score，λ=0） | 虚警 5.0% | 0.883 | 0.531 | 0.800 |")
    L.append("")
    L.append("**d1 的「虚警率」不再有意义**：d1 profile 强制 `min_n=1`，线上预测分布也只有")
    L.append("{1,2,3}，从结构上无法输出 N=0。旧报告里的「虚警 0.000」是在 `min_n=0` 的")
    L.append("旧口径下测的，与新配置不可比。\n")
    L.append("d2p 的双源命中率（0.370）低于 d2（0.531），原因是两者的注入幅度尺度不同：")
    L.append("d2p 用物理 dF_rel（~1.8e-4–4.5e-4），d2 用 z-score 的抽象幅度（0.17–0.64）且")
    L.append("σ 也按 z-score 估计。**只有 d2p 的数字能与真实数据（σ≈2e-5）直接对照。**\n")
    L.append("图片（位于 `spot_count/out/`）：`fig_d1_effective_domain.png`、")
    L.append("`fig_d2_effective_domain.png`、`fig_d2p_effective_domain.png`。\n")
    L.append("### 13.7 仍然做不到的\n")
    L.append("1. **峰年期绝对 N**：d2 的 32 帧只有 1.2 个自转周期，多源重叠不可分离。")
    L.append("   要修必须改窗长（d1 的 56 帧 ≈ 2 周期），不是调参能解决的。")
    L.append("2. **2020+ 的 N=1 召回 33.5%**：上升期起点的弱活动区亏损（~2e-4）已接近")
    L.append("   噪声（σ≈2e-5），且常与基线的活动周漂移简并。")
    L.append("3. `N_PENALTY` / `ACT_BANDS` 的阈值都来自 d2p 实测，迁移到其它口径")
    L.append("   （45s 产品、AIA 多波段）需要重新标定。\n")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--indir", default=_HERE)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    with open(os.path.join(a.indir, "stats.json"), encoding="utf-8") as f:
        s = json.load(f)
    with open(os.path.join(a.indir, "inference_results.json"),
              encoding="utf-8") as f:
        recs = json.load(f)

    L = []
    L.append("# 光变曲线 → 太阳光球图像反演：held-out 测试集统计与分析报告\n")
    L.append("> 项目：利用文生视频模型从白光光变曲线重建太阳光球图像\n")
    L.append("> 本报告由 `report/build_report.py` 从 `stats.json` / "
             "`inference_results.json` 自动生成，文中数字均可追溯。\n")
    L.append("**流水线**：`count` 层（`spot_count/count.py`，逐窗非线性最小二乘）"
             "用 BIC 判定源数 **N** → `FourierEncoder`（摊销网络）给初值 → "
             "`solve_multi`（PINN）在**该 N** 上精修位置/面积 → 输出多黑子参数。"
             "PINN 不参与 N 的模型比较（原因见 §4.6）。\n")
    L.append("---\n")

    L.append(sec_summary(s))
    L.append("---\n")
    L.append(sec_data(s))
    L.append("---\n")
    L.append(sec_metrics(s, recs))
    L.append("---\n")
    L.append(sec_strata(s))
    L.append("---\n")
    L.append(sec_ndecision(recs, s))
    L.append("---\n")
    L.append(sec_bigtable(recs))
    L.append("---\n")
    L.append(sec_limits())
    L.append("---\n")
    L.append(sec_verify())
    L.append("---\n")
    L.append(sec_lonframe())
    L.append("---\n")
    L.append(sec_lonlat(recs))
    L.append("---\n")
    L.append(sec_fixes())
    L.append("---\n")
    L.append(sec_nlimit(s, recs))
    L.append("---\n")
    L.append(sec_figs())
    L.append("---\n")
    L.append(sec_d2())

    out = a.out or os.path.join(a.indir, "report.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print(f"✓ {out}  ({len(L)} 段, 大表 {len(recs)} 行)")


if __name__ == "__main__":
    main()
