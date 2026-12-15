# -*- coding: utf-8 -*-
"""
amortized.py —— 光变曲线 → N 个源参数的**摊销网络**（训练一次，之后快速推理）
==============================================================================
动机：逐窗 MAP 反演在多源时退化严重（实测 N=2 两个源会挤在 10–20° 内）。
      原因是光变曲线对"两个分开的峰"没有硬约束 ⇒ 需要**从数据中学一个先验**。

训练数据 = 合成窗口（真实 B0/L0 + 真实噪声形态 + 已知 N/位置/面积）。
⚠️ 合成数据只编码"物理正演 + 噪声"，不编码真实太阳的活动区分布先验；
   因此它的作用是**打破简并、给出合理解**，不是"学会真实黑子统计"。

单位约定（关键：使网络与数据 profile 无关）
------------------------------------------
    y = α_eff · A · Φ(μ) + β + ε
    令 u = y/σ,  Ã = A·α_eff/σ  ⇒  u = Ã·Φ + β/σ + ε/σ
网络预测 Ã（无量纲，"σ 单位的幅度"），与 α_eff 无关。
还原：A = Ã·σ/α_eff。

输入通道
--------
    [u, sinB0, cosB0, sin(ΔL0), cos(ΔL0)]      ΔL0 = L0 − L0[0]（弧度）
    + N 的 one-hot（拼在 MLP 端）

输出
----
    (B, N_MAX, 3) = [Δφ, lat, log Ã]   Δφ = wrap180(lon − 2L0[0])（度）

排列对称：训练时对 N! 种槽位分配取最小代价（N≤3 ⇒ ≤6 种）。
"""
import itertools
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config_lc as C

# Windows 控制台默认 GBK，打印 "✓"/"⏹"/"⇒" 会抛 UnicodeEncodeError 并中断训练
# （实测：早停日志打不出来 → 进程崩溃在保存之前）。强制 UTF-8 输出。
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

N_MAX_NET = 3
_OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
CKPT_V3 = os.path.join(_OUT, "amortized_v3.pt")   # 干净划分 + 物理口径（当前）
CKPT_V2 = os.path.join(_OUT, "amortized_v2.pt")   # 旧：几何有泄漏，已改名 *_LEAKY
CKPT = os.path.join(_OUT, "amortized.pt")         # 最早版本，口径已废弃

# 合成数据的幅度范围（σ 单位）
LOG_A_SNR_RANGE = (0.9, 3.4)      # Ã ∈ [2.5, 30]
MIN_SEP_TRAIN = 50.0              # 训练时两源最小经度间隔（度）


# ------------------------------------------------------------------ 网络
class SpotEncoder(nn.Module):
    """(u, geom) → N 个源的 (Δφ, lat, log Ã)。"""

    def __init__(self, n_max=N_MAX_NET, hidden=128):
        super().__init__()
        self.n_max = n_max
        self.conv = nn.Sequential(
            nn.Conv1d(5, 32, 5, padding=2), nn.GroupNorm(4, 32), nn.SiLU(),
            nn.Conv1d(32, 64, 5, padding=2, stride=2),
            nn.GroupNorm(8, 64), nn.SiLU(),
            nn.Conv1d(64, 64, 5, padding=2, stride=2),
            nn.GroupNorm(8, 64), nn.SiLU(),
            nn.AdaptiveAvgPool1d(8),
        )
        self.mlp = nn.Sequential(
            nn.Linear(64 * 8 + n_max, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
        )
        self.head = nn.Linear(hidden, n_max * 3)

    def forward(self, u, geom, n_onehot):
        """
        u    : (B, T) 归一化通量（σ 单位）
        geom : (B, 4, T) sinB0, cosB0, sinΔL0, cosΔL0
        n_onehot : (B, n_max)
        """
        x = torch.cat([u[:, None, :], geom], dim=1)          # (B,5,T)
        h = self.conv(x).flatten(1)
        h = self.mlp(torch.cat([h, n_onehot], dim=1))
        o = self.head(h).view(-1, self.n_max, 3)
        # 归一化输出头：Δφ 用 tanh 限幅，lat 用 tanh，log Ã 线性
        dphi = 180.0 * torch.tanh(o[..., 0])
        lat = 35.0 * torch.tanh(o[..., 1])
        loga = o[..., 2]
        return dphi, lat, loga


def geom_channels(B0, L0, device=None):
    """(B0,L0) 度 → (4,T) 几何通道 + 返回 ΔL0（弧度）。"""
    import torch as _t
    B0r = _t.deg2rad(B0)
    L0r = _t.deg2rad(L0)
    dL0 = L0r - L0r[0]
    return _t.stack([_t.sin(B0r), _t.cos(B0r), _t.sin(dL0), _t.cos(dL0)], 0)


# ------------------------------------------------------------------ 合成数据
def wrap180_np(x):
    return (np.asarray(x, float) + 180.0) % 360.0 - 180.0


def synth_batch(geoms, batch, rng, device=None, min_sep=MIN_SEP_TRAIN):
    """
    生成一批合成样本。

    geoms    : [(B0, L0), ...] 真实几何（度）
    min_sep  : 两源最小经度间隔（度）；课程学习时逐步减小

    返回 dict(u, geom, n_oh, n, dphi, lat, loga, present)

    ⚠️ 标签口径必须与网络**可见信息**一致：
       网络输入只有 sin/cos(ΔL0)，ΔL0 = L0 − L0[0] ⇒ 无从得知绝对 L0[0]。
       而 μ(t) = cos(Λ − L0(t)) = cos((Λ − L0[0]) − ΔL0(t))，
       故数据只能确定 **相对经度 θ0 = Λ − L0[0]**。
       若强行让网络回归绝对 Λ，就会退化成噪声（实测 N=1 也 Δlon≈95°）。
       因此标签取 dphi = wrap180(Λ − L0[0])，推理时再加回 L0[0]。
    """
    device = device or "cpu"
    B = batch
    us, geoms_l, ns, dphis, lats, logas, present = [], [], [], [], [], [], []

    # ⚠️ 一批内必须同窗长（d1=56 帧、d2=32 帧），否则无法 stack。
    #    每批随机挑一个窗长，从对应几何池取样。
    lens = sorted({len(b) for b, _ in geoms})
    Tsel = int(lens[rng.integers(len(lens))]) if len(lens) > 1 else lens[0]
    pool = [g for g in geoms if len(g[0]) == Tsel] or list(geoms)

    for b in range(B):
        B0, L0 = pool[rng.integers(len(pool))]
        T = len(B0)
        # N=0（纯基线）也要覆盖，否则网络不会输出"无源"
        n = int(rng.integers(0, N_MAX_NET + 1))

        lam = rng.uniform(0, 360, size=n)          # 共转经度 Λ
        if n > 1:
            for _ in range(400):
                ds = [abs(((lam[i] - lam[j] + 180) % 360) - 180)
                      for i in range(n) for j in range(i + 1, n)]
                if min(ds) >= min_sep:
                    break
                lam = rng.uniform(0, 360, size=n)
        lat = rng.uniform(2, 32, size=n) * rng.choice([-1, 1], size=n)
        logA = rng.uniform(*LOG_A_SNR_RANGE, size=n)
        ar = np.exp(rng.uniform(np.log(0.3), np.log(3.0), size=n))   # 末/首

        tau = np.linspace(0, 1, T)
        bcoef = rng.normal(0, 0.8, size=3)         # 基线漂移（σ 单位）
        y = np.polyval(bcoef, tau)

        B0r = np.deg2rad(B0); L0r = np.deg2rad(L0)
        for k in range(n):
            b = np.deg2rad(lat[k])
            mu = (np.sin(b) * np.sin(B0r)
                  + np.cos(b) * np.cos(B0r)
                  * np.cos(np.deg2rad(lam[k]) - L0r))
            Phi = 1.0 - np.clip(1.0 - mu, 0, None) ** 1.9151772235443452
            amp = np.exp(logA[k]) * np.exp(np.log(ar[k]) * tau)
            y = y + amp * Phi
        y = y + rng.normal(0, 1.0, T)

        # 目标 = 相对经度 θ0 = wrap180(Λ − L0[0])（网络可辨识的量）
        dph = wrap180_np(lam - L0[0])
        order = np.argsort(dph)
        dph, lat, logA = dph[order], lat[order], logA[order]

        dp_p = np.zeros(N_MAX_NET); la_p = np.zeros(N_MAX_NET)
        lg_p = np.zeros(N_MAX_NET); pr = np.zeros(N_MAX_NET)
        dp_p[:n] = dph; la_p[:n] = lat; lg_p[:n] = logA; pr[:n] = 1.0

        g = geom_channels(torch.as_tensor(B0, dtype=torch.float32),
                          torch.as_tensor(L0, dtype=torch.float32))
        us.append(torch.as_tensor(y, dtype=torch.float32))
        geoms_l.append(g)
        ns.append(n)
        dphis.append(torch.as_tensor(dp_p, dtype=torch.float32))
        lats.append(torch.as_tensor(la_p, dtype=torch.float32))
        logas.append(torch.as_tensor(lg_p, dtype=torch.float32))
        present.append(torch.as_tensor(pr, dtype=torch.float32))

    n_oh = torch.zeros(B, N_MAX_NET)
    for i, n in enumerate(ns):
        n_oh[i, :n] = 1.0
    return dict(u=torch.stack(us).to(device),
                geom=torch.stack(geoms_l).to(device),
                n_oh=n_oh.to(device),
                n=torch.tensor(ns, device=device),
                dphi=torch.stack(dphis).to(device),
                lat=torch.stack(lats).to(device),
                loga=torch.stack(logas).to(device),
                present=torch.stack(present).to(device))


# ------------------------------------------------------------------ 损失
def _wrap_diff(a, b):
    return (a - b + 180.0) % 360.0 - 180.0


def matched_loss(pred, tgt, n):
    """
    对每个样本枚举 N! 种槽位分配，取最小代价（排列对称）。

    pred/tgt : (B, N_MAX, 3) = [Δφ, lat, logÃ]
    n        : (B,) 真实源数
    """
    dp, la, lg = pred
    td, tl, tg = tgt["dphi"], tgt["lat"], tgt["loga"]
    present = tgt["present"]
    B = dp.shape[0]
    total = torch.zeros(B, device=dp.device)
    for i in range(B):
        k = int(n[i].item())
        if k == 0:
            total[i] = torch.zeros((), device=dp.device)
            continue
        best = None
        for perm in itertools.permutations(range(k)):
            idx = list(perm)
            # ⚠️ 归一化尺度按"我们真正关心的精度"设定：
            #    经度 60°、纬度 30°、log 幅度 1.5（原先 180/35/2 让纬度项主导，
            #    而纬度本就不可辨识 ⇒ 白占梯度）。
            c = ((_wrap_diff(dp[i, :k], td[i, idx]) / 60.0) ** 2
                 + ((la[i, :k] - tl[i, idx]) / 30.0) ** 2
                 + 0.5 * ((lg[i, :k] - tg[i, idx]) / 1.5) ** 2).mean()
            if best is None or c < best:
                best = c
        total[i] = best if best is not None else torch.zeros((), device=dp.device)
    del present
    return total.mean()


def wrong_n_penalty(pred, tgt, n):
    """源数不对时（占用槽位面积过大）加罚：让多出的槽位预测到极小幅度。"""
    dp, la, lg = pred
    pen = torch.zeros(dp.shape[0], device=dp.device)
    for i in range(dp.shape[0]):
        k = int(n[i].item())
        if k < N_MAX_NET:
            pen[i] = torch.relu(lg[i, k:] - math.log(0.5)).mean()
    return pen.mean()


# ------------------------------------------------------------------ 训练
def build_geoms(source="both", split="train", limit=0, d2_limit=0):
    """
    取**指定 split** 的真实几何（B0/L0）作为合成背景。

    ⚠️ 必须走 `splits.py`（唯一真源）。历史实现用 `load_windows()[:400]`，
    同时混入 train 与 validate，导致后面的评估几何是训练几何的子集（泄漏）。
    """
    import splits
    return splits.geoms(source=source, split=split, limit=limit,
                        d2_limit=d2_limit)


def _val_metrics(net, geoms, rng, device, n_val=128, min_sep=25.0):
    """验证集：Δlon / Δlat / ΔlogA（含 N 分层）+ 幽灵槽位比例。"""
    net.eval()
    with torch.no_grad():
        v = synth_batch(geoms, n_val, rng, device=device, min_sep=min_sep)
        dp, la, lg = net(v["u"], v["geom"], v["n_oh"])
        vl = float(matched_loss((dp, la, lg), v, v["n"]))
        by_n = {}
        for i in range(n_val):
            k = int(v["n"][i])
            if k == 0:
                by_n.setdefault(0, []).append(0.0)
                continue
            best = None
            for perm in itertools.permutations(range(k)):
                idx = list(perm)
                d = float(_wrap_diff(dp[i, :k], v["dphi"][i, idx]).abs().mean())
                best = d if best is None else min(best, d)
            by_n.setdefault(k, []).append(best)
        # 幽灵槽位：真实只有 k 个源，其余槽位应为极小幅度
        ghost = 0.0
        cnt = 0
        for i in range(n_val):
            k = int(v["n"][i])
            if k < N_MAX_NET:
                ghost += float((lg[i, k:] > math.log(1.0)).float().sum())
                cnt += N_MAX_NET - k
        ghost = ghost / max(cnt, 1)
    return (vl, {k: float(np.mean(a)) for k, a in by_n.items()}, ghost)


def train(steps=12000, batch=64, lr=2e-3, seed=0, device=None, log_every=500,
          ckpt=CKPT_V3, val_frac=0.1, source="both", curriculum=True,
          sep_start=160.0, sep_end=22.0, resume=False,
          patience=8, min_steps=0):
    """
    训练摊销编码器。

    课程学习（curriculum）：最小经度间隔从 sep_start 逐步降到 sep_end。
    原因：间隔大时"数峰"很容易，网络先学会粗定位；间隔变难后再学解析重叠峰。
    直接上小间隔会让训练停在"把所有源堆在中间"的局部极小。

    resume=True   从 ckpt 载入权重继续训练（用于精修）。
    patience      早停：连续 N 次评估（间隔 log_every 步）验证集无改善即停止。
                  设 0 关闭早停（跑满 steps）。
    min_steps     早停生效前的最少步数（保证课程学习走完再允许停）。
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    import splits
    # ⚠️ 只用 train 池；内部再切一小块做早停。held-out（validate）不参与。
    # 启动前断言划分无泄漏（窗口不重叠、几何指纹不共享）。
    splits.verify_disjoint()
    pool = build_geoms(source=source, split=splits.TRAIN)
    # 训练池与 held-out 测试几何必须零交集（geom_key 层面）
    _te = {splits.geom_key(*g) for g in splits.geoms(source="d1",
                                                     split=splits.TEST)}
    _tr = {splits.geom_key(*g) for g in pool}
    assert not (_te & _tr), (
        f"❌ 训练池含 {len(_te & _tr)} 条与 d1 测试集相同的几何")
    g_tr, g_va = splits.inner_val(pool, frac=val_frac, seed=seed)
    held_out = {sp: len(splits.geoms(source=source, split=sp))
                for sp in splits.ALL_SPLITS}

    net = SpotEncoder().to(device)
    if resume and os.path.exists(ckpt):
        d = torch.load(ckpt, map_location=device)
        net.load_state_dict(d["state"])
        print(f"  从 {os.path.basename(ckpt)} 续训（原 val={d.get('val')}）")
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)

    lens = sorted({len(b) for b, _ in g_tr})
    print(f"摊销网络训练：steps={steps} batch={batch} device={device} "
          f"几何 train {len(g_tr)}+val(inner) {len(g_va)}  窗长 {lens} "
          f"课程={'开' if curriculum else '关'}")
    print(f"  held-out（不参与训练/选模）：{held_out}")
    t0 = time.time()
    best = float("inf")
    bad = 0                 # 连续无改善的评估次数
    stopped_at = steps
    for it in range(1, steps + 1):
        net.train()
        if curriculum:
            frac = min(1.0, it / (0.55 * steps))
            min_sep = sep_start + (sep_end - sep_start) * frac
        else:
            min_sep = sep_end
        b = synth_batch(g_tr, batch, rng, device=device, min_sep=min_sep)
        pred = net(b["u"], b["geom"], b["n_oh"])
        loss = matched_loss(pred, b, b["n"]) + 0.2 * wrong_n_penalty(pred, b, b["n"])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        opt.step()
        sched.step()

        if it % log_every == 0 or it == 1:
            vl, by_n, ghost = _val_metrics(net, g_va, rng, device)
            parts = "  ".join(f"N{k}:{v:5.1f}°" for k, v in sorted(by_n.items())
                              if k > 0)
            print(f"  it{it:6d} train {float(loss):.4f} val {vl:.4f} | "
                  f"Δlon {parts} | 幽灵 {ghost:.2f} | sep {min_sep:5.1f}° "
                  f"[{time.time()-t0:.0f}s]", flush=True)
            if vl < best:
                best = vl
                bad = 0
                os.makedirs(os.path.dirname(ckpt), exist_ok=True)
                torch.save(dict(state=net.state_dict(), n_max=N_MAX_NET,
                                loga_range=LOG_A_SNR_RANGE, val=vl,
                                steps=it, source=source,
                                split="train", held_out=held_out), ckpt)
            else:
                bad += 1
            # ---- 早停（真正的早停，不是只存最优）----
            if patience and it >= max(min_steps, log_every) and bad >= patience:
                stopped_at = it
                # 只用 ASCII/GBK 可编码字符：Windows 控制台默认 GBK，
                # 打印 "⏹" 会抛 UnicodeEncodeError 并中断（实测导致续训失败）。
                print(f"  [早停] 连续 {bad} 次评估无改善"
                      f"（best val={best:.4f}），已在 it={it} 停止",
                      flush=True)
                break

    # ⚠️ 不能把最后一步覆盖到"最优"上（实测 best@12000 val=0.518，final@16000 val=0.596）。
    #    最优权重已在循环内即时保存；这里另存一份 last 供排查。
    os.makedirs(os.path.dirname(ckpt), exist_ok=True)
    last_path = os.path.splitext(ckpt)[0] + "_last.pt"
    torch.save(dict(state=net.state_dict(), n_max=N_MAX_NET,
                    loga_range=LOG_A_SNR_RANGE, val=None, steps=stopped_at,
                    source=source, split="train", held_out=held_out),
               last_path)
    print(f"✓ 最优权重 -> {os.path.basename(ckpt)}  (best val {best:.4f}，"
          f"停在 it={stopped_at}/{steps})；末步权重 -> {os.path.basename(last_path)}")
    return net


# ------------------------------------------------------------------ 推理
class AmortizedPrior:
    """加载权重 → 给 (y, B0, L0, n) 出候选初值（σ 单位的幅度）。"""

    def __init__(self, ckpt=None, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        # ⚠️ 只认显式指定的权重。**禁止静默回退到旧口径权重**
        #    （v1 用 lon=φ0+Δφ+2·L0，Δlon 88–95°，等于随机猜）。
        path = ckpt or CKPT_V3
        if not os.path.exists(path):
            alt = [CKPT_V2, CKPT]
            msg = (f"缺少摊销网络权重：{os.path.basename(path)}\n"
                   f"  请先训练：python amortized.py --ckpt {os.path.basename(path)}")
            found = [p for p in alt if os.path.exists(p)]
            if found:
                msg += ("\n  注意：磁盘上有旧权重 "
                        + ", ".join(os.path.basename(p) for p in found)
                        + "，但它们的口径/划分不合格，不会自动使用。"
                        "\n  确需使用请显式传 ckpt=...")
            raise FileNotFoundError(msg)
        self.ckpt = path
        d = torch.load(path, map_location=self.device)
        self.n_max = int(d.get("n_max", N_MAX_NET))
        self.meta = {k: v for k, v in d.items() if k != "state"}
        self.net = SpotEncoder(n_max=self.n_max).to(self.device)
        self.net.load_state_dict(d["state"])
        self.net.eval()

    @torch.no_grad()
    def predict_snr(self, y, B0, L0, n, sigma):
        """返回 (dphi, lat, logÃ)，前 n 个有效；单位：度、度、σ 幅度对数。"""
        u = torch.as_tensor(np.asarray(y, np.float32) / sigma,
                            device=self.device)[None, :]
        g = geom_channels(torch.as_tensor(np.asarray(B0, np.float32)),
                          torch.as_tensor(np.asarray(L0, np.float32))
                          ).to(self.device)[None, :, :]
        oh = torch.zeros(1, self.n_max, device=self.device)
        oh[0, :int(n)] = 1.0
        dphi, lat, loga = self.net(u, g, oh)
        return (dphi[0, :int(n)].cpu().numpy(),
                lat[0, :int(n)].cpu().numpy(),
                loga[0, :int(n)].cpu().numpy())

    def predict(self, y, B0, L0, n, sigma, alpha_eff=1.0):
        """
        → [{"lon","lat","area"}, ...]（物理单位，与 solve_window 的口径一致）

        lon 是**共转经度 Λ**（= 相对预测 θ0 + L0[0]），与 model_lc 的 lon 定义一致。
        A = Ã · σ / α_eff
        """
        dphi, lat, loga = self.predict_snr(y, B0, L0, n, sigma)
        L0_0 = float(np.asarray(L0, float)[0])
        out = []
        for k in range(int(n)):
            lon = (L0_0 + dphi[k]) % 360.0
            area = float(np.exp(loga[k]) * sigma / max(alpha_eff, 1e-12))
            out.append(dict(lon=float(lon), lat=float(lat[k]),
                            area=max(area, 1e-12)))
        out.sort(key=lambda s: s["lon"] % 360.0)
        return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--source", default="both", choices=["d1", "d2", "both"])
    ap.add_argument("--no-curriculum", action="store_true")
    ap.add_argument("--resume", action="store_true", help="从 --ckpt 续训")
    ap.add_argument("--patience", type=int, default=8,
                    help="早停：连续 N 次评估无改善即停止（0=关闭）")
    ap.add_argument("--min-steps", type=int, default=0,
                    help="早停生效前的最少步数")
    ap.add_argument("--log-every", type=int, default=500)
    ap.add_argument("--ckpt", default=CKPT_V3)
    a = ap.parse_args()
    train(steps=a.steps, batch=a.batch, lr=a.lr, seed=a.seed,
          source=a.source, curriculum=not a.no_curriculum, ckpt=a.ckpt,
          resume=a.resume, patience=a.patience, min_steps=a.min_steps,
          log_every=a.log_every)
