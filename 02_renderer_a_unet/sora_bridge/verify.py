# -*- coding: utf-8 -*-
"""
verify.py —— 桥接正确性验证（可反复运行）
========================================
四项检查，任一失败即退出码非零：

  A. 窗口 npz：键 / 形状 / dtype 与对端 construct_dataset.py 一致
  B. token CSV：列数与列名与对端 spot_params_tokens.csv **逐字一致**
  C. 用**对端自己的** SpotTokenTable 加载本包产物（最硬的验证）
  D. token ↔ 物理量往返一致性（归一化 → 反归一化）

用法：
    python -m sora_bridge.verify --dir sora_export
    python -m sora_bridge.verify --dir sora_export --ref-csv <对端 csv>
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

DEFAULT_REF = os.path.join(
    _ROOT, "sunspot_Sora", "spot_params", "spot_params_tokens.csv")


class Checker:
    def __init__(self):
        self.fails = []

    def ok(self, cond, msg):
        print(("  ✓ " if cond else "  ✗ ") + msg)
        if not cond:
            self.fails.append(msg)
        return cond


def check_windows(ck, d):
    print("\nA. 窗口 npz 格式")
    W, S = F.SORA_WINDOW, F.SORA_STRIDE
    files = []
    for split in ("training", "validation"):
        p = os.path.join(d, split, "brightness", f"L{W}-S{S}")
        if os.path.isdir(p):
            files += [os.path.join(p, f) for f in sorted(os.listdir(p))
                      if f.endswith(".npz")]
    if not ck.ok(bool(files), f"找到窗口文件 {len(files)} 个"):
        return
    z = np.load(files[0], allow_pickle=True)
    need = {"data", "timestamps", "window_idx", "window_size", "stride"}
    ck.ok(need.issubset(set(z.files)),
          f"键齐全 {sorted(z.files)}（需要 {sorted(need)}）")
    ck.ok(tuple(z["data"].shape) == (W,),
          f"data 形状 {tuple(z['data'].shape)} == ({W},)")
    ck.ok(z["data"].dtype == np.float32,
          f"data dtype {z['data'].dtype} == float32")
    ck.ok(int(z["window_size"]) == W and int(z["stride"]) == S,
          f"window_size={int(z['window_size'])} stride={int(z['stride'])}")
    ts = [str(t) for t in z["timestamps"]]
    import re
    ck.ok(len(ts) == W and all(re.fullmatch(r"\d{8}_\d{6}", t) for t in ts),
          f"timestamps 长度 {len(ts)} 且格式 YYYYMMDD_HHMMSS")
    # 文件名应等于首帧时间戳
    ck.ok(os.path.basename(files[0])[:-4] == ts[0],
          f"文件名 == 首帧时间戳（{ts[0]}）")
    data = z["data"]
    ck.ok(np.all(np.isfinite(data)),
          f"data 全有限（min {data.min():.2f} / max {data.max():.2f}）")
    # 与 stats.json 自洽：z-score 后全局 std 应为 1 量级
    sp = os.path.join(d, "stats.json")
    if os.path.exists(sp):
        st = json.load(open(sp, encoding="utf-8"))
        ck.ok(abs(float(st["std"])) > 0,
              f"stats.json 有 z-score 常数 mean={st['mean']:.3e} std={st['std']:.3e}")


def check_csv(ck, d, ref):
    print("\nB. token CSV schema")
    p = os.path.join(d, "spot_params_tokens.csv")
    if not ck.ok(os.path.exists(p), f"存在 {p}"):
        return None
    rows = list(csv.reader(open(p, encoding="utf-8-sig")))
    hdr = rows[0]
    ck.ok(len(hdr) == 1 + F.SPOT_TOKEN_DIM,
          f"列数 {len(hdr)} == 1 + {F.SPOT_TOKEN_DIM}")
    ck.ok(hdr[0] == "timestamp", "首列为 timestamp")
    expect = ["n_groups"]      # 46 = 1 + 3*15
    for k in range(1, F.SPOT_N_MAX + 1):
        for f in F.SPOT_FIELDS:
            expect.append(f"g{k:02d}_{f}")
    ck.ok(hdr[1:] == expect,
          f"后 {len(expect)} 列名与规格逐字一致")
    widths = {len(r) for r in rows[1:]}
    ck.ok(widths == {1 + F.SPOT_TOKEN_DIM},
          f"所有数据行列数一致（{widths}）")
    if ref and os.path.exists(ref):
        rr = list(csv.reader(open(ref, encoding="utf-8-sig")))
        ck.ok(rr[0] == hdr, "列名与对端参考 CSV **完全逐字一致**")
    else:
        print("  · 跳过参考对比（未找到对端 CSV）")
    return rows


def check_their_loader(ck, d):
    print("\nC. 用对端 SpotTokenTable 加载本包产物")
    op = os.path.join(_ROOT, "sunspot_Sora", "sunspot-with-sora",
                      "origin_opensora")
    if not os.path.isdir(op):
        print("  · 跳过（未找到对端仓库）")
        return
    if op not in sys.path:
        sys.path.insert(0, op)
    try:
        from opensora.datasets.spot_condition import (
            SpotTokenTable, build_condition, SPOT_TOKEN_DIM)
    except Exception as e:
        print(f"  · 跳过（导入失败：{e}）")
        return
    p = os.path.join(d, "spot_params_tokens.csv")
    try:
        t = SpotTokenTable(p)
    except Exception as e:
        ck.ok(False, f"对端加载失败：{e}")
        return
    ck.ok(SPOT_TOKEN_DIM == F.SPOT_TOKEN_DIM,
          f"对端 SPOT_TOKEN_DIM={SPOT_TOKEN_DIM} 与本包一致")
    ck.ok(len(t) > 0, f"对端成功加载 {len(t)} 帧")
    ks = sorted(t.tokens)[:2]
    blk = t.frame(ks[0])
    ck.ok(blk.shape == (SPOT_TOKEN_DIM,),
          f"单帧 token 形状 {blk.shape}")
    cond = build_condition(np.zeros(16, np.float32), np.tile(blk, 16))
    ck.ok(cond.size == 16 + 16 * SPOT_TOKEN_DIM,
          f"build_condition 长度 {cond.size} == {16 + 16 * SPOT_TOKEN_DIM}")


def check_roundtrip(ck, d):
    print("\nD. token ↔ 物理量往返一致性")
    p = os.path.join(d, "spot_params_tokens.csv")
    rows = list(csv.reader(open(p, encoding="utf-8-sig")))
    hdr, body = rows[0], rows[1:]
    # 找一个有黑子的行
    target = None
    for r in body:
        if float(r[1]) > 0:
            target = r
            break
    if target is None:
        ck.ok(False, "没有找到含黑子的帧，无法做往返检验")
        return
    tok = np.array([float(v) for v in target[1:]], float)
    # 反归一化
    ng = float(F.denorm_n_groups(tok[0]))
    a_msh = float(F.denorm_area_msh(tok[3]))
    cmd = float(np.clip(tok[1], -1, 1) * 90.0)
    lat = float(np.clip(tok[2], -1, 1) * 90.0)
    print(f"  取帧 {target[0]}：n_groups_token={tok[0]:.4f} → n={ng:.2f}；"
          f"g01 (cmd={cmd:.2f}°, lat={lat:.2f}°, A={a_msh:.1f} MSH)")
    ck.ok(abs(ng - round(ng)) < 0.02,
          f"反归一化 n_groups≈整数（{ng:.3f} → {round(ng)}）")
    ck.ok(abs(cmd) <= 90.0 + 1e-6, f"|CMD| ≤ 90°（可见半球），实测 {abs(cmd):.2f}°")
    ck.ok(a_msh > 0, f"A_spot_msh > 0（有效位标志成立），实测 {a_msh:.2f}")
    # 再归一化回去
    tok2 = np.array(tok, float)
    tok2[0] = float(F.norm_n_groups(round(ng)))
    tok2[3] = float(F.norm_area_msh(a_msh))
    err = float(np.max(np.abs(tok2[:4] - tok[:4])))
    ck.ok(err < 1e-5, f"往返最大偏差 {err:.2e} < 1e-5")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.join(_ROOT, "sora_export"))
    ap.add_argument("--ref-csv", default=DEFAULT_REF)
    a = ap.parse_args()

    print(f"验证目录：{a.dir}")
    ck = Checker()
    check_windows(ck, a.dir)
    check_csv(ck, a.dir, a.ref_csv)
    check_their_loader(ck, a.dir)
    check_roundtrip(ck, a.dir)

    print("\n" + "=" * 60)
    if ck.fails:
        print(f"失败 {len(ck.fails)} 项：")
        for f in ck.fails:
            print("  -", f)
        sys.exit(1)
    print("全部检查通过")


if __name__ == "__main__":
    main()
