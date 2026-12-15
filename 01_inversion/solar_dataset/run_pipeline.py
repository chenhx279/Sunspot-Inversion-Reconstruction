# -*- coding: utf-8 -*-
"""
solar_dataset 处理管线 —— 主入口
====================================
串联步骤①~⑥，从原始 FITS 到 PINN 训练窗口索引。

用法：
    python run_pipeline.py            # 全流程
    python run_pipeline.py --step 1   # 只跑步骤①
    python run_pipeline.py --step 1-3 # 跑步骤 1~3
"""
import argparse
import importlib
import os
import sys

# 避免 GBK 控制台编码错误
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# 保证当前目录在 path 中（脚本均可 import config_dataset 等）
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# 步骤名称 → 脚本文件
STEPS = {
    1: ("步骤①② 头校验+像素清洗", "01_filter_and_clean"),
    2: ("步骤③ 空间降分辨率 4096→512", "02_downsample"),
    3: ("步骤④⑥ 宁静基准/ΔI + TSI", "03_delta_intensity_tsi"),
    4: ("步骤⑤ 黑子真值提取(512图)", "04_spot_truth"),
    5: ("步骤⑦ 窗口化&划分", "05_build_windows"),
}


def parse_steps(arg):
    """把 'all' 或 '1-3' 或 '1' 解析为 [from, to]。"""
    if arg.lower() == "all":
        return 1, 5
    if "-" in arg:
        a, b = arg.split("-")
        return int(a), int(b)
    return int(arg), int(arg)


def main():
    ap = argparse.ArgumentParser(description="solar_dataset 处理管线")
    ap.add_argument("--step", type=str, default="all",
                    help="all / 1-5 / 1（默认 all）")
    args = ap.parse_args()
    s_from, s_to = parse_steps(args.step)

    for step in range(s_from, s_to + 1):
        if step not in STEPS:
            continue
        title, mod = STEPS[step]
        print(f"\n{'='*80}\n开始 {title}\n{'='*80}")
        m = importlib.import_module(mod)
        m.main()


if __name__ == "__main__":
    main()
