# -*- coding: utf-8 -*-
"""冒烟测试：用 _smoke/raw 的小子集跑通 ①~⑤，验证逻辑与输出格式。"""
import os
import sys
import importlib

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)

import config_dataset as C

# 避免 GBK 控制台编码错误
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# monkeypatch：RAW_DIR 指向子集，产物输出到 _smoke/out
C.RAW_DIR = os.path.join(BASE, "_smoke", "raw")
C.OUTPUT_ROOT = os.path.join(BASE, "_smoke", "out")

# 重新按 OUTPUT_ROOT 派生（保持与 config 一致的命名）
C.P2 = os.path.join(C.OUTPUT_ROOT, "02_processed_fits")
C.P3 = os.path.join(C.OUTPUT_ROOT, "03_preprocessed_fits")
C.P4 = os.path.join(C.OUTPUT_ROOT, "04_lowres_images")
C.P5 = os.path.join(C.OUTPUT_ROOT, "05_delta_intensity")
C.P6 = os.path.join(C.OUTPUT_ROOT, "06_master_records")
C.P7 = os.path.join(C.OUTPUT_ROOT, "07_tsi_sequences")

# 窗口长度改为小值，20 帧子集能出窗口
C.WINDOW_SIZE = 10
C.WINDOW_STRIDE = 1

STEPS = [
    ("① 头校验+像素清洗", "01_filter_and_clean"),
    ("③ 降分辨率", "02_downsample"),
    ("④⑥ ΔI + TSI", "03_delta_intensity_tsi"),
    ("⑤ 黑子真值", "04_spot_truth"),
    ("⑦ 窗口化", "05_build_windows"),
]

for title, mod in STEPS:
    print(f"\n{'='*70}\n开始 {title}\n{'='*70}")
    m = importlib.import_module(mod)
    m.main()

print("\n\n✓ 冒烟测试全部完成")
