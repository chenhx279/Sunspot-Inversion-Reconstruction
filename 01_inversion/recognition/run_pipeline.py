"""
批处理主入口：黑子参数识别流水线
==================================
用法：
  python run_pipeline.py --seg 1 --limit 5        # 处理某段前 5 帧
  python run_pipeline.py --seg all                # 处理全部段
  python run_pipeline.py --file <单帧fits路径>     # 处理单帧
输出 CSV 到 OUTPUT_DIR /sunspot_records.csv。

识别量：相对光度 ΔI/I0（I0 = 日面内像素中位数，宁静区光度）。
CSV 每行含 i0、群内 ΔI/I0 极值/均值，可与绝对 DN/s 互相换算。
"""
import os
import sys
import gc
import json
import argparse
import traceback
import pandas as pd

if __package__ in (None, ""):        # 脚本运行：cd recognition && python run_pipeline.py
    import config
    import coordinate
    import load_data
    import sunspot_detect
    import sunspot_group
    import visualize
    from config import resolve_config
else:                                # 作为 recognition 包导入
    from . import config, coordinate, load_data, sunspot_detect, sunspot_group, visualize
    from .config import resolve_config


def process_frame(path, config, verbose=True):
    """
    处理单帧，返回 (record_dict, info_dict)。
    record_dict 含该帧时间与所有黑子群的统计。
    """
    cfg = resolve_config(config)
    loaded = load_data.load_with_mask(path)
    data = loaded["data"]
    header = loaded["header"]
    t_rec = loaded["t_rec"]

    segmentation = sunspot_detect.detect(header, data, config)
    records, group_labels, n_groups = sunspot_group.analyze(
        header, data, segmentation, config)

    frame_records = []
    for rec in records:
        frame_records.append({
            "t_rec": t_rec,
            "path": os.path.basename(path),
            "i0": float(segmentation.get("i0", 0.0)),
            **rec,
        })

    info = {
        "t_rec": t_rec,
        "n_groups": n_groups,
        "n_spot_components": segmentation["n_spot_components"],
        "n_umbra_components": segmentation["n_umbra_components"],
        # 全帧黑子总面积（MSH，去投影真实面积）
        "spot_area_msh_total": _spot_area_msh_total(header, segmentation["spot"]),
        "background_method": segmentation.get("background_method"),
        "group_method": cfg.GROUP_METHOD,
        "i0": float(segmentation.get("i0", 0.0)),
        "thresholds": list(segmentation.get("thresholds", ())),
    }
    return frame_records, info


def _spot_area_msh_total(header, spot_mask):
    """整帧黑子总面积（MSH，去投影真实面积）。"""
    import numpy as np
    ys, xs = np.nonzero(spot_mask)
    return coordinate.pixels_to_msh(header, ys, xs)


def collect_all_frames(config, seg_filter=None, limit=None):
    """收集指定段的所有 fits 路径。seg_filter 为 None 表示全部段。

    limit：**每段**最多收集的帧数（None 表示不限）。
    """
    paths = []
    for seg_id, seg_cfg in config.SEGMENTS.items():
        if seg_filter is not None and seg_id not in seg_filter:
            continue
        seg_dir = os.path.join(config.FITS_ROOT, seg_cfg["dir"])
        if not os.path.isdir(seg_dir):
            print(f"[warn] 段目录不存在: {seg_dir}")
            continue
        seg_paths = load_data.list_segment_fits(seg_dir)
        if limit is not None:
            seg_paths = seg_paths[:limit]
        paths.extend(seg_paths)
    return paths


def main():
    ap = argparse.ArgumentParser(description="黑子参数识别流水线")
    ap.add_argument("--file", type=str, default=None, help="单帧 fits 路径")
    ap.add_argument("--seg", type=str, default="1", help="段号，如 1 / 1,2 / all")
    ap.add_argument("--limit", type=int, default=None, help="每段最多处理帧数")
    ap.add_argument("--out", type=str, default=None, help="输出 CSV 路径")
    ap.add_argument("--meta", action="store_true", help="同时输出帧级汇总 JSON")
    args = ap.parse_args()

    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    out_csv = args.out or os.path.join(config.OUTPUT_DIR, "sunspot_records.csv")

    if args.file:
        frame_records, info = process_frame(args.file, config)
        df = pd.DataFrame(frame_records)
        df.to_csv(out_csv, index=False, na_rep="NULL")
        print(f"单帧处理完成，写入 {out_csv}")
        print(json.dumps(info, indent=2, ensure_ascii=False))
        return

    # 段过滤
    if args.seg.lower() == "all":
        seg_filter = None
    else:
        seg_filter = {int(s) for s in args.seg.split(",")}
    paths = collect_all_frames(config, seg_filter, limit=args.limit)
    print(f"收集到 {len(paths)} 帧")

    all_records = []
    all_info = []
    for i, p in enumerate(paths, 1):
        try:
            frame_records, info = process_frame(p, config, verbose=False)
            all_records.extend(frame_records)
            all_info.append(info)
            if i % 50 == 0:
                print(f"  {i}/{len(paths)} 完成, 累计 {len(all_records)} 记录")
        except Exception as e:
            print(f"[error] {p}: {e}")
            traceback.print_exc()
        finally:
            # 每帧回收：FITS/HDU 与 astropy 掩膜之间存在引用环，仅靠引用计数不会
            # 及时释放 4096² 中间数组，长时间批处理会逐渐耗尽内存（低配机器 OOM）
            gc.collect()

    df = pd.DataFrame(all_records)
    # 缺失值（如单黑子群的 tilt_deg）写成 NULL，而不是空串
    df.to_csv(out_csv, index=False, na_rep="NULL")
    print(f"批处理完成, 共 {len(df)} 条黑子群记录, 写入 {out_csv}")

    if args.meta:
        meta_path = os.path.join(config.OUTPUT_DIR, "frame_summary.json")
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(all_info, f, ensure_ascii=False, indent=2)
        print(f"帧级汇总写入 {meta_path}")


if __name__ == "__main__":
    main()
