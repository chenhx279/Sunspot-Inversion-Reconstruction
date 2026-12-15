# -*- coding: utf-8 -*-
"""
验证修复：NaN 感知块平均 vs 旧的双线性+零填充
================================================
对同一帧，分别用「旧实现」与「新实现」降采样，比较：
  1. 512 图在边缘的亮度剖面（旧：伪暗点；新：应为 ~1.0）
  2. 黑子检测结果（旧：边缘 39 个 1px 伪检出；新：应为 0）
  3. 对真实含黑子的帧，新实现是否仍能正确检出
"""
import os
import sys
import glob
import numpy as np
import pandas as pd
import cv2
from astropy.io import fits

sys.path.insert(0, r"f:\project_2026\solar_dataset")
sys.path.insert(0, r"f:\project_2026\recognition")
import config_dataset as C
import importlib
import importlib.util
spot_mod = importlib.import_module("04_spot_truth")
import coordinate
import sunspot_detect

spec = importlib.util.spec_from_file_location(
    "ds", r"f:\project_2026\solar_dataset\02_downsample.py")
ds = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ds)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

TARGET = 512


def old_resize(data, target_size):
    """旧实现（含 NaN 零填充 bug），用于对照。"""
    nan_mask = np.isnan(data)
    filled = np.nan_to_num(data, nan=0.0)
    resized = cv2.resize(filled, (target_size, target_size),
                         interpolation=cv2.INTER_LINEAR).astype(np.float32)
    k = max(1, data.shape[0] // target_size)
    if k > 1:
        kernel = np.ones((k, k), dtype=np.float32) / (k * k)
        nan_ratio = cv2.filter2D(nan_mask.astype(np.float32), -1, kernel,
                                 borderType=cv2.BORDER_REFLECT)
        nan_ratio = cv2.resize(nan_ratio, (target_size, target_size),
                               interpolation=cv2.INTER_LINEAR)
    else:
        nan_ratio = cv2.resize(nan_mask.astype(np.float32),
                               (target_size, target_size),
                               interpolation=cv2.INTER_LINEAR)
    resized[nan_ratio > 0.5] = np.nan
    return resized


def process(t_rec_key, use_old):
    valid = pd.read_csv(os.path.join(C.P2, "valid_files.csv")).set_index("filename")
    lowres = pd.read_csv(os.path.join(C.P4, "metadata.csv")).set_index("stem").to_dict("index")
    keys = [k for k in valid.index if t_rec_key in k]
    if not keys:
        return None
    key = keys[0]
    row = valid.loc[key]
    stem = os.path.splitext(key)[0]
    split = row["split"]
    src = glob.glob(os.path.join(C.P3, split, f"{stem}*.fits"))[0]
    with fits.open(src, memmap=False) as hdul:
        ext = hdul[1] if len(hdul) > 1 else hdul[0]
        raw = ext.data.astype(np.float32)
        h0 = ext.header

    cropped, x0, y0, clen = ds.crop_solar_disk(
        raw, h0["CRPIX1"], h0["CRPIX2"], abs(h0["CDELT1"]), float(h0["RSUN_OBS"]))
    img = old_resize(cropped, TARGET) if use_old else ds.resize_with_nan(cropped, TARGET)

    geo = lowres[stem]
    hdr = spot_mod._build_geom_header(geo, row["T_REC"])
    cfg = spot_mod._Config()
    seg = sunspot_detect.detect(hdr, img, cfg)
    rho = coordinate.normalized_radius(hdr, *img.shape)
    return dict(img=img, seg=seg, rho=rho, trec=row["T_REC"], n_naN=np.isnan(img).mean())


def main():
    spot_mod._patch_detect()
    print("=" * 88)
    print("验证修复：NaN 感知块平均 (新) vs 双线性+零填充 (旧)")
    print("=" * 88)

    # ---- 活动极小年（旧实现伪检出最严重）----
    for tag, key in [("活动极小 2019-07-15", "20190715"),
                     ("活动极小 2019-06-15", "20190615"),
                     ("活动极大 2014-01-01", "20140101")]:
        print(f"\n{'#'*88}\n# {tag}\n{'#'*88}")
        for use_old in (True, False):
            r = process(key, use_old)
            if r is None:
                print("  无数据")
                continue
            seg, rho, img = r["seg"], r["rho"], r["img"]
            n = int(seg["spot"].sum())
            tag2 = "旧(INTER_LINEAR+0填充)" if use_old else "新(INTER_AREA归一化)"
            print(f"\n  [{tag2}]  {r['trec'][:10]}")
            print(f"    512 图 NaN 占比 = {r['n_naN']:.4f}")
            print(f"    检出像素数 = {n}")
            if n:
                ys, xs = np.where(seg["spot"])
                print(f"    检出像素 rho: min={rho[ys,xs].min():.4f} "
                      f"中位={np.median(rho[ys,xs]):.4f} max={rho[ys,xs].max():.4f}")
                from scipy import ndimage
                lab, nc = ndimage.label(seg["spot"], structure=np.ones((3, 3), bool))
                sizes = ndimage.sum(seg["spot"], lab, index=np.arange(1, nc + 1))
                print(f"    连通域 n={nc} 像素数中位={np.median(sizes):.0f} max={sizes.max():.0f}")
            # 日盘内边缘亮度（rho in [0.96,0.995]，物理上应接近 1.0，仅受临边昏暗）
            m = (rho >= 0.96) & (rho < 0.995) & np.isfinite(img)
            if m.sum():
                v = img[m]
                print(f"    rho∈[0.96,0.995) 亮度: 中位={np.median(v):.4f} "
                      f"p1={np.percentile(v,1):.4f} min={v.min():.4f}")

    # ---- 汇总：边缘伪检出随 rho 的变化 ----
    print(f"\n{'='*88}")
    print("汇总：边缘伪检出像素数 vs rho 阈值（2019-07-15）")
    print(f"{'='*88}")
    print(f"  {'rho_max':>8} | {'旧 保留像素':>12} | {'新 保留像素':>12}")
    print("  " + "-" * 44)
    ro = process("20190715", True)
    rn = process("20190715", False)
    for rm in [1.0, 0.999, 0.995, 0.99, 0.98, 0.95]:
        ko = int((ro["seg"]["spot"] & (ro["rho"] < rm)).sum())
        kn = int((rn["seg"]["spot"] & (rn["rho"] < rm)).sum())
        print(f"  {rm:>8.3f} | {ko:>12d} | {kn:>12d}")

    # ---- 保存对比图 ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    for j, (use_old, r) in enumerate([(True, ro), (False, rn)]):
        ax = axes[j, 0]
        ax.imshow(r["img"], cmap="gray", vmin=0.1, vmax=1.3)
        ax.set_title(("① 旧实现" if use_old else "② 新实现") + f"  (NaN={r['n_naN']:.2f})",
                     fontsize=11)
        ax.set_xticks([]); ax.set_yticks([])
        ax = axes[j, 1]
        dI = r["img"] - np.nanmedian(r["img"][np.isfinite(r["img"])])
        im = ax.imshow(dI, cmap="RdBu_r", vmin=-0.3, vmax=0.3)
        ax.contour(r["seg"]["spot"], levels=[0.5], colors="k", linewidths=0.8)
        plt.colorbar(im, ax=ax, fraction=0.046)
        n = int(r["seg"]["spot"].sum())
        ax.set_title(f"ΔI  检出={n} px", fontsize=11)
        ax.set_xticks([]); ax.set_yticks([])
        ax = axes[j, 2]
        g = coordinate.disk_geometry(
            spot_mod._build_geom_header(
                pd.read_csv(os.path.join(C.P4, "metadata.csv")).set_index("stem").to_dict("index")[
                    "hmi.Ic_noLimbDark_720s.20190715_000000_TAI.3.continuum"],
                r["trec"]))
        R = 1.0 / g["rho_per_px"]
        cx, cy = g["cx"], g["cy"]
        y0 = int(cy - 45); y1 = int(cy + 45)
        x1 = int(cx + R + 3); x0 = int(cx + R - 25)
        sub = r["img"][y0:y1, x0:x1]
        ax.imshow(sub, cmap="gray", vmin=0.1, vmax=1.3, extent=(x0, x1, y1, y0),
                  interpolation="nearest")
        subm = r["seg"]["spot"][y0:y1, x0:x1]
        if subm.any():
            ax.contour(subm.astype(float), levels=[0.5], colors="red",
                       linewidths=1.5, extent=(x0, x1, y1, y0))
        ax.set_title("东边缘放大 (红=检出)", fontsize=11)
        ax.set_xticks([]); ax.set_yticks([])
    plt.tight_layout()
    out = os.path.join(C.OUTPUT_ROOT, "verify_downsample_fix.png")
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print(f"\n✓ 对比图已存: {out}")


if __name__ == "__main__":
    main()
