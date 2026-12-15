# -*- coding: utf-8 -*-
"""
步骤④：黑子参数真值提取（数量最小原则，取主导群）
====================================================
复用 recognition 包：sunspot_detect 分割 + sunspot_group 聚类/面积/倾角 + coordinate 坐标。
每帧只取 "area_spot_frac 最大" 的主导群作为单一状态 q(t) = (λ, φ, A_u, A_p, γ)。

阈值经 `build_config()` 显式注入 recognition（512 图专用像素口径），不再使用
对模块全局变量的隐式 patch。

输出 06_master_records/master_records.csv（每帧主导群参数 + 时间 + B0/L0/P + split）。
"""
import os
import sys
import numpy as np
import pandas as pd
from astropy.io import fits
from tqdm import tqdm

import config_dataset as C

# 避免 GBK 控制台编码错误
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# 复用 recognition 包。
# 显式 loader：把项目根目录（recognition 的父目录）加入 sys.path，随后按包导入。
# 取代旧的「把 recognition 目录塞进 sys.path 再 import sunspot_detect」扁平写法
# —— 那会让 `config`/`coordinate` 这类通用名参与全局命名空间竞争，且 patch 阈值
# 时无任何显式契约。
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from recognition import coordinate, sunspot_detect, sunspot_group
from recognition.config import DetectionConfig


def build_config():
    """
    512×512 图专用的显式配置。

    ⚠️ 像素口径阈值必须随分辨率换算：4096 图 (50/50/100) → 512 图 (1/6/2)
       （线性 /8、面积 /64，见 config_dataset.py）。
    """
    return DetectionConfig(
        BACKGROUND_METHOD=C.BACKGROUND_METHOD,
        UMBRA_DELTA=C.UMBRA_DELTA,
        PENUMBRA_DELTA=C.PENUMBRA_DELTA,
        MIN_SPOT_AREA_PX=C.MIN_SPOT_AREA_PX,
        GROUP_GAP_PX=C.GROUP_GAP_PX,
        MIN_GROUP_AREA_PX=C.MIN_GROUP_AREA_PX,
        UMBRA_THRESHOLD=0.35,
        PENUMBRA_THRESHOLD=0.60,
    )


def _Config():
    """[已弃用] 等价于 build_config()；保留以兼容旧诊断脚本的 `_Config()` 调用。"""
    return build_config()


def _patch_detect():
    """[已弃用] 空操作。

    历史上用于把 512 尺度阈值写回 sunspot_detect / sunspot_group 的模块全局
    变量；现在阈值随 config 显式传入并被直接读取，故不再需要。保留本名字仅为
    让仍会调用它的旧诊断脚本（06/08~14 等）继续可运行。
    """


def dominant_group_properties(header, data, segmentation, config):
    """
    对黑子分割结果聚类，返回面积最大群的物理属性。
    """
    spot_mask = segmentation["spot"]
    # 群聚类
    group_labels, n_groups = sunspot_group.cluster_groups(spot_mask, header, config)
    if n_groups == 0:
        # 宁静帧：无黑子
        return {
            "has_spot": False,
            "lon": np.nan, "lat": np.nan,
            "area_umbra_frac": 0.0, "area_penumbra_frac": 0.0,
            "area_spot_frac": 0.0, "tilt_deg": np.nan,
            "n_groups": 0,
        }

    # 计算所有群属性
    umbra_mask = segmentation["umbra"]
    penumbra_mask = segmentation["penumbra"]
    records = sunspot_group.compute_group_properties(
        header, data, spot_mask, umbra_mask, penumbra_mask,
        group_labels, n_groups, config)

    if not records:
        return {"has_spot": False, "lon": np.nan, "lat": np.nan,
                "area_umbra_frac": 0.0, "area_penumbra_frac": 0.0,
                "area_spot_frac": 0.0, "tilt_deg": np.nan, "n_groups": 0}

    # 取面积最大主导群
    dom = max(records, key=lambda r: r["area_spot_frac"])
    dom["has_spot"] = True
    dom["n_groups"] = n_groups
    return dom


def _t_rec_to_iso(t_rec):
    """'2014.01.01_00:00:00.000_TAI' -> '2014-01-01T00:00:00'。"""
    s = str(t_rec).replace("_TAI", "")
    date_part, time_part = s.split("_", 1)
    date_part = date_part.replace(".", "-")
    time_part = time_part.split(".")[0]
    return f"{date_part}T{time_part}"


def _build_geom_header(geo_row, t_rec):
    """
    构造供 coordinate 使用的 header（含 WCS 卡，512 图缩放后几何）。
    coordinate.disk_geometry 用 WCS(header).wcs.cdelt 求像素尺度，
    故必须补全 CTYPE/CUNIT/CRVAL 等 WCS 卡。
    DATE-OBS 用 ISO 格式（astropy Time 可解析）。
    """
    cdelt = float(geo_row["CDELT1"])       # 缩放后角秒/像素
    hdr = {
        "CTYPE1": "HPLN-TAN", "CTYPE2": "HPLT-TAN",
        "CUNIT1": "arcsec", "CUNIT2": "arcsec",
        "CRVAL1": 0.0, "CRVAL2": 0.0,
        "CRPIX1": float(geo_row["CRPIX1"]),
        "CRPIX2": float(geo_row["CRPIX2"]),
        "CDELT1": cdelt, "CDELT2": cdelt,
        "RSUN_OBS": float(geo_row["RSUN_OBS"]),
        "NAXIS1": C.TARGET_SIZE, "NAXIS2": C.TARGET_SIZE,
        "T_REC": t_rec,
        "DATE-OBS": _t_rec_to_iso(t_rec),
    }
    return hdr


def main():
    print("=" * 80)
    print("步骤④：黑子参数真值提取（主导群，512 图）")
    print("=" * 80)
    os.makedirs(C.P6, exist_ok=True)

    valid = pd.read_csv(os.path.join(C.P2, "valid_files.csv"))
    lowres_meta = pd.read_csv(os.path.join(C.P4, "metadata.csv"))
    lowres_map = lowres_meta.set_index("stem").to_dict("index")
    print(f"合格帧数: {len(valid)}")

    config = build_config()
    records, errors = [], []
    for idx in tqdm(range(len(valid)), desc="黑子真值", ncols=80):
        row = valid.iloc[idx]
        split = row["split"]
        stem = os.path.splitext(row["filename"])[0]
        src = os.path.join(C.P4, split, f"{stem}.npy")
        geo_row = lowres_map.get(stem)
        if geo_row is None:
            errors.append(f"无降分辨率几何 {stem}")
            continue
        try:
            data = np.load(src).astype(np.float32)   # 512×512 DN/s
        except Exception as e:
            errors.append(f"读取失败 {stem}: {e}")
            continue

        header = _build_geom_header(geo_row, row["T_REC"])
        segmentation = sunspot_detect.detect(header, data, config)
        dom = dominant_group_properties(header, data, segmentation, config)

        # 观测时刻的 B0/L0/P（用于自转坐标归一化）
        try:
            b0, l0, p = coordinate._obs_angles(header)
        except Exception:
            b0, l0, p = np.nan, np.nan, np.nan

        records.append({
            "T_REC": row["T_REC"], "split": split, "filename": row["filename"],
            "has_spot": dom.get("has_spot", False),
            "lon": dom.get("lon", np.nan),
            "lat": dom.get("lat", np.nan),
            "area_umbra_frac": dom.get("area_umbra_frac", 0.0),
            "area_penumbra_frac": dom.get("area_penumbra_frac", 0.0),
            "area_spot_frac": dom.get("area_spot_frac", 0.0),
            "tilt_deg": dom.get("tilt_deg", np.nan),
            "n_groups": dom.get("n_groups", 0),
            "B0": b0, "L0": l0, "P": p,
        })

    df = pd.DataFrame(records)
    out_csv = os.path.join(C.P6, "master_records.csv")
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    n_spot = int(df["has_spot"].sum())
    print(f"\n✓ {out_csv}  共 {len(df)} 帧，含黑子 {n_spot} 帧 "
          f"({n_spot/len(df):.1%})，失败 {len(errors)}")


if __name__ == "__main__":
    main()
