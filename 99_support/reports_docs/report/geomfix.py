# -*- coding: utf-8 -*-
"""
geomfix.py —— 真值经度口径修正 + 正确的像素↔日面坐标
======================================================
⚠️ 结论：`recognition/coordinate.pix_to_helio` 的**经度符号是反的**
（纬度正确）。证据见 report/report.md「真值口径核查」一节：

    pixel offset (arcsec)   WCS(官方)   pix_to_helio
        (0, 0)                 0.06        182.14 (= L0)   ✓
        (+500, 0)            -30.70        212.92          ✗ 符号相反
        (-500, 0)            +30.81        151.22          ✗ 符号相反
        纬度                   一致         一致            ✓

即代码算出的 δ_code = L0 − Λ，故

    Λ_true = 2·L0 − lon_code          （Stonyhurst 经度，度）

旁证：2017–2018 相邻日个体跟踪 498 对，
`d(lon_code)/dt = −26.4 °/day ≈ 2×(自转速率)`，而 `d(lon_code − 2·L0)/dt ≈ +0.01`。

本模块提供
    fix_lon(lon_code, L0)      真值经度修正
    wcs_512(meta_row)          用元数据构造 512×512 图的正确 WCS（sunpy）
    helio_to_pix / pix_to_helio 正确的正反变换（供标注图使用）
"""
import math

import numpy as np

# 512 图的 WCS 关键卡（由 04_lowres_images/metadata.csv 提供）
_ARCSEC = 1.0 / 3600.0


def fix_lon(lon_code, L0):
    """recognition 输出的经度 → 物理一致的 Stonyhurst 经度 Λ。"""
    lon_code = np.asarray(lon_code, float)
    L0 = np.asarray(L0, float)
    return np.mod(2.0 * L0 - lon_code, 360.0)


def wrap180(a):
    return (np.asarray(a, float) + 180.0) % 360.0 - 180.0


def ang_sep(lon1, lat1, lon2, lat2):
    """球面角距（度）—— 标准余弦定理。"""
    a1, a2, b1, b2 = map(np.radians, (lat1, lat2, lon1, lon2))
    c = (np.sin(a1) * np.sin(a2)
         + np.cos(a1) * np.cos(a2) * np.cos(b1 - b2))
    return np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))


# ------------------------------------------------------------------ WCS
def wcs_512(meta_row):
    """
    用 04_lowres_images/metadata.csv 的一行构造太阳 WCS（正确、不依赖有 bug 的函数）。

    必需列：CRPIX1, CRPIX2, CDELT1(arcsec/px), RSUN_OBS
    """
    from astropy.wcs import WCS
    w = WCS(naxis=2)
    w.wcs.ctype = ["HPLN-TAN", "HPLT-TAN"]
    w.wcs.cunit = ["arcsec", "arcsec"]
    w.wcs.crval = [0.0, 0.0]
    w.wcs.crpix = [float(meta_row["CRPIX1"]), float(meta_row["CRPIX2"])]
    cd = float(meta_row["CDELT1"])
    w.wcs.cdelt = [cd, cd]
    w.wcs.dateobs = str(meta_row.get("T_REC", "")).replace(".", "-", 2)[:19]
    return w


def pix_to_helio_wcs(w, obs_time, x_pix, y_pix, rsun_arcsec=None):
    """
    像素(0-indexed, 与 numpy 一致) → Stonyhurst (lon, lat)，单位度。
    ⚠️ astropy 的 pixel 坐标是 0-indexed；WCS 的 CRPIX 是 1-indexed，
       这里用 `pixel_to_world` 直传 0-indexed 即可（astropy 内部自洽）。
    """
    import warnings
    from astropy.coordinates import SkyCoord
    from astropy.time import Time
    import astropy.units as u
    import sunpy.coordinates  # noqa: F401  (注册坐标系)
    from sunpy.coordinates import frames

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sc = SkyCoord(w.pixel_to_world(x_pix, y_pix))
        hg = sc.transform_to(
            frames.HeliographicStonyhurst(obstime=Time(obs_time)))
    return float(hg.lon.deg), float(hg.lat.deg)


def helio_to_pix_wcs(w, obs_time, lon_deg, lat_deg):
    """Stonyhurst (lon, lat) → 像素(0-indexed)。"""
    import warnings
    from astropy.coordinates import SkyCoord
    from astropy.time import Time
    import astropy.units as u
    import sunpy.coordinates  # noqa: F401
    from sunpy.coordinates import frames

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        hg = SkyCoord(lon_deg * u.deg, lat_deg * u.deg,
                      frame=frames.HeliographicStonyhurst(
                          obstime=Time(obs_time)))
        hp = hg.transform_to(w.pixel_to_world(0, 0).frame)
        x, y = w.world_to_pixel(hp)
    return float(x), float(y)


# ------------------------------------------------------------------ numpy 快版
def pix_to_helio_fast(meta_row, obs_B0L0P, x, y):
    """
    纯 numpy 版（批量、无 sunpy 依赖），已验证与 WCS 一致（经度符号已改正）。

    obs_B0L0P : (B0, L0, P) 度
    返回 (lon, lat) Stonyhurst。
    """
    b0, L0, p = [np.radians(v) for v in obs_B0L0P]
    cx = float(meta_row["CRPIX1"]) - 1.0
    cy = float(meta_row["CRPIX2"]) - 1.0
    cd = float(meta_row["CDELT1"])
    rsun = float(meta_row["RSUN_OBS"])

    dx = (np.asarray(x, float) - cx) * cd / rsun
    dy = -(np.asarray(y, float) - cy) * cd / rsun
    rho2 = dx * dx + dy * dy
    ok = rho2 < 1.0

    xr = dx * np.cos(p) + dy * np.sin(p)
    yr = -dx * np.sin(p) + dy * np.cos(p)
    arc = np.sqrt(np.clip(1.0 - xr * xr - yr * yr, 0.0, None))
    yh = yr * np.cos(b0) + arc * np.sin(b0)
    xh = xr
    lat = np.arcsin(np.clip(yh, -1.0, 1.0))
    den = np.sqrt(np.clip(1.0 - xh * xh - yh * yh, 0.0, None))
    # ⚠️ 负号：HMI 图上 +x 指向**东**（与 Stonyhurst 经度增加方向相反）
    lon_lc = np.arctan2(-xh, den)
    lon = np.degrees(lon_lc) + np.degrees(L0)
    out_lon = np.where(ok, lon, np.nan)
    out_lat = np.where(ok, np.degrees(lat), np.nan)
    return out_lon, out_lat


def helio_to_pix_fast(meta_row, obs_B0L0P, lon_deg, lat_deg):
    """numpy 快版：Stonyhurst (lon, lat) → 像素(0-indexed)。"""
    b0, L0, p = [np.radians(v) for v in obs_B0L0P]
    cx = float(meta_row["CRPIX1"]) - 1.0
    cy = float(meta_row["CRPIX2"]) - 1.0
    cd = float(meta_row["CDELT1"])
    rsun = float(meta_row["RSUN_OBS"])

    lon_lc = np.radians(np.asarray(lon_deg, float)) - L0
    lat = np.radians(np.asarray(lat_deg, float))
    xh = -np.cos(lat) * np.sin(lon_lc)
    yh = np.sin(lat)
    den = np.cos(lat) * np.cos(lon_lc)
    xr = xh
    yr = np.where(np.abs(np.cos(b0)) > 1e-9,
                  (yh - den * np.sin(b0)) / np.cos(b0), 0.0)
    dx = xr * np.cos(p) - yr * np.sin(p)
    dy = xr * np.sin(p) + yr * np.cos(p)
    x = cx + dx * rsun / cd
    y = cy - dy * rsun / cd
    return x, y
