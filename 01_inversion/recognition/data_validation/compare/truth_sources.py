# -*- coding: utf-8 -*-
"""
外部官方黑子参数真值（ground truth）读取模块。

两个真值来源
------------
1. **NOAA / USAF-MWL 逐日黑子群报告**（``truth_cache/srsYYYY.txt``）
   来源：NOAA NCEI ``space-weather/solar-data/solar-features/sunspot-regions/usaf_mwl/``
   这是各类天文台每日目视观测的合集，字段与原版 SRS（Solar Region Summary）一致：
       日期(1YYMMDD) 时刻(HHMM) 位置(lat+lon) 磁型 NOAA# 苏黎世型 LL NN 面积 Lo ...
   可对比字段：经纬度 / 黑子数 NN / 面积 Area(MSH) / NOAA 活动区号。
   覆盖 1981-2016，因此对应本项目 01_data(2013-2015) 与 02_data(2016)。

2. **SDO/HMI SHARP**（``hmi.sharp_720s``，JSOC 在线查询）
   来源：``http://jsoc.stanford.edu/cgi-bin/ajax/jsoc_info``
   与本项目图像**同源**（同一台 HMI），字段：
       LON_FWT / LAT_FWT —— 磁通量加权质心的 Stonyhurst 经纬度（与 recognition 同约定）
       AREA             —— 黑子半影+本影（强场）面积，μHem
       AREA_ACR         —— 强场像元面积，μHem
       NOAA_ARS         —— 对应的 NOAA 活动区号
   覆盖 2010 年至今，因此 5 个段全覆盖。

单位说明
--------
``usaf_mwl`` 的 Area 与 SHARP 的 AREA/AREA_ACR 都是 ``μHem``，即本项目使用的 ``MSH``
（millionths of a solar hemisphere），**数值可直接与 ``area_spot_msh`` 比较**。
注意两者口径不同：目视面积是观测者沿视线看到的总黑子面积（已做临边昏暗/投影修正），
SHARP AREA 是强场像元的球面面积，二者都不等于我们的阈值分割面积 —— 见
``compare_summary.json`` 中的比值统计。
"""

import os
import re
import json
import urllib.request

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "truth_cache")

USAF_MWL_URL = ("https://www.ngdc.noaa.gov/stp/space-weather/solar-data/"
                "solar-features/sunspot-regions/usaf_mwl/"
                "usaf_solar-region-reports_{year}.txt")
JSOC_URL = ("http://jsoc.stanford.edu/cgi-bin/ajax/jsoc_info"
            "?ds=hmi.sharp_720s%5B%5D%5B{rec}%5D&op=rs_list"
            "&key=T_REC,HARPNUM,AREA,AREA_ACR,LAT_FWT,LON_FWT,NOAA_ARS")

# usaf_mwl 行：按空白切分后固定 13 字段
#   0 日期(1YYMMDD) 1 时刻 2 位置 3 磁型 4 NOAA# 5 苏黎世型
#   6 LL 7 NN(黑子数) 8 面积(μHem) 9 Lo 10 ? 11 ? 12 台站
_LINE_RE = re.compile(r"^\d{8} \d{4} ")


def _download(url, path, timeout=180):
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return path
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = r.read()
    with open(path, "wb") as f:
        f.write(data)
    return path


def parse_location(tok):
    """'N19W55' / 'S14E05' / '////' -> (lat, lon)。Stonyhurst：E 为负、W 为正。"""
    m = re.match(r"^([NS])(\d{2})([EW])(\d{2})$", tok.strip())
    if not m:
        return None, None
    lon_s, lon_d = m.group(3), int(m.group(4))
    lat = int(m.group(2)) * (1 if m.group(1) == "N" else -1)
    lon = lon_d * (-1 if lon_s == "E" else 1)
    return lat, lon


def load_usaf_mwl(years, cache=CACHE):
    """
    读取 USAF/MWL 逐日报告，返回 list[dict]：
        date='YYYY-MM-DD', time='HHMM', lat, lon, noaa='12246', zurich='HAX',
        nn=<黑子数>, area=<MSH>, station='2LEAR'
    """
    os.makedirs(cache, exist_ok=True)
    out = []
    for y in years:
        path = os.path.join(cache, f"srs{y}.txt")
        try:
            _download(USAF_MWL_URL.format(year=y), path)
        except Exception as e:
            print(f"[truth] {y} 下载失败: {e}")
            continue
        for line in open(path, encoding="utf-8", errors="replace"):
            if not _LINE_RE.match(line):
                continue
            f = line.split()
            if len(f) < 9:
                continue
            yy, mm, dd = f[0][2:4], f[0][4:6], f[0][6:8]
            lat, lon = parse_location(f[2])
            if lat is None:
                continue
            try:
                nn = int(f[7])
                area = float(f[8])
            except ValueError:
                continue
            noaa = f[4] if f[4].isdigit() else None
            out.append({
                "date": f"20{yy}-{mm}-{dd}",
                "time": f[1],
                "lat": lat,
                "lon": lon,
                "noaa": noaa,
                "zurich": f[5],
                "nn": nn,
                "area": area,
                "station": f[-1],
            })
    return out


def select_nearest_time(entries, date, target_utc_min=0.0):
    """
    同一天有多个台站/时刻的观测。取**最接近目标 UT 时刻**（默认 00:00）的那一组，
    返回该组的所有活动区（list[dict]）。

    recognition 的帧时刻是 00:00 TAI（≈ 前一日 23:59:57 UT），因此与当日的
    00:00 观测最可比；若当日无早间观测，则退化为当日最早的一次。
    """
    day = [e for e in entries if e["date"] == date]
    if not day:
        return []
    by_time = {}
    for e in day:
        by_time.setdefault(e["time"], []).append(e)
    tm = min(by_time, key=lambda t: abs(
        (int(t[:2]) * 60 + int(t[2:]) + 1440 if int(t[:2]) * 60 + int(t[2:]) > 720
         else int(t[:2]) * 60 + int(t[2:])) - target_utc_min))
    return by_time[tm]


def fetch_sharp(rec, cache=CACHE):
    """
    查询 JSOC ``hmi.sharp_720s`` 在该时刻的全部 HARP，返回 list[dict]：
        t_rec, harpnum, area, area_acr, lat, lon, noaa
    ``rec`` 形如 ``2015.01.01_00:00:00_TAI``。
    """
    os.makedirs(cache, exist_ok=True)
    safe = rec.replace(":", "").replace(".", "")
    path = os.path.join(cache, f"sharp_{safe}.json")
    if not (os.path.exists(path) and os.path.getsize(path) > 0):
        req = urllib.request.Request(JSOC_URL.format(rec=rec),
                                     headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=120) as r:
            data = r.read()
        with open(path, "wb") as f:
            f.write(data)
    with open(path, "r", encoding="utf-8") as f:
        js = json.load(f)
    if js.get("status") != 0:
        return []
    cols = {k["name"]: k["values"] for k in js.get("keywords", [])}
    if "HARPNUM" not in cols:
        return []
    out = []
    n = len(cols["HARPNUM"])
    for i in range(n):
        def g(k, cast=float):
            v = cols.get(k, [None] * n)[i]
            if v in (None, "MISSING", ""):
                return None
            try:
                return cast(v)
            except (TypeError, ValueError):
                return None
        lon = g("LON_FWT")
        lat = g("LAT_FWT")
        if lon is not None and lon > 180.0:
            lon -= 360.0
        out.append({
            "t_rec": rec,
            "harpnum": g("HARPNUM", int),
            "area": g("AREA"),
            "area_acr": g("AREA_ACR"),
            "lat": lat,
            "lon": lon,
            "noaa": (cols.get("NOAA_ARS", [None] * n)[i]
                     if cols.get("NOAA_ARS", [None] * n)[i] != "MISSING" else None),
        })
    return out
