"""临时验证：sunpy.WCS 坐标转换自洽性 + 像素面积。
用 sunpy 环境运行： E:\miniForge\envs\sunpy\python.exe recognition\_verify_wcs.py
"""
import numpy as np
import astropy.units as u
from astropy.io import fits
from astropy.wcs import WCS

P = r"f:\project_2026\solar_lightcurve_dataset_2\01_raw_fits\01_data\hmi.Ic_noLimbDark_720s.20140101_000000_TAI.1.continuum.fits"

with fits.open(P, memmap=False) as hdul:
    hdr = hdul[1].header
    data = hdul[1].data.astype(np.float32)

w = WCS(hdr)
print("CTYPE:", w.wcs.ctype)
print("CRPIX(1-indexed):", w.wcs.crpix)
print("CDELT(deg):", w.wcs.cdelt)
print("CRVAL:", w.wcs.crval)

# --- pixel -> world (HPL 经纬度) ---
# sunpy 期望 pixel 用 0-indexed 还是 1-indexed? astropy 默认 pixel->world 用 0-indexed range。
# 测试日心点 pixel = (crpix-1) 应为 (0,0) 附近。
cx = w.wcs.crpix[0] - 1.0
cy = w.wcs.crpix[1] - 1.0
# world 返回 (lon, lat) —— 但 sunpy 内部默认 R=1, 会把它当 HPC... 我们要的是 HPL。
# 用 all_pix2world 看输出
lon0, lat0 = w.all_pix2world(cx, cy, 0)
print(f"[center pixel->world] lon={lon0:.6f} lat={lat0:.6f} deg  (期望 ~0,0)")

# 沿东向 +100 像素
lon_dx, lat_dx = w.all_pix2world(cx + 100, cy, 0)
print(f"[+100px] lon={lon_dx:.6f} lat={lat_dx:.6f} deg")

# 像素尺度换算：1 像素 = cdelt1 度 = cdelt1*3600 角秒
px_deg = abs(w.wcs.cdelt[0])
px_arcsec = px_deg * 3600
print(f"像素尺度: {px_arcsec:.4f} 角秒/px")
print(f"RSUN_OBS(头) = {float(hdr['RSUN_OBS']):.3f} 角秒  -> 日面半径像素数 = {float(hdr['RSUN_OBS'])/px_arcsec:.1f} px")

# 面积: 圆面积 = pi * RSUN_OBS^2 (角秒^2)
rsun = float(hdr['RSUN_OBS'])
disk_area_arcsec2 = np.pi * rsun**2
print(f"日面面积 = {disk_area_arcsec2:.4e} 角秒^2")
print(f"单像素面积 = {px_arcsec**2:.4f} 角秒^2")
print(f"日面像素数(理论) = {disk_area_arcsec2/px_arcsec**2:.0f}")
print(f"data shape = {data.shape}")

# 检验 off-disk 像素数: 全图为 4096^2, 圆占 pi/4 比例
tot = data.size
disk_frac = np.pi / 4
print(f"实际日面像素占比理论值 π/4 = {disk_frac:.4f}")
