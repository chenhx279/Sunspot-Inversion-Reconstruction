"""强度诊断：确定本影/半影阈值。
统一用 astropy WCS 的 cdelt(度) 换算角秒。用 sunpy 环境运行。
"""
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

F = r"f:\project_2026\solar_lightcurve_dataset_2\03_preprocessed_fits\01_data\hmi.Ic_noLimbDark_720s.20141124_000000_TAI.1.continuum.fits"

with fits.open(F, memmap=False) as hdul:
    hdr = hdul[1].header
    data = hdul[1].data.astype(np.float32)

w = WCS(hdr)
rsun = float(hdr['RSUN_OBS'])                  # arcsec
px_arcsec = abs(w.wcs.cdelt[0]) * 3600.0       # cdelt[度]*3600 = arcsec
cx = w.wcs.crpix[0] - 1.0
cy = w.wcs.crpix[1] - 1.0
print(f"px_arcsec={px_arcsec:.4f}  rsun={rsun:.2f}  disk_r_px={rsun/px_arcsec:.1f}")

ny, nx = data.shape
yy, xx = np.mgrid[0:ny, 0:nx]
rr = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) * px_arcsec * 1.0   # arcsec
rho = rr / rsun
valid = np.isfinite(data)
on_disk = valid & (rho < 1.0)
print(f"on_disk valid pixels: {on_disk.sum()} ({100*on_disk.sum()/data.size:.1f}%)")

vals = data[on_disk]
print(f"min={vals.min():.3f} max={vals.max():.3f} mean={vals.mean():.3f}")

# 径向环中位数 (临边暗化)
print("\n径向环中位数 (rho):")
for i in range(10):
    m = on_disk & (rho >= i/10) & (rho < (i+1)/10)
    if m.sum() > 0:
        med = np.median(data[m]); ql = np.percentile(data[m], 1); qh = np.percentile(data[m], 99)
        print(f"  [{i/10:.1f},{(i+1)/10:.1f})  med={med:.3f} p1={ql:.3f} p99={qh:.3f} n={m.sum()}")

print("\n暗像素 (black) 计数：")
tot_n = on_disk.sum()
for th in [0.15,0.2,0.25,0.3,0.35,0.4,0.5,0.6]:
    cnt = (data[on_disk] < th).sum()
    print(f"  < {th}: {cnt} px ({100*cnt/tot_n:.4f}%)")
