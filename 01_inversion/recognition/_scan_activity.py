"""扫描一段时间内本影占比最高的帧，用于标定阈值。
用 sunpy 环境运行。抑制 datfix 警告，并复用坐标网格以提速。
"""
import numpy as np, glob, os, warnings
from astropy.io import fits
from astropy.wcs import WCS
warnings.filterwarnings("ignore")

root = r"f:\project_2026\solar_lightcurve_dataset_2\03_preprocessed_fits\01_data"
files = sorted(glob.glob(os.path.join(root, "*.fits")))
print("total files:", len(files))

# 预处理坐标网格（对全部帧复用同一参考网格；每帧仍用各自 WCS 转经纬度）
def on_disk_mask(data, hdr):
    w = WCS(hdr, fix=False)
    rsun = float(hdr['RSUN_OBS'])
    px_arcsec = abs(w.wcs.cdelt[0]) * 3600.0
    cx = w.wcs.crpix[0] - 1.0
    cy = w.wcs.crpix[1] - 1.0
    ny, nx = data.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    rr = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) * px_arcsec
    rho = rr / rsun
    return np.isfinite(data) & (rho < 1.0)

results = []
for i, f in enumerate(files[:200]):
    with fits.open(f, memmap=False) as hdul:
        hdr = hdul[1].header
        data = hdul[1].data.astype(np.float32)
    mask = on_disk_mask(data, hdr)
    tot = mask.sum()
    vals = data[mask]
    frac_umbra = (vals < 0.35).sum() / tot
    frac_spot = (vals < 0.6).sum() / tot
    results.append((frac_umbra, frac_spot, os.path.basename(f)))
    if i % 50 == 0:
        print(f"  {i}/{len(files)}")

results.sort(reverse=True)
print("\n本影占比最高的 10 帧:")
for r in results[:10]:
    print(f"  umbra={r[0]:.4f} spot={r[1]:.4f}  {r[2]}")
