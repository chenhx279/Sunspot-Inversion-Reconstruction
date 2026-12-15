"""
诊断脚本：检查 FITS 文件的头信息
"""

from astropy.io import fits
import numpy as np
import glob
import os

# 获取第一个 FITS 文件
base_path = r"f:\project_2026\solar_lightcurve_dataset_2"
source_dir = os.path.join(base_path, "01_raw_fits", "01_data")
fits_files = sorted(glob.glob(os.path.join(source_dir, "*.fits")))

if fits_files:
    fits_file = fits_files[0]
    print(f"检查文件: {fits_file}\n")
    
    with fits.open(fits_file) as hdul:
        print(f"\nHDU 数量: {len(hdul)}")
        
        for i, hdu in enumerate(hdul):
            print(f"\n{'='*80}")
            print(f"HDU {i}: {type(hdu).__name__}")
            print(f"{'='*80}")
            
            header = hdu.header
            
            print("\n所有头信息:")
            header = hdu.header
            for key in sorted(header.keys()):
                try:
                    print(f"{key:20s} = {header[key]}")
                except:
                    pass
                    
            if hdu.data is not None:
                print(f"\n数据形状: {hdu.data.shape}")
                print(f"数据类型: {hdu.data.dtype}")
                if hdu.data.size > 0:
                    valid_data = hdu.data[~np.isnan(hdu.data)]
                    if len(valid_data) > 0:
                        print(f"数据范围: [{valid_data.min()}, {valid_data.max()}]")
                        print(f"NaN 比例: {np.isnan(hdu.data).sum() / hdu.data.size:.1%}")
            else:
                print("无数据")
else:
    print("没有找到 FITS 文件")
