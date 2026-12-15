"""
数据加载模块：读取 03_preprocessed_fits 下的 FITS 文件。
==================================================
读取 HDU[1]（CompImageHDU，RICE 压缩，PrimaryHDU 为空），
恢复 float32 数组与头，提取有效掩膜与 WCS。
"""
import os
import numpy as np
from astropy.io import fits

if __package__ in (None, ""):        # 脚本 / 扁平模块运行（向后兼容）
    import coordinate
else:                                # 作为 recognition 包导入
    from . import coordinate


def list_segment_fits(seg_dir):
    """列出某段（如 01_data）下所有 .fits 文件全路径。"""
    return sorted(
        os.path.join(seg_dir, f)
        for f in os.listdir(seg_dir)
        if f.lower().endswith(".fits")
    )


def load_fits(path):
    """
    读取 FITS，返回 (data, header)。
    data 为 float32，shape=(ny,nx)。
    """
    with fits.open(path, memmap=True) as hdul:
        # 数据在 HDU[1]
        data = hdul[1].data.astype(np.float32)
        header = hdul[1].header
    return data, header


def load_with_mask(path):
    """
    读取 FITS 并构建日面内有效像素掩膜。
    返回 dict：data, header, mask（日面内 & 有限值）, time(T_REC), seg
    """
    data, header = load_fits(path)
    ny, nx = data.shape
    mask = coordinate.disk_mask(header, ny, nx, data=data)
    t_rec = header.get("T_REC", header.get("DATE-OBS", ""))
    return {
        "path": path,
        "data": data,
        "header": header,
        "mask": mask,
        "t_rec": t_rec,
    }
