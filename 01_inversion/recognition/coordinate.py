"""
坐标转换模块：像素坐标 <-> 日面经纬度（Heliographic **Stonyhurst**, HGS）
==================================================
利用 FITS 头的几何信息（CRPIX、CDELT/CD、CROTA2/PC、RSUN_OBS）与观测时刻的
太阳倾角 B0，将图像像素坐标转换为**日面 Stonyhurst 经纬度**。

背景：
  HMI 连续谱图像是"太阳圆盘正对投影"，但 FITS 头里没有可直接用的
  B0/L0（`HGLN_OBS` 为空），因此 `all_pix2world` 得到的只是一组平面角秒，
  不能当经纬度用（实测日面边缘纬度仅 0.24°）。这里用标准日面观测几何
  手动换算，并且**只输出 HGS**：

    lon = 0 在观测时刻的中央子午线，向西为正，日面可见范围内恒为 [-90°, +90°]
    lat = 日面纬度，[-90°, +90°]

  即：**不再是 Carrington 经度**（旧实现加上了 L0，输出实际是 Carrington 经度）。

公式（标准日面观测几何）：
  1. 像素 -> 日面**平面**归一化坐标 (dx, dy)，以日心为原点，单位为 R_sun：
       方向由 WCS 的 pixel_scale_matrix 决定（等价于 PC/CD 矩阵 + CROTA2）
         dx : 日面西为正；dy : 日面北为正
         rho = sqrt(dx^2+dy^2)                          # 归一化日心距
     HPLN/HPLT 轴按定义已对齐太阳西/北，**位置角 P 已含在 WCS 旋转里**，
     所以这里不再单独施加 P（旧实现重复施加，临边处最大偏 ~1.8°）。
  2. B0 倾斜校正（观测系 -> 太阳自转轴系）
  3. 求 Stonyhurst 经纬度：lat=arcsin(yh), lon=arctan2(xh, zh)   ← 不加 L0

其中 B0 由 sunpy.coordinates.sun 从 DATE-OBS 每帧计算。
`_obs_angles` 仍会同时返回 L0 / P，供下游做自转相位归一化，但**经纬度换算不再使用**。
"""
import numpy as np
from astropy.wcs import WCS

from functools import lru_cache


def build_wcs(header):
    """从 FITS 头构建 WCS 对象。"""
    return WCS(header, fix=False)   # fix=False 避免 datfix 反复改写日期警告


def _obs_angles(header):
    """
    从 DATE-OBS 计算观测时刻的日面倾角参数 B0 / L0 / P（度）。
    使用 sunpy 内置星历表，不依赖网络。

    sunpy 的 B0/L0/P 计算单次开销较大（~0.1-0.3 s），而一圈图里每个黑子群都要
    调一次坐标换算；按观测日期做记忆化，一帧只算一次。
    """
    date = header.get("DATE-OBS") or header.get("T_REC")
    return _obs_angles_cached(str(date))


@lru_cache(maxsize=64)
def _obs_angles_cached(date):
    """按日期字符串缓存的 B0 / L0 / P 计算（返回元组，可哈希）。"""
    from astropy.time import Time
    from sunpy.coordinates import sun
    t = Time(date)
    return (float(sun.B0(t).deg), float(sun.L0(t).deg), float(sun.P(t).deg))


def plane_offsets(header, x_pix, y_pix, geom=None):
    """
    像素坐标(0-indexed) -> 日面**平面**归一化坐标 (dx, dy)，以日心为原点、单位为 R_sun。

      dx : 日面**西**为正；dy : 日面**北**为正；rho = hypot(dx, dy) < 1 即日面内

    方向不靠"像素 x 增大就是西"这种假设，而是取 WCS 的 pixel_scale_matrix
    （已包含 CDELT + CROTA2/PC），因此图像的镜像/旋转（本项目的 CROTA2≈180°）
    与位置角 P 都会被正确吸收。
    """
    g = disk_geometry(header) if geom is None else geom
    cx, cy, rsun = g["cx"], g["cy"], g["rsun_arcsec"]
    dxp = np.asarray(x_pix, dtype=float) - cx
    dyp = np.asarray(y_pix, dtype=float) - cy
    try:
        m = np.asarray(g["wcs"].pixel_scale_matrix, dtype=float)   # 度/像素
        lon_deg = m[0, 0] * dxp + m[0, 1] * dyp                    # HPLN，向西为正
        lat_deg = m[1, 0] * dxp + m[1, 1] * dyp                    # HPLT，向北为正
        return lon_deg * 3600.0 / rsun, lat_deg * 3600.0 / rsun
    except Exception:      # WCS 缺失时退化为各向同性像素尺度（不推荐）
        px = g["px_arcsec"] / rsun
        return dxp * px, -dyp * px


def sphere_xyz(header, x_pix, y_pix):
    """
    像素坐标(0-indexed) -> 日面单位球直角坐标 (xh, yh, zh) 与平面坐标 (dx, dy)。

      xh : 向日面西为正；yh : 向日面北为正；zh : 指向观测者为本体坐标 +Z 分量
           该三元组即 HGS 系下的单位向量，故 lon = atan2(xh, zh)、lat = asin(yh)
      (dx, dy) : 日面平面归一化坐标（已按 WCS 旋转），rho = hypot(dx, dy) < 1 即日面内

    标量 / 数组均可。日面外像素返回 (xh, yh, 0)，即投影到日面边缘方向。
    """
    g = disk_geometry(header)
    b0_deg, _l0, _p = _obs_angles(header)
    b0 = np.radians(b0_deg)

    # 日面平面坐标：方向已由 WCS 给出，P 角无需再单独施加
    dx, dy = plane_offsets(header, x_pix, y_pix, g)

    # B0 倾斜（绕东西轴旋转 B0）：观测系 -> 太阳自转轴系
    arc = np.sqrt(np.maximum(0.0, 1.0 - dx * dx - dy * dy))
    xh = dx
    yh = dy * np.cos(b0) + arc * np.sin(b0)
    zh = np.sqrt(np.maximum(0.0, 1.0 - xh * xh - yh * yh))
    return xh, yh, zh, dx, dy


def pix_to_helio(header, x_pix, y_pix):
    """
    像素坐标(0-indexed) -> 日面**Stonyhurst** 经纬度 (lon, lat)，单位为度。
    x_pix/y_pix 可为标量或数组。返回 (lon, lat)。

    lon 以观测时刻的中央子午线为 0（**不加 L0，因此不是 Carrington 经度**），
    向西为正；日面可见范围内恒在 [-90, +90]。lat 在 [-90, 90]。
    日面外像素返回 NaN。
    """
    xh, yh, zh, dx, dy = sphere_xyz(header, x_pix, y_pix)

    # 处理数组或标量
    scalar = np.isscalar(x_pix)
    out_lon = np.full(np.shape(dx), np.nan, dtype=float)
    out_lat = np.full(np.shape(dx), np.nan, dtype=float)

    mask = (dx * dx + dy * dy) < 1.0
    if not np.any(mask):
        return (float(out_lon), float(out_lat)) if scalar else (out_lon, out_lat)

    # HGS：lon = atan2(x, z)（zh >= 0 保证落在 [-90,90]）；lat = asin(y)
    lat = np.arcsin(np.clip(yh, -1.0, 1.0))
    lon_hgs = np.arctan2(xh, zh)
    out_lon[mask] = np.degrees(lon_hgs)[mask]
    out_lat[mask] = np.degrees(lat)[mask]

    if scalar:
        return float(out_lon.ravel()[0]), float(out_lat.ravel()[0])
    return out_lon, out_lat


def pix_to_unit_vector(header, x_pix, y_pix):
    """
    像素坐标(0-indexed) -> 日面单位向量 [..., 3]（与 `sphere_xyz` 同坐标系）。

    用途：计算任意两点的**日面大圆角距**（`angular_separation_deg`），
    该角距不受临边投影压缩影响，是黑子群聚类的"相对距离"基础。
    """
    xh, yh, zh, _dx, _dy = sphere_xyz(header, x_pix, y_pix)
    vec = np.stack([xh, yh, zh], axis=-1)
    norm = np.sqrt(np.sum(vec * vec, axis=-1, keepdims=True))
    return vec / np.maximum(norm, 1e-12)


def angular_separation_deg(v1, v2):
    """两个日面单位向量（或向量数组）之间的日面大圆角距，单位：度。"""
    dot = np.sum(np.asarray(v1) * np.asarray(v2), axis=-1)
    return np.degrees(np.arccos(np.clip(dot, -1.0, 1.0)))


# 投影压缩平方因子 1-ρ² 的下限：μ = sqrt(1-ρ²) ≥ sqrt(0.05) ≈ 0.22，
# 即单像素面积放大倍数 ≤ 1/μ ≈ 4.5。用于抑制临边锁眼畸变处的噪声放大。
MU2_FLOOR = 0.05


def inverse_mu_from_pixels(header, y_pix, x_pix):
    """
    像素坐标(0-indexed) -> 投影压缩因子的倒数 1/μ（μ = cos 日心角）。

    球面面积元投影到图像平面时被压缩为 dA_proj = μ·dA_true
    （μ = sqrt(1-ρ²)），所以

        A_true = Σ_i  px_area / μ_i

    即每个像素折合 1/μ 个"日面中心当量像素"。对连通域面积求和得到的是
    **去投影后的真实面积（以中心当量像素计）**，可与固定的像素阈值比较，
    使面积阈值成为与日面位置无关的物理下限。

    `1-ρ²` 下限取 `MU2_FLOOR`（μ ≥ 0.22），避免临边像素被过度放大。
    """
    g = disk_geometry(header)
    dx = np.asarray(x_pix, dtype=np.float64) - g["cx"]
    dy = np.asarray(y_pix, dtype=np.float64) - g["cy"]
    rho2 = (dx * dx + dy * dy) * (g["rho_per_px"] ** 2)
    mu = np.sqrt(np.maximum(MU2_FLOOR, 1.0 - rho2))
    return 1.0 / mu


def disk_geometry(header):
    """
    从 FITS 头提取日面几何参数（像素尺度、日心像素坐标、日面半径、归一化像素尺度）。
    返回 dict：
      px_arcsec  : 像素尺度（角秒/像素，来自 WCS cdelt[度]*3600）
      cx, cy     : 日心像素坐标（0-indexed）
      rsun_arcsec: 日面半径（角秒，RSUN_OBS）
      rho_per_px : 归一化半径每像素（rsun_arcsec/px_arcsec 的倒数，即每像素对应 rho 增量）
      wcs        : WCS 对象（供 `plane_offsets` 取 pixel_scale_matrix 定方向）
    """
    w = build_wcs(header)
    px_arcsec = abs(w.wcs.cdelt[0]) * 3600.0
    cx = w.wcs.crpix[0] - 1.0
    cy = w.wcs.crpix[1] - 1.0
    rsun = float(header.get("RSUN_OBS", 976.0))
    return {
        "px_arcsec": px_arcsec,
        "cx": cx,
        "cy": cy,
        "rsun_arcsec": rsun,
        "rho_per_px": 1.0 / (rsun / px_arcsec),   # = px_arcsec/rsun
        "wcs": w,
    }


def normalized_radius(header, ny, nx):
    """
    计算整幅图像每个像素的归一化日心距离 rho = r / R_sun。
    返回 rho（float32，shape=(ny, nx)），rho < 1 表示日面内。

    实现用一维广播 + float32：4096² 图只需一个 67MB 的中间数组，
    避免 np.mgrid 生成两个 int64 全图数组（各 134MB，低内存机器会 MemoryError）。
    """
    g = disk_geometry(header)
    dx2 = (np.arange(nx, dtype=np.float32) - np.float32(g["cx"])) ** 2
    dy2 = (np.arange(ny, dtype=np.float32) - np.float32(g["cy"])) ** 2
    rho = np.add.outer(dy2, dx2)
    np.sqrt(rho, out=rho)
    rho *= np.float32(g["rho_per_px"])
    return rho


def disk_mask(header, ny, nx, data=None):
    """
    日面内像素掩膜。若提供 data，则额外要求像素为有限值（排除 NaN 坏点）。
    """
    rho = normalized_radius(header, ny, nx)
    mask = rho < 1.0
    if data is not None:
        mask = mask & np.isfinite(data)
    return mask


def disk_area_arcsec2(header):
    """日面面积（角秒^2） = pi * RSUN_OBS^2。"""
    rsun = float(header.get("RSUN_OBS", 976.0))
    return np.pi * rsun ** 2


def pixel_area_arcsec2(header):
    """单像素面积（角秒^2） = px_arcsec^2。"""
    w = build_wcs(header)
    px_arcsec = abs(w.wcs.cdelt[0]) * 3600.0
    return px_arcsec ** 2


def hemisphere_area_arcsec2(header):
    """太阳半球面积（角秒^2） = 2 * pi * RSUN_OBS^2，MSH 的分母。

    ⚠️ 注意与 `disk_area_arcsec2` 的区别：后者是**投影圆盘** πR²，
    前者是**球面半球** 2πR²。MSH（百万分之一太阳半球）按 2πR² 定义。
    """
    rsun = float(header.get("RSUN_OBS", 976.0))
    return 2.0 * np.pi * rsun ** 2


def pixels_per_msh(header):
    """1 MSH 折合多少个"日面中心当量像素"（即 Σ1/μ 口径的像素数）。

    在日面中心，一像素的投影面积就等于真实面积，故
    `px_equiv = hemi_area / (px_area × 1e6)`。HMI 4096² 下 ≈ 23.53。
    """
    g = disk_geometry(header)
    hemi = 2.0 * np.pi * g["rsun_arcsec"] ** 2
    return hemi / (g["px_arcsec"] ** 2 * 1e6)


def msh_to_pixel_equiv(header, msh):
    """MSH -> "日面中心当量像素"（供面积阈值比较）。

    与 `pixels_to_msh` 互逆：`pixels_to_msh(msh_to_pixel_equiv(n)) == n`
    （单个中心像素、忽略 μ 时为恒等）。⚠️ 因 `pixels_to_msh` 对 μ 有下界
    `MU2_FLOOR`，在高 ρ 处两者不完全互逆，阈值比较统一走"中心当量"口径。
    """
    return float(msh) * pixels_per_msh(header)


def pixels_to_msh(header, y_pix, x_pix):
    """
    像素集合 -> 去投影真实面积，单位 **MSH**（百万分之一太阳半球）。

        A_env = Σ_i px_area / μ_i          （日面中心当量面积，角秒²）
        MSH   = A_env / (2πR²) × 1e6

    因为面积元被投影压缩 dA_proj = μ·dA_true，逐像素乘 1/μ 即还原球面真实面积，
    所以该结果与暗斑在日面上的位置无关（不会因靠近边缘而偏小）。
    对同一组像素的子集求和具有可加性：A_umbra + A_penumbra = A_spot。
    """
    g = disk_geometry(header)
    y_pix = np.asarray(y_pix, dtype=np.float64)
    x_pix = np.asarray(x_pix, dtype=np.float64)
    if y_pix.size == 0:
        return 0.0
    inv_mu = inverse_mu_from_pixels(header, y_pix, x_pix)
    hemi = 2.0 * np.pi * g["rsun_arcsec"] ** 2
    return float(np.sum(inv_mu) * g["px_arcsec"] ** 2 / hemi * 1e6)
