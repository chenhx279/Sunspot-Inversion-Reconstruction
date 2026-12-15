"""
黑子 / 本影 / 半影分割
==================================
基于**相对光度** ΔI/I0 从光球背景中分离黑子结构。

安静区基准与阈值口径（BACKGROUND_METHOD）：
  "relative" : ΔI/I0 = (I - I0) / I0，I0 = 日面内像素中位数（宁静区光度）
               阈值 UMBRA_DELTA / PENUMBRA_DELTA 为**无量纲**相对偏离量。
               与绝对亮度水平无关 → 换仪器、换预处理链、换归一化的数据集
               可复用同一套阈值（默认口径）。
  "global"   : ΔI = I - I0，单位 DN/s（保留旧口径，阈值同名字段）
  "none"     : 直接用绝对强度 I 与 UMBRA_THRESHOLD / PENUMBRA_THRESHOLD

配置
----
所有阈值经 `config` 参数**显式注入**（`config.DetectionConfig` / dict / 模块 /
任意具备同名属性的对象，见 `config.resolve_config`）。本模块不再持有模块级阈值
变量：历史上靠 `sunspot_detect.UMBRA_DELTA = x` 就地覆盖，一旦 patch 静默失效，
512×512 图就会套用 4096 口径的像素阈值（MIN_SPOT_AREA_PX 等），属静默错误。
"""
import numpy as np
from scipy import ndimage

if __package__ in (None, ""):        # 脚本 / 扁平模块运行（向后兼容）
    import coordinate
    from config import resolve_config, area_threshold_px
else:                                # 作为 recognition 包导入
    from . import coordinate
    from .config import resolve_config, area_threshold_px


def _quiet_level(data, on_disk, header, method):
    """
    估算宁静区基准强度 I0。
    method="relative" / "global"：日面内像素的全局中位数（宁静区光度）。
    method="none"              ：返回 0.0（即不做背景扣除）。
    """
    if method == "none":
        return 0.0
    if method in ("global", "relative"):
        vals = data[on_disk]
        if vals.size == 0:
            raise ValueError("日面内无有效像素，无法估算宁静区基准 I0")
        i0 = float(np.nanmedian(vals))
        if method == "relative" and not (np.isfinite(i0) and i0 > 0):
            raise ValueError(
                f"relative 口径要求 I0>0，实际 I0={i0}；"
                "该数据可能已做过背景扣除，请改用 BACKGROUND_METHOD='global'"
            )
        return i0
    raise ValueError(f"未知 BACKGROUND_METHOD: {method}")


def intensity_mask(data, header, config):
    """
    生成三分类掩膜（全部以相对光度 ΔI/I0 为判据）：
      umbra_mask   : 本影，ΔI/I0 < UMBRA_DELTA
      penumbra_mask: 半影，UMBRA_DELTA <= ΔI/I0 < PENUMBRA_DELTA
      spot_mask    : 黑子（本影+半影），ΔI/I0 < PENUMBRA_DELTA
    所有掩膜限定在日面内且为有限值。

    返回 dict 额外含：
      rel          : ΔI/I0 图像（float32，日面外为 NaN）
      i0           : 宁静区基准光度
      thresholds   : (本影阈值, 半影阈值)，口径同 `background_method`

    config：阈值来源（`config.resolve_config`）。
    """
    ny, nx = data.shape
    # 归一化半径（仅在日面内）
    rho = coordinate.normalized_radius(header, ny, nx)
    on_disk = coordinate.disk_mask(header, ny, nx, data=data)

    cfg = resolve_config(config)
    method = cfg.BACKGROUND_METHOD
    is_abs = (method == "none")
    # 背景基准 I0；残差 / 相对口径时 I0>0
    i0 = _quiet_level(data, on_disk, header, method)

    # 参与阈值判定的强度量：
    #   "none"     -> 绝对强度 I
    #   "global"   -> 残差 ΔI = I - I0（DN/s）
    #   "relative" -> 相对光度 ΔI/I0（无量纲）
    if is_abs:
        intensity = data.astype(np.float32, copy=False)
        rel = None
    elif method == "global":
        intensity = (data - i0).astype(np.float32, copy=False)
        rel = _delta_over_i0(data, i0)
    else:                                        # "relative"
        rel = _delta_over_i0(data, i0)
        intensity = rel

    # 阈值：绝对法用 UMBRA/PENUMBRA_THRESHOLD；
    #       global / relative 用 UMBRA/PENUMBRA_DELTA（残差量或相对量）
    thr_umbra = cfg.UMBRA_THRESHOLD if is_abs else cfg.UMBRA_DELTA
    thr_pen = cfg.PENUMBRA_THRESHOLD if is_abs else cfg.PENUMBRA_DELTA

    umbra = on_disk & (intensity < thr_umbra)
    penumbra = on_disk & (intensity >= thr_umbra) & (intensity < thr_pen)
    spot = on_disk & (intensity < thr_pen)

    if rel is None:                              # "none" 口径也给出 ΔI/I0 供参考
        vals = data[on_disk]
        if vals.size:
            i0_ref = float(np.nanmedian(vals))
            if np.isfinite(i0_ref) and i0_ref > 0:
                rel = _delta_over_i0(data, i0_ref)

    return {
        "spot": spot,
        "umbra": umbra,
        "penumbra": penumbra,
        "on_disk": on_disk,
        "rho": rho,
        "rel": rel,
        "background_method": method,
        "thresholds": (float(thr_umbra), float(thr_pen)),
        "i0": i0,
    }


def _delta_over_i0(data, i0):
    """相对光度 ΔI/I0 = (I - I0) / I0（原地运算，避免大数组临时副本）。"""
    rel = np.empty(data.shape, dtype=np.float32)
    np.subtract(data, np.float32(i0), out=rel)
    np.divide(rel, np.float32(i0), out=rel)
    return rel


def label_components(mask):
    """对布尔掩膜做 8-连通标记，返回 (labels, n)。"""
    structure = np.ones((3, 3), dtype=bool)
    labels, n = ndimage.label(mask, structure=structure)
    return labels, n


def filter_small_components(mask, min_area_px, header=None):
    """
    移除**去投影后真实面积**小于 min_area_px 的连通域（过滤噪声/米粒）。

    图像上直接数到的是**投影面积**：球面面积元被压缩为 dA_proj = μ·dA_true
    （μ = cos 日心角），靠近日面边缘的暗斑会被系统性算小。因此这里不做
    「像素数 >= 阈值」的比较，而是先逐像素折算成中心当量像素
    （Σ 1/μ，见 `coordinate.inverse_mu_from_pixels`）再与阈值比较，
    使 min_area_px 成为与日面位置无关的物理面积下限。

    调用方可先用 `config.area_threshold_px(header, MSH)` 把 MSH 阈值换算成
    该帧的中心当量像素（推荐），这样阈值也与分辨率无关。

    未给 header（或 header 缺少 WCS 信息）时退化为单纯像素计数（旧行为）。
    """
    labels, n = label_components(mask)
    if n == 0:
        return mask.copy(), 0
    # 逐连通域在其包围盒内统计：`np.bincount(labels.ravel())` 会把 int32 标签整体
    # 转成 int64，4096² 图一次要 128MB，低内存机器上会 MemoryError；
    # `ndimage.sum` 会为权重分配同样大小的 float64 数组。这里只用包围盒大小的临时量。
    areas = np.zeros(n + 1, dtype=float)
    for idx, sl in enumerate(ndimage.find_objects(labels)):
        if sl is None:
            continue
        m = labels[sl] == (idx + 1)
        ys, xs = np.nonzero(m)
        if ys.size == 0:
            continue
        if header is None:
            areas[idx + 1] = float(ys.size)          # 旧行为：投影像素数
        else:
            inv_mu = coordinate.inverse_mu_from_pixels(
                header, ys + sl[0].start, xs + sl[1].start)
            areas[idx + 1] = float(inv_mu.sum())     # 去投影后的真实面积
    keep = areas >= min_area_px
    keep[0] = False
    filtered = keep[labels] & mask
    return filtered, int(keep.sum())


def detect(header, data, config):
    """
    完整分割流程（判据为相对光度 ΔI/I0，见 `intensity_mask`）。返回 dict：
      spot / umbra / penumbra : 三类掩膜
      rel                     : ΔI/I0 图像（float32，日面外 NaN）
      i0                      : 宁静区基准光度（日面内中位数）
      thresholds              : (本影阈值, 半影阈值)
    保证 spot = umbra + penumbra（掩膜一致分解）。

    config：阈值来源（`config.resolve_config`）。面积阈值以 MSH 给出
            （`MIN_SPOT_AREA_MSH`），逐帧换算成"日面中心当量像素"后比较，
            因此与图像分辨率、日面位置都无关。
            ⚠️ 这里的单斑阈值只是**噪声/碎片下限**（默认 4 MSH）；真正的
            识别判据是群级的 `MIN_GROUP_AREA_MSH`（默认 20 MSH），在
            `sunspot_group.cluster_groups` 里生效。
    """
    cfg = resolve_config(config)
    masks = intensity_mask(data, header, cfg)
    # 先对 spot（合并区）做小连通域过滤，作为基准
    # 面积阈值按**去投影后的真实面积**判定，单位 MSH（与日面位置无关）
    # 注意：这一步只滤掉米粒/噪点级碎片，小气孔会保留下来参与群聚类，
    #       最终由群级阈值决定是否输出（群可以由若干小气孔组成）
    min_spot_px = area_threshold_px(
        header, cfg.MIN_SPOT_AREA_MSH, cfg.MIN_SPOT_AREA_PX)
    spot_mask, n_spot_comp = filter_small_components(
        masks["spot"], min_spot_px, header=header)
    spot_mask = spot_mask & masks["on_disk"]
    # umbra / penumbra 从过滤后的 spot 内部分解，保证三者一致：
    #   umbra 只在 spot 内取 ΔI/I0 < UMBRA_DELTA；penumbra = spot - umbra
    umbra_mask = spot_mask & masks["umbra"]
    penumbra_mask = spot_mask & ~umbra_mask   # spot 内除本影外的部分 = 半影
    n_umbra_comp = int(label_components(umbra_mask)[1])
    return {
        "spot": spot_mask,
        "umbra": umbra_mask,
        "penumbra": penumbra_mask,
        "rho": masks["rho"],
        "on_disk": masks["on_disk"],
        "rel": masks["rel"],
        "n_spot_components": n_spot_comp,
        "n_umbra_components": n_umbra_comp,
        "background_method": masks["background_method"],
        "thresholds": masks["thresholds"],
        "i0": masks["i0"],
    }
