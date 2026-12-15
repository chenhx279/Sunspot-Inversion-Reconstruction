"""
黑子群聚类与倾斜角
==================================
把分割出的暗斑（spot 连通域）合并为"黑子群"，并对每个群计算：
  - 质心像素坐标与日面经纬度
  - 本影/半影/总面积（比例）
  - 群主轴倾斜角（相对日面东西方向，即纬度线方向）

两种聚类口径（GROUP_METHOD）
----------------------------
"relative"（默认）—— **相对距离法**
  1. 每个暗斑先换成日面单位向量（`coordinate.pix_to_unit_vector`），两斑之间用
     **日面大圆角距 θ（度）** 度量，天然消除临边投影压缩（日面边缘的径向间距
     在图像上被压缩 cosθ，像素距离会低估真实间距）。
  2. 每个暗斑的等效半径 R 由面积换算，并按投影因子 μ=sqrt(1-ρ²) 还原为真实角
     半径（R = sqrt(A/π)·px/√μ）。因此 R、θ 都是**与分辨率无关的相对量**。
  3. 合并判据（相邻暗斑 i, j）：
         θ_ij <= k·(R_i + R_j) + GAP   且   θ_ij <= MAX_SEP
     即"相对距离"——角距相对于两颗单黑子自身尺度的大小。大黑子允许更远的间距；
     小黑子/气孔必须彼此贴得很近才算同群。这样一个黑子群里的多颗黑子不会被
     拆成多个群，而分属不同活动区的黑子也不会被串联。
  4. 连接方式 GROUP_LINKAGE="complete"（默认）：要求群内**任意**两斑都满足判据，
     避免单链聚类的"链式效应"把一串相隔很远的黑子并成一群。

"dilation"（旧口径，保留）—— 像素膨胀法
  用半径 GROUP_GAP_PX/2 的圆盘结构元素膨胀暗斑掩膜，间距 ≤ GROUP_GAP_PX 的暗斑
  连通后 8 连通标记。该口径与图像分辨率绑定，且固定像素间距对大黑子偏小、
  对小气孔偏大，容易把一个黑子群拆成多个群（本项目修正的问题）。

配置
----
像素口径阈值（GROUP_GAP_PX / MIN_GROUP_AREA_PX）与相对距离参数
（GROUP_GAP_DEG / GROUP_LINK_FACTOR / GROUP_MAX_SEP_DEG / GROUP_LINKAGE）均经
`config` 参数**显式注入**（见 `config.resolve_config`），不依赖模块级变量。
"""
import numpy as np
from scipy import ndimage

if __package__ in (None, ""):        # 脚本 / 扁平模块运行（向后兼容）
    import coordinate
    from config import resolve_config, area_threshold_px
else:                                # 作为 recognition 包导入
    from . import coordinate
    from .config import resolve_config, area_threshold_px

_STRUCT8 = np.ones((3, 3), dtype=bool)


def _cluster_groups_dilation(spot_mask, header, config):
    """旧口径：像素膨胀法聚类（GROUP_METHOD="dilation"）。"""
    cfg = resolve_config(config)
    # 使相距 <= GROUP_GAP_PX 的暗斑连通
    dilation_size = int(round(cfg.GROUP_GAP_PX / 2.0))
    if dilation_size <= 2:
        yy, xx = np.mgrid[-dilation_size:dilation_size + 1,
                          -dilation_size:dilation_size + 1]
        disk_struct = (xx ** 2 + yy ** 2) <= max(dilation_size, 1) ** 2
        dilated = ndimage.binary_dilation(spot_mask, structure=disk_struct)
    else:
        # 大半径下 ndimage.binary_dilation 的圆盘结构元素极慢（O(N·r²)）；
        # 欧氏距离变换 <= r 与之等价且快一个量级
        dist = ndimage.distance_transform_edt(~spot_mask)
        dilated = dist <= dilation_size
        del dist
    group_labels, n_groups = ndimage.label(dilated, structure=_STRUCT8)
    del dilated
    # 去掉总面积过小的群（只统计暗斑像素）；面积按**去投影后的真实面积**计，
    # 逐暗斑像素加权 1/μ，阈值 MSH 逐帧换算 -> 与日面位置/分辨率都无关
    # ⚠️ 这是**识别判据**：真实面积 < MIN_GROUP_AREA_MSH（默认 20 MSH）的群
    #    直接不输出，单黑子群同样适用
    min_group_px = area_threshold_px(
        header, cfg.MIN_GROUP_AREA_MSH, cfg.MIN_GROUP_AREA_PX)
    ys, xs = np.nonzero(spot_mask)
    weights = coordinate.inverse_mu_from_pixels(header, ys, xs)
    sizes = np.bincount(group_labels[spot_mask], weights=weights,
                        minlength=n_groups + 1)
    keep = np.zeros(n_groups + 1, dtype=bool)
    keep[1:] = sizes[1:] >= min_group_px
    # 被去掉的群标记为 0
    removed = np.isin(group_labels, np.where(~keep[1:])[0] + 1)
    group_labels[removed] = 0
    return group_labels, int(keep[1:].sum())


def component_table(header, spot_mask):
    """
    单个暗斑（8 连通域）的几何量表，供相对距离聚类使用。

    返回 dict（数组长度 = 连通域数 n，按连通域标签 1..n 排列）：
      area      : 像素数（**投影面积**，图像上直接数到的）
      area_true : 去投影后的**真实面积**（以日面中心当量像素计，Σ1/μ），
                  用于与 MIN_GROUP_AREA_PX 比较，使面积下限与日面位置无关
      cx, cy    : 质心像素坐标（0-indexed，浮点）
      r_deg     : 去投影压缩后的等效角半径（日面度）
      vec       : 日面单位向量 [n, 3]（Stonyhurst 直角坐标）
    """
    labels, n = ndimage.label(spot_mask, structure=_STRUCT8)
    if n == 0:
        empty = np.zeros(0, dtype=float)
        return labels, 0, {
            "area": empty, "area_true": empty, "cx": empty, "cy": empty,
            "r_deg": empty, "vec": np.zeros((0, 3), dtype=float),
        }

    g = coordinate.disk_geometry(header)
    arcsec_per_deg = g["rsun_arcsec"] / (180.0 / np.pi)
    # 逐连通域在其包围盒内统计（避免 ndimage.sum 对全图做 float64 权重分配，
    # 4096² 图会产生 128MB 临时数组，低内存机器会 MemoryError）
    objects = ndimage.find_objects(labels)
    area = np.zeros(n, dtype=float)
    cx = np.zeros(n, dtype=float)
    cy = np.zeros(n, dtype=float)
    for idx, sl in enumerate(objects):
        if sl is None:
            continue
        m = labels[sl] == (idx + 1)
        ys, xs = np.nonzero(m)
        if xs.size == 0:
            continue
        area[idx] = xs.size
        cx[idx] = xs.mean() + sl[1].start
        cy[idx] = ys.mean() + sl[0].start

    # 投影因子 μ = cos(日心角)：面积被压缩 μ，线尺度被压缩 √μ
    dx = (cx - g["cx"]) * g["px_arcsec"] / g["rsun_arcsec"]
    dy = (cy - g["cy"]) * g["px_arcsec"] / g["rsun_arcsec"]
    mu = np.sqrt(np.maximum(coordinate.MU2_FLOOR, 1.0 - (dx * dx + dy * dy)))
    r_deg = (np.sqrt(area / np.pi) * g["px_arcsec"] / np.sqrt(mu)) / arcsec_per_deg
    # 真实面积（中心当量像素）：单个暗斑尺度远小于日面，用质心处的 μ 即可
    area_true = area / mu

    vec = coordinate.pix_to_unit_vector(header, cx, cy)
    return labels, n, {
        "area": area, "area_true": area_true, "cx": cx, "cy": cy,
        "r_deg": r_deg, "vec": vec,
    }


def _merge_components(theta, r_deg, cfg):
    """
    按相对距离判据给暗斑分组，返回每个暗斑的群编号（1..G）。

    判据：θ_ij <= k·(R_i+R_j) + GAP 且 θ_ij <= MAX_SEP。
    GROUP_LINKAGE="single"（默认）为并查集连通分量；"complete" 要求群内任意两斑
    都满足判据，等价于对"超出量" θ_ij - k(R_i+R_j) - GAP 做 complete-linkage 后
    在 0 处截断。
    """
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform

    n = len(r_deg)
    if n == 1:
        return np.ones(1, dtype=int)

    threshold = (cfg.GROUP_LINK_FACTOR
                 * (r_deg[:, None] + r_deg[None, :])
                 + cfg.GROUP_GAP_DEG)
    excess = theta - threshold
    # 超过硬上限的斑对永久禁止合并（防止跨活动区串联）
    excess = np.where(theta > cfg.GROUP_MAX_SEP_DEG, 1e6, excess)
    np.fill_diagonal(excess, 0.0)

    if getattr(cfg, "GROUP_LINKAGE", "complete") == "complete":
        # 负数表示"比门限还近"；complete-linkage 合并距离取跨簇最大值，
        # 故在 0 处截断即等价于"群内所有斑对都满足判据"。
        # scipy 要求距离非负 → 整体平移到非负域，等价于在 offset 处截断。
        offset = max(0.0, -float(np.min(excess[np.isfinite(excess)])))
        z = linkage(squareform(excess + offset, checks=False), method="complete")
        return fcluster(z, t=offset, criterion="distance").astype(int)

    # single-linkage：连通分量（任一斑对满足即合并）
    parent = np.arange(n)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i, j in zip(*np.where(excess <= 0.0)):
        if i < j:
            ri, rj = find(int(i)), find(int(j))
            if ri != rj:
                parent[rj] = ri
    roots = np.array([find(i) for i in range(n)])
    _, dense = np.unique(roots, return_inverse=True)
    return dense + 1


def _cluster_groups_relative(spot_mask, header, config):
    """相对距离法聚类（GROUP_METHOD="relative"，默认）。"""
    cfg = resolve_config(config)
    labels, n, table = component_table(header, spot_mask)
    if n == 0:
        return np.zeros(spot_mask.shape, dtype=np.int32), 0

    cos = np.clip(table["vec"] @ table["vec"].T, -1.0, 1.0)
    theta = np.degrees(np.arccos(cos))
    comp_group = _merge_components(theta, table["r_deg"], cfg)

    # 群总面积过小的丢弃（**去投影后的真实面积**，阈值 MSH 逐帧换算）
    # ⚠️ 这是**识别判据**：真实面积 < MIN_GROUP_AREA_MSH（默认 20 MSH）的群
    #    直接不输出，单黑子群（n_components == 1）同样适用
    min_group_px = area_threshold_px(
        header, cfg.MIN_GROUP_AREA_MSH, cfg.MIN_GROUP_AREA_PX)
    group_area = np.bincount(comp_group, weights=table["area_true"])
    keep_group = group_area >= min_group_px
    keep_group[0] = False

    # 群编号按"最小暗斑标签"（≈ 光栅扫描顺序）重排，保证结果确定可复现
    min_comp = {}
    for idx, gid in enumerate(comp_group):
        if keep_group[gid] and (gid not in min_comp or idx < min_comp[gid]):
            min_comp[gid] = idx
    ordered = sorted(min_comp, key=lambda gid: min_comp[gid])
    new_id_of = {gid: new_id for new_id, gid in enumerate(ordered, start=1)}
    # lut 以"暗斑标签"（= 组件序号+1）为下标，映射到群编号
    lut = np.zeros(n + 1, dtype=np.int32)
    for idx, gid in enumerate(comp_group):
        if keep_group[gid]:
            lut[idx + 1] = new_id_of[gid]

    group_labels = lut[labels]
    return group_labels, len(ordered)


def cluster_groups(spot_mask, header, config):
    """
    将暗斑聚类为黑子群。返回 (group_labels, n_groups)，group_labels 为整图整数
    标签（0=背景）。默认使用**相对距离法**（GROUP_METHOD="relative"），
    使同一黑子群内的多颗黑子不再被拆成多个群。

    config：阈值来源（`config.resolve_config`）。
    """
    cfg = resolve_config(config)
    method = getattr(cfg, "GROUP_METHOD", "relative")
    if method == "dilation":
        return _cluster_groups_dilation(spot_mask, header, cfg)
    if method == "relative":
        return _cluster_groups_relative(spot_mask, header, cfg)
    raise ValueError(f"未知 GROUP_METHOD: {method}")


def group_centroid_pix(group_labels, gid):
    """群 gid 的质心像素坐标（0-indexed, 浮点）。"""
    ys, xs = np.where(group_labels == gid)
    if len(xs) == 0:
        return None
    return float(xs.mean()), float(ys.mean())


def principal_angle(xs, ys):
    """
    由群内暗斑像素二阶中心矩求主轴方向（仅用于多颗黑子组成的群）。
    返回角度 theta（弧度），为相对 +x（图像右 = 日面西）方向。
    """
    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)
    x0, y0 = xs.mean(), ys.mean()
    dx, dy = xs - x0, ys - y0
    mxx = np.mean(dx * dx)
    myy = np.mean(dy * dy)
    mxy = np.mean(dx * dy)
    # 二阶矩矩阵主轴方向：theta = 0.5 * atan2(2*mxy, mxx-myy)
    theta = 0.5 * np.arctan2(2.0 * mxy, mxx - myy)
    return theta


def compute_group_properties(header, data, spot_mask, umbra_mask, penumbra_mask,
                             group_labels, n_groups, config, relative=None):
    """
    为每个黑子群计算物理量，返回 list[dict]。

    relative：ΔI/I0 图像（`sunspot_detect.detect` 的 "rel"，可选）。给出时
              额外输出群内相对光度的极值/均值 `rel_min` / `rel_mean`。
    额外输出 `n_components`：该群由多少个独立暗斑合并而成（用于核查
    "一个黑子群包含多颗黑子"）。
    `tilt_deg`：群主轴倾角（度）；**`n_components == 1` 时无定义，输出 NaN**
    （CSV 中写作空值，即 NULL）。
    `area_umbra_msh` / `area_penumbra_msh` / `area_spot_msh`：面积，单位 **MSH**
    （百万分之一太阳半球），基于**去投影真实面积** Σ1/μ，与日面位置无关；
    三者严格可加（`spot = umbra + penumbra`）。
    `n_umbra` / `n_penumbra` / `n_spot`：仍是**投影像素数**（不作面积使用）。
    """
    objects = ndimage.find_objects(group_labels)

    records = []
    for gid in range(1, n_groups + 1):
        sl = objects[gid - 1] if gid - 1 < len(objects) else None
        if sl is None:
            continue
        # 只统计暗斑像素（膨胀法口径下 group_labels 含膨胀晕，需与 spot 求交）
        gm = (group_labels[sl] == gid) & spot_mask[sl]
        n_spot = int(np.count_nonzero(gm))
        if n_spot == 0:
            continue

        ys, xs = np.nonzero(gm)
        yu, xu = np.nonzero(gm & umbra_mask[sl])
        yp, xp = np.nonzero(gm & penumbra_mask[sl])
        n_umbra, n_pen = int(yu.size), int(yp.size)
        n_components = int(ndimage.label(gm, structure=_STRUCT8)[1])

        # 质心像素 + 经纬度（切片内坐标 -> 全图坐标）
        xs = xs + sl[1].start
        ys = ys + sl[0].start
        cx_pix = float(xs.mean())
        cy_pix = float(ys.mean())
        lon, lat = coordinate.pix_to_helio(header, cx_pix, cy_pix)

        # 面积（单位 MSH = 百万分之一太阳半球，基于去投影真实面积 Σ1/μ）
        # 本影/半影/黑子三者严格可加：A_spot = A_umbra + A_penumbra
        area_umbra_msh = coordinate.pixels_to_msh(
            header, yu + sl[0].start, xu + sl[1].start)
        area_pen_msh = coordinate.pixels_to_msh(
            header, yp + sl[0].start, xp + sl[1].start)
        area_spot_msh = coordinate.pixels_to_msh(header, ys, xs)

        # 群主轴倾角（像素系，+x=右）：倾角描述"群轴"，即把同群多颗黑子连起来
        # 的取向，至少需要两颗黑子才有定义；单黑子群只反映单颗黑子自身形状，
        # 不是群倾角，按约定置为 NULL（NaN）
        if n_components > 1:
            theta = principal_angle(xs, ys)
            tilt_deg = float(np.degrees(theta) % 180.0)   # 相对东西方向，[0,180)
        else:
            tilt_deg = float("nan")

        rel_min = rel_mean = float("nan")
        if relative is not None:
            vals = relative[sl][gm]
            vals = vals[np.isfinite(vals)]
            if vals.size:
                rel_min = float(vals.min())
                rel_mean = float(vals.mean())

        records.append({
            "group_id": gid,
            "x_pix": cx_pix,
            "y_pix": cy_pix,
            "lon": float(lon),
            "lat": float(lat),
            "n_umbra": n_umbra,
            "n_penumbra": n_pen,
            "n_spot": n_spot,
            "area_umbra_msh": float(area_umbra_msh),
            "area_penumbra_msh": float(area_pen_msh),
            "area_spot_msh": float(area_spot_msh),
            "tilt_deg": float(tilt_deg),
            "n_components": n_components,
            "rel_min": rel_min,
            "rel_mean": rel_mean,
        })
    return records


def analyze(header, data, segmentation, config):
    """
    从分割结果到物理性质。返回 (list[group_record], group_labels, n_groups)。
    """
    spot_mask = segmentation["spot"]
    umbra_mask = segmentation["umbra"]
    penumbra_mask = segmentation["penumbra"]
    group_labels, n_groups = cluster_groups(spot_mask, header, config)
    records = compute_group_properties(
        header, data, spot_mask, umbra_mask, penumbra_mask,
        group_labels, n_groups, config, relative=segmentation.get("rel"))
    return records, group_labels, n_groups
