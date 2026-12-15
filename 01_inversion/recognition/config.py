"""
黑子参数识别项目配置
==========================
所有可调阈值、路径集中在配置中。数据源为 solar_lightcurve_dataset_2 的
03_preprocessed_fits（保留原始 DN/s 物理量 + 完整 WCS，坏点已置 NaN）。

运行环境：E:\\miniForge\\envs\\sunpy\\python.exe

输出单位
--------
黑子面积输出为 **MSH**（百万分之一太阳半球）：
`area_umbra_msh` / `area_penumbra_msh` / `area_spot_msh`，基于**去投影真实面积**
（逐像素 Σ1/μ），与日面位置无关，三者可加。换算见 `coordinate.pixels_to_msh`。
面积**阈值**同样以 MSH 给出，检测时逐帧换算成"日面中心当量像素"再比较——因此阈值
**与分辨率无关**，512 图无需再手工换算。两级分工：`MIN_SPOT_AREA_MSH` 只是噪声下限，
`MIN_GROUP_AREA_MSH`（默认 20 MSH）才是识别判据（对黑子群，含单黑子群）。

配置注入
--------
识别阈值集中在 `DetectionConfig`，调用方应**显式传入**：

    from recognition.config import DetectionConfig
    cfg = DetectionConfig(MIN_SPOT_AREA_MSH=4.0, MIN_GROUP_AREA_MSH=20.0)
    seg = sunspot_detect.detect(header, data, cfg)

⚠️ 仅 `GROUP_GAP_PX`（膨胀法间距）仍是像素单位、随分辨率变化：
   4096 图默认 50，512 图需 /8 取 6。面积阈值已改用 MSH，无需换算。
   GROUP_GAP_PX 只在 GROUP_METHOD="dilation"（旧膨胀法）下生效；默认的
   GROUP_METHOD="relative" 用日面度（GROUP_GAP_DEG 等）做群聚类，与分辨率无关。
   `MIN_SPOT_AREA_PX` / `MIN_GROUP_AREA_PX` 保留为 **legacy 像素覆盖**（默认 None）；
   老脚本显式传像素值时仍优先生效，用于兼容 `solar_dataset/config_dataset.py`。

历史写法（`sunspot_detect.UMBRA_DELTA = x` 之类的模块全局变量覆盖）已移除：
那些变量在 import 时即被绑定，patch 一旦静默失效，512 图就会套用 4096 口径的
阈值，属于难以察觉的**静默错误**。现在阈值只从传入的 config 读取。

模块级常量（UMBRA_THRESHOLD / MIN_SPOT_AREA_PX / ...）保留下来供老脚本以
`config.UMBRA_THRESHOLD` 形式读取，其值恒等于 `DetectionConfig()` 的默认值。
"""
import os
from dataclasses import dataclass, replace

# ---------------------------------------------------------------------
# 路径
# ---------------------------------------------------------------------
PROJECT_ROOT = r"f:\project_2026"
RECOGNITION_ROOT = os.path.join(PROJECT_ROOT, "recognition")
DATA_ROOT = os.path.join(PROJECT_ROOT, "solar_lightcurve_dataset_2")
FITS_ROOT = os.path.join(DATA_ROOT, "03_preprocessed_fits")   # 每段子目录 01_data~05_data
OUTPUT_DIR = os.path.join(RECOGNITION_ROOT, "data_validation")

# ---------------------------------------------------------------------
# 识别参数（显式配置对象）
# ---------------------------------------------------------------------


@dataclass
class DetectionConfig:
    """识别流水线的显式参数容器（替代对模块全局变量的隐式 patch）。"""

    # ---- 黑子强度阈值（DN/s，光球典型 0.35~1.23，饱和阈 1.5）----
    # 强度阈值与分辨率无关（DN/s 是物理量），但仅在 BACKGROUND_METHOD="none"
    # 的绝对口径下生效。
    UMBRA_THRESHOLD: float = 0.35      # 本影：I < 0.35
    PENUMBRA_THRESHOLD: float = 0.60   # 半影：0.35 <= I < 0.60
    MAX_INTENSITY: float = 1.5         # 归一化上限（DN/s 饱和阈）

    # ---- 宁静区参考的相对光度 ΔI/I0（无量纲）----
    # I0 = 日面内像素中位数（宁静区光度），ΔI/I0 = (I - I0) / I0。
    # 该口径与绝对亮度水平无关，因此同一套阈值可直接用于经过其他辐射定标 /
    # 亮度变换的数据集（换仪器、换预处理链、换归一化方式）。
    #   "relative": 用 ΔI/I0 做阈值分割（默认，推荐）
    #   "global"  : 用 ΔI = I - I0 做阈值分割（保留，单位 DN/s）
    #   "none"    : 直接用绝对强度 I（UMBRA_THRESHOLD / PENUMBRA_THRESHOLD）
    BACKGROUND_METHOD: str = "relative"
    # 相对光度阈值：ΔI/I0 的黑子显著低于宁静区 → 阈值为负
    #   本影：ΔI/I0 < -0.40（I/I0 < 0.60）
    #   半影：-0.40 <= ΔI/I0 < -0.15
    #
    # ⚠️ 本影阈值由 -0.30 收紧到 -0.40（20 帧 / 128 群实测标定）：
    #   连续谱里本影/半影边界的经典值是 I/I0 ≈ 0.55（ΔI/I0 ≈ -0.45）。
    #   -0.30 对应 I/I0 = 0.70，正好切在半影光度的陡坡上，把**内半影误判为本影**，
    #   导致 半影/本影 面积比只有 1.81（文献 3~5），半影占黑子总面积 64.4%
    #   （文献 75%~83%）。收到 -0.40 后比值升到 3.93，落进文献区间。
    #   单纯放宽半影阈值（-0.15 -> -0.10）只能把比值推到 2.33，治不了根。
    #   影响：area_umbra_msh 整体缩水约 45%；area_spot_msh 基本不变（总量守恒）。
    UMBRA_DELTA: float = -0.40         # 本影：ΔI/I0 < -0.40
    PENUMBRA_DELTA: float = -0.15      # 半影：-0.40 <= ΔI/I0 < -0.15

    # ---- 形态学 / 面积参数 ----
    # 面积阈值以 **MSH（百万分之一太阳半球）** 给出——与分辨率无关，也不受临边
    # 投影压缩影响（比较前先按 A_true = Σ_px (1/μ) 去投影，见
    # `coordinate.inverse_mu_from_pixels`，μ = cos 日心角，μ² 下界 MU2_FLOOR）。
    #   1 MSH = 2πR²/1e6 = 5.983 角秒²；HMI 4096²（0.504 角秒/像素，R≈976 角秒）
    #   → 1 MSH ≈ 23.53 个"日面中心当量像素"
    #
    # ⚠️ 两级阈值的分工（本版调整的核心）：
    #   MIN_SPOT_AREA_MSH  —— **纯噪声/碎片下限**，不是识别判据。只用来丢掉
    #       米粒级/噪点级连通域，避免后续聚类被上千个 1 px 碎片拖慢。
    #       取 4 MSH ≈ 旧版 100 px，对最终群数几乎没有影响（实测 1/2/4 MSH
    #       三档的群数完全相同）。
    #   MIN_GROUP_AREA_MSH —— **真正的识别判据**。真实面积 < 20 MSH 的
    #       **黑子群**直接不输出；"群"也包括只含一颗黑子的单黑子群，
    #       因此孤立的小黑子（< 20 MSH）同样不会被计入。
    #       20 MSH 约为 NOAA 编目活动区的最小面积量级。
    #
    # 注：因此 MIN_GROUP_AREA_MSH 现在**可以大于** MIN_SPOT_AREA_MSH；
    #     单黑子群在群级被过滤是**预期行为**，不是静默丢数据。
    # ⚠️ MSH↔像素的换算是**逐帧**的（依赖 RSUN_OBS / CDELT），代码里通过
    #    `area_threshold_px` 动态完成，不要在配置里硬编码像素值。
    MIN_SPOT_AREA_MSH: float = 4.0     # 单暗斑噪声下限（MSH，非识别判据）
    MIN_GROUP_AREA_MSH: float = 20.0   # 黑子群最小真实面积（MSH，识别判据；含单黑子群）
    # [legacy] 显式像素口径覆盖。保持 None 表示按上面的 MSH 阈值自动换算，
    # 这是推荐用法（MSH 与分辨率无关，512 图无需再手工 /64）。
    # 老脚本（如 solar_dataset/config_dataset.py）仍在传像素值，此时以它们为准。
    MIN_SPOT_AREA_PX: float | None = None
    MIN_GROUP_AREA_PX: float | None = None
    GROUP_GAP_PX: int = 50             # [legacy] 膨胀法群聚类间距（像素，投影口径）

    # ---- 黑子群聚类：相对距离法（日面度 / 无量纲，与分辨率无关）----
    # 判据（相邻暗斑 i, j）：
    #   θ_ij <= GROUP_LINK_FACTOR * (R_i + R_j) + GROUP_GAP_DEG 且 θ_ij <= GROUP_MAX_SEP_DEG
    # 其中 θ_ij 为两暗斑质心的日面大圆角距（度，已消除临边投影压缩），
    # R_i/R_j 为由面积换算并做临边投影改正后的等效半径（度）。
    # 即"相对距离" = 角距相对于单黑子自身尺度的比例 —— 大黑子允许更远的间距，
    # 小黑子/气孔必须彼此贴得很近才归为同一群。
    #
    # 默认值 (面积 100 px / k=3.0 / 5.0° / single) 由 SWPC/NOAA SRS 每日活动区数
    # 标定（2013–2025 共 80 帧样本，见 README §4.3.4）：
    #   平均群数 4.1（真值 4.7），MAE 1.06，偏差 -0.59，±1 命中率 71%；
    #   旧膨胀法（面积 50 px）MAE 1.24，偏差 +0.49。
    # 旋钮都让群数变少：面积阈值 50→100 px 偏差 -0.72，k 2.5→3.0 再 -0.2。
    # 各口径均未出现"一群覆盖两个 NOAA 活动区"的过合并。
    #
    # ⚠️ 两个旋钮分工不同，改哪个要看目标对象：
    #   GROUP_LINK_FACTOR (k) 乘在相对项上 → 主要影响**大黑子**（R 大时 k·ΣR 才显著）
    #   GROUP_GAP_DEG          只加在绝对项上 → 对**小/中黑子**最直接（R→0 时阈值≈GAP）
    # 因大黑子恒被 GROUP_MAX_SEP_DEG 封顶，加大 GAP 可实现"中小黑子放宽、大黑子不变"。
    # GAP 实测（15 帧验证集，`--seg all --limit 3`）：
    #   3.5° → 65 群 / 4.0° → 64 / 4.5° → 62 / 5.0° → 62（**4.5° 起已饱和**）
    #   群内最大跨度始终 19.7°（0 个群 >20°），暗斑数不变（185）
    # 20 帧集（含 2013-01-12）上 3.5°→4.0° 出现首个 22.2° 跨度群（链式 10 颗暗斑）。
    # ⚠️ 5.0° 已超过饱和点，继续加大不再减少群数。
    GROUP_METHOD: str = "relative"     # "relative"（默认） / "dilation"（旧膨胀法）
    GROUP_LINK_FACTOR: float = 3.0     # 尺寸项系数 k（R_i + R_j 的倍数；越大群越少）
    GROUP_GAP_DEG: float = 5.0         # 固定角距余量（度，1° ≈ 17 角秒 ≈ 34 px@4096）
    GROUP_MAX_SEP_DEG: float = 10.0    # 单条合并边的最大角距（度）；单链可沿多条边串联
    GROUP_LINKAGE: str = "single"      # "single"（默认，标定最优） / "complete"（不串联但会拆群）

    # ---- 日面几何（从 FITS 头动态读取，此处为缺省回退值）----
    RSUN_REF_M: float = 696000000.0    # 太阳半径（米），用于距离修正（可选）


_DEFAULTS = DetectionConfig()

# resolve_config 的校验集合：背景扣除模式与其阈值 + 分辨率相关的像素口径
# （GROUP_GAP_PX；MIN_*_AREA_PX 作为 legacy 覆盖字段一并校验，保持与老配置兼容）。
# 面积主口径 MIN_*_AREA_MSH 与分辨率无关，允许缺省（回退到默认值）。
_REQUIRED_FIELDS = (
    "BACKGROUND_METHOD", "UMBRA_DELTA", "PENUMBRA_DELTA",
    "MIN_SPOT_AREA_PX", "GROUP_GAP_PX", "MIN_GROUP_AREA_PX",
)

# ---- 模块级常量（向后兼容：老脚本可直接读 config.UMBRA_THRESHOLD 等）----
UMBRA_THRESHOLD = _DEFAULTS.UMBRA_THRESHOLD
PENUMBRA_THRESHOLD = _DEFAULTS.PENUMBRA_THRESHOLD
MAX_INTENSITY = _DEFAULTS.MAX_INTENSITY
BACKGROUND_METHOD = _DEFAULTS.BACKGROUND_METHOD
UMBRA_DELTA = _DEFAULTS.UMBRA_DELTA
PENUMBRA_DELTA = _DEFAULTS.PENUMBRA_DELTA
MIN_SPOT_AREA_MSH = _DEFAULTS.MIN_SPOT_AREA_MSH
MIN_GROUP_AREA_MSH = _DEFAULTS.MIN_GROUP_AREA_MSH
MIN_SPOT_AREA_PX = _DEFAULTS.MIN_SPOT_AREA_PX
GROUP_GAP_PX = _DEFAULTS.GROUP_GAP_PX
MIN_GROUP_AREA_PX = _DEFAULTS.MIN_GROUP_AREA_PX
GROUP_METHOD = _DEFAULTS.GROUP_METHOD
GROUP_LINK_FACTOR = _DEFAULTS.GROUP_LINK_FACTOR
GROUP_GAP_DEG = _DEFAULTS.GROUP_GAP_DEG
GROUP_MAX_SEP_DEG = _DEFAULTS.GROUP_MAX_SEP_DEG
GROUP_LINKAGE = _DEFAULTS.GROUP_LINKAGE
RSUN_REF_M = _DEFAULTS.RSUN_REF_M


def area_threshold_px(header, msh, px_override=None):
    """面积阈值（MSH）-> 该帧的"日面中心当量像素"，供连通域过滤使用。

    优先级：显式 `px_override`（legacy 覆盖）> MSH 换算。
    换算依赖帧几何（RSUN_OBS / CDELT），因此必须逐帧计算，不能硬编码。
    """
    if px_override is not None:
        return float(px_override)
    if __package__ in (None, ""):        # 脚本 / 扁平模块运行
        import coordinate
        return coordinate.msh_to_pixel_equiv(header, msh)
    from . import coordinate             # 作为 recognition 包导入
    return coordinate.msh_to_pixel_equiv(header, msh)


def default_config() -> DetectionConfig:
    """返回一份默认参数副本（可安全就地修改）。

    ⚠️ 面积阈值（`MIN_*_AREA_MSH`）与分辨率无关，任意分辨率下都用同一套。
       仅当显式设置 `MIN_*_AREA_PX`（legacy 像素覆盖）时才随分辨率变化。
    """
    return replace(_DEFAULTS)


def resolve_config(config=None) -> DetectionConfig:
    """把任意「配置来源」归一化为 `DetectionConfig`。

    接受：
      None                   → 返回默认值（4096 全分辨率口径）
      DetectionConfig        → 原样返回
      dict                   → 按字段名取构造参数
      本 config 模块 / 其他模块 → 读取同名模块属性
      任意具备所需属性的对象   → 读取同名属性（duck typing）

    若 config 非空却缺少 `_REQUIRED_FIELDS` 中的字段，抛 `TypeError`
    —— 宁可报错，也不能静默回退到 4096 口径阈值。
    """
    if config is None:
        return replace(_DEFAULTS)
    if isinstance(config, DetectionConfig):
        return config
    if isinstance(config, dict):
        missing = [f for f in _REQUIRED_FIELDS if f not in config]
        kwargs = {f: config[f] for f in _REQUIRED_FIELDS if f in config}
    else:
        missing = [f for f in _REQUIRED_FIELDS if not hasattr(config, f)]
        kwargs = {f: getattr(config, f) for f in _REQUIRED_FIELDS}
    if missing:
        raise TypeError(
            "配置缺少必需字段: " + ", ".join(missing)
            + "；请传入 config.DetectionConfig(...)。面积阈值建议直接用 MSH："
              "MIN_SPOT_AREA_MSH=4.0（噪声下限）, MIN_GROUP_AREA_MSH=20.0（识别判据）；"
              "若沿用像素口径，需同时给出 MIN_SPOT_AREA_PX / MIN_GROUP_AREA_PX。"        )
    return replace(_DEFAULTS, **kwargs)

# ---------------------------------------------------------------------
# 活动周分段（与 dataset_2 一致），仅用于统计分组
# ---------------------------------------------------------------------
SEGMENTS = {
    1: {"dir": "01_data", "label": "SC24 peak 2013"},
    2: {"dir": "02_data", "label": "SC24 decline 2015"},
    3: {"dir": "03_data", "label": "SC24 min 2019-2020"},
    4: {"dir": "04_data", "label": "SC25 rise 2023"},
    5: {"dir": "05_data", "label": "SC25 peak 2026"},
}

# matplotlib 中文字体
import matplotlib
matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
matplotlib.rcParams["axes.unicode_minus"] = False
