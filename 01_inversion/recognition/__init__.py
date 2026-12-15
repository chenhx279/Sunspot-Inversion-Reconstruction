"""黑子参数识别包。

识别量统一为**相对光度 ΔI/I₀**（I₀ = 日面内像素中位数，即宁静区光度），
黑子群聚类使用**相对距离法**（日面大圆角距 + 单黑子等效半径 + 临边投影改正），
详见 `README.md`。

注意：`compute_group_properties` 输出的 `tilt_deg` 是**群主轴倾角**，
群内只有一颗黑子（`n_components == 1`）时无定义，输出 `NaN`（CSV 中为 `NULL`）。

用法
----
1) 作为包导入（推荐）：

       import sys
       sys.path.insert(0, r"f:\\project_2026")      # 项目根（recognition 的父目录）
       from recognition import sunspot_detect, sunspot_group, coordinate
       from recognition.config import DetectionConfig

       cfg = DetectionConfig(MIN_SPOT_AREA_PX=2, GROUP_GAP_PX=6, MIN_GROUP_AREA_PX=2)
       seg = sunspot_detect.detect(header, data, cfg)   # seg["rel"] 即 ΔI/I₀

   若已知本包所在目录，可用显式 loader 自动把项目根加入 sys.path：

       import sys
       sys.path.insert(0, r"f:\\project_2026\\recognition")   # 本包目录
       import recognition
       recognition.install_path()                             # 幂等
       from recognition import sunspot_detect

2) 作为脚本 / 扁平模块（向后兼容，行为不变）：

       cd recognition && python run_pipeline.py --seg 1
       # 或 sys.path.insert(0, r"f:\\project_2026\\recognition"); import sunspot_detect

包内所有模块都做双模导入（`__package__` 探测），两种方式共用同一份源码，
但模块身份会因导入方式不同而不同（`recognition.config` 与 `config` 是两个
模块对象），混用会在内存中产生两份状态。请**只选一种**方式。
"""
import importlib
import os
import sys

# 本包所在目录（…/recognition）与项目根目录（其父目录）
PACKAGE_ROOT = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(PACKAGE_ROOT)

# 可用的子模块（惰性导入，避免 import recognition 时即拉起 astropy/sunpy）
__all__ = [
    "config",
    "coordinate",
    "load_data",
    "sunspot_detect",
    "sunspot_group",
    "visualize",
]


def install_path() -> str:
    """显式 loader：把项目根目录加入 ``sys.path``（幂等），返回该路径。

    目的：让 `import recognition` 与 `from recognition.x import y` 在任意
    工作目录下都可用，取代散落在各脚本里的 ``sys.path.insert(0, ...)``。
    """
    if PROJECT_ROOT not in sys.path:
        sys.path.insert(0, PROJECT_ROOT)
    return PROJECT_ROOT


def __getattr__(name: str):
    if name in __all__:
        module = importlib.import_module(f".{name}", __name__)
        globals()[name] = module            # 缓存，后续访问不再走 __getattr__
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__))
