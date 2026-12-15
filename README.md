# 工程文件索引

本目录按结题报告第 3 章的**反演—参数化—渲染**结构组织：三个主项目分别对应 PINN 反演、渲染器 A（监督 U-Net）和渲染器 B（像素空间 DDPM）；另外保留一个“支撑与附录”目录。

## 结构

| 目录 | 类型 | 内容 | 报告位置 |
|---|---|---|---|
| [`01_inversion`](01_inversion/README.md) | 主项目 | `pinn_lc`、`spot_count`、`solar_dataset`、`recognition`、`SpotModel` | 3.2、4.2–4.3 |
| [`02_renderer_a_unet`](02_renderer_a_unet/README.md) | 主项目 | `SunspotsReconstruct`、`unet_delivery`、`Compare`，以及运行时 PINN/spot_count/sora_bridge 副本 | 3.3、4.4 |
| [`03_renderer_b_ddpm`](03_renderer_b_ddpm/README.md) | 主项目 | `SunspotsReconstruct_DDPM`、`DDPM`、`trainingDiffusion` | 3.4、4.5 |
| [`99_support`](99_support/README.md) | 支撑，不计入主项目 | `data_package`、`solar_lightcurve_dataset_2`、前代 `sunspot-with-sora_RAW`、`reports_docs`、`tools` | 3.1、5 及附录 |

## 与原项目的对应

原来的 16 个文件夹全部保留，只移动到对应主项目/支撑目录下，并保留原名称。三个主项目内部还各有一层说明：

- 反演：报告里的可微正演、PINN、Fisher 可辨识性、N 数目判定。
- 渲染器 A：报告里的 5 通道条件 U-Net；同目录的 `Compare` 是历史 Sora 对比。
- 渲染器 B：报告里的像素空间 DDPM（v-pred / cosine / DDIM 50）；同目录的 `trainingDiffusion` 是独立的 512×512 扩散训练备选。

为了不修改上游代码：

- 渲染器 A 保留 `solar_dataset/pinn_lc`、`spot_count`、`sora_bridge` 三份代码副本，使 `SunspotsReconstruct/sr_paths.py` 仍能按原相对路径导入；
- 渲染器 B 的 `SunspotsReconstruct_DDPM` 原本就带有完整嵌套副本；
- 这些副本不是新的独立项目，正式版本分别位于反演项目和渲染器 B 项目内。

## 数据入口

- 反演：`solar_dataset/processed/08_lightcurve`（444 窗，2017–2021）。
- 渲染器 A/B：`dataset_report_v2`（186+84 窗，2021–2024）及其 DDPM 缓存；**当前缺失/未随包**。
- 第二套数据：`solar_lightcurve_dataset_2`（3,040 窗，2013–2026），见支撑目录。

完整路径与映射见 [`../01_dataset_guide/README.md`](../01_dataset_guide/README.md)。

## 阅读顺序

1. 先看三个主项目的 `README.md`；
2. 再看具体子项目的 `README.md`；
3. 需要复现时再看各子项目原有 `README_FULL.md` 与结题报告附录 A；
4. 前代方案、Kepler-17 和报告文献在 `99_support`。

## 相对路径说明

- 三个主项目各自是一个“运行根”。例如渲染器 A 应在其根目录执行 `python -m SunspotsReconstruct`，渲染器 B 应在其根目录执行 `python -m SunspotsReconstruct_DDPM`。
- `02_renderer_a_unet` 保留了 `solar_dataset/pinn_lc`、`spot_count`、`sora_bridge`，不要只把 `SunspotsReconstruct` 单独移走。
- `data_package` 的 `k17_common.py` 已加入跨分组路径引导，可导入 A/B 两个渲染器；若仍沿用原来的平铺布局，该引导不会造成冲突。
