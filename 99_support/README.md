# 99_support（支撑与附录）

**这不是三个主项目之一。** 这里放的是结题报告之外、但代码上传时不应丢掉的支持材料：Kepler-17 跨渲染器验证、额外数据集构建、前代 Open-Sora 方案、报告/文献与工具。

## 目录

| 子目录 | 作用 | 与结题报告的关系 |
|---|---|---|
| `data_package/` | Kepler-17 的 20 窗数据准备与 U-Net / DDPM 双渲染器推理 | 第 5 章“向真实恒星推广” |
| `solar_lightcurve_dataset_2/` | 2013–2026 的第二套 512×512 数据集构建管线（32 帧 × 24 h） | 额外的数据工程；报告中 240² 渲染集仍是 `dataset_report_v2` |
| `sunspot-with-sora_RAW/` | 前一代 Open-Sora 1.2 端到端方案 | 第 3.1 节“前一代方案及其局限” |
| `reports_docs/` | 结题报告、阶段报告、PINN 文档、论文与参考文献 | 报告与附录 |
| `tools/` | report_v2 替代树、报告生成等工具 | 数据恢复/图表辅助 |

## 数据位置

- Kepler-17：`E:\project_2026\data_package\data_package`（约 190 MB）；运行副本应放在本目录 `data_package/data_package/`。
- 第二套数据：`E:\project_2026\solar_lightcurve_dataset_2\`（约 34.9 GB）。
- Sora 数据：`dataset_report_v2`（当前缺失）、`ema.pt`（约 4.6 GB）和 VAE（约 494 MB）均未随包。
- 详见 [`../../01_dataset_guide/README.md`](../../01_dataset_guide/README.md)。

## 关于路径

- `data_package` 原来与 `SunspotsReconstruct`、`SunspotsReconstruct_DDPM` 平级。为避免破坏它的导入语句，`data_package/k17_common.py` 增加了一个向后兼容的路径引导：优先把 `02_renderer_a_unet`、`03_renderer_b_ddpm` 和当前支撑目录加入 `sys.path`。没有改渲染器源码。
- `reports_docs/final_report/build/` 的报告源程序仍沿用原工作区的相对布局；移动后若重跑，需要先把 `ROOT` 指到 `02_projects` 并更新子目录名。阅读报告本身不需要运行这些脚本。
- Sora 的 `Compare` 已放到 `02_renderer_a_unet/Compare/`，因为它比较的是 U-Net 与 Sora；Sora 的原始工程在本目录。

## 依赖

- `data_package`：同时依赖 A/B 两个渲染器项目与原生太阳数据。
- `solar_lightcurve_dataset_2`：astropy；被 `recognition` 与 `trainingDiffusion` 使用。
- `sunspot-with-sora_RAW`：Open-Sora 1.2 环境（Linux/A100 原始实验条件）。
- `reports_docs`：仅阅读不需运行环境。
