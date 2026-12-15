# reports_docs（工程包说明）

原位置：`E:\project_2026` 下的多个报告/文档目录

## 本目录整理了什么

这是把分散的结题报告、阶段报告和论文稿集中在一起的一类目录，不含代码运行数据。

| 子目录/文件 | 内容 |
|---|---|
| `final_report/` | 结题报告、结题填报材料、附录、PDF、图与构建脚本、PINN 汇报 PPT |
| `report/` | held-out 测试集统计报告（`report.md` 为主）、图集与推理 JSON |
| `report_sora_recog/` | Sora 生成结果的黑子识别参数核查报告与图 |
| `PINN_docs/` | PINN 方案、数据集方案、运行说明、数目判定、论文稿等 13 份 Markdown |
| `references/` | 项目引用的论文 PDF（含 PINN、TSI、SFT、Toriumi 2020 等） |
| `SunspotsReconstruct_原理与步骤.md` | 端到端链路的原理与步骤说明 |
| `SunspotsReconstruct_vs_DDPM.md` | U-Net 与 DDPM 两条链的系统对照 |

## 怎么用

- 写论文、答辩或交接时，先看 `final_report/结题报告.md` 和 `report/report.md`。
- 方法细节与已知局限，优先看 `PINN_docs/` 和 `SunspotsReconstruct_原理与步骤.md`。
- 需要复现报告里的数字时，请回到对应项目目录运行脚本；这些 Markdown 多是脚本输出或人工汇总，不能替代重跑。

## 数据与依赖

本目录不需要数据即可阅读。报告的生成脚本可能依赖：

- `../../02_renderer_a_unet/SunspotsReconstruct/out/` 的图集/摘要（本包已保留紧凑结果）；
- `../data_package/work/` 的推理输出（本包未复制）；
- `../../01_inversion/solar_dataset/` 与 `../solar_lightcurve_dataset_2/` 的原始数据。

见 [`../../../01_dataset_guide/README.md`](../../../01_dataset_guide/README.md)。

## 注意

- `final_report/` 中同时有 docx、pdf、md 和 ppt，内容有重叠；引用时以最新版本为准。
- 部分报告中的数字来自当时特定权重/数据划分，不能用本包重跑后的结果直接替换。
