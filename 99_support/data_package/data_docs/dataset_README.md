# Kepler-17 黑子反演对照数据

目标为 Kepler-17（KIC 10619192，KOI-203）。这套文件用于把同一条 Kepler 光变输入你们的模型，再与 Lanza 等（2019）的活动经度和覆盖率结果对照。首轮选择 Q4–Q6，项目中已有全时段光度和经度图。

| 目录 | 内容 |
|---|---|
| [input_data](input_data/README.md) | Lanza 公开的两套光度、原始 CDS 表、46 份 Kepler DR25 FITS 和档案清单。 |
| [output_results](output_results/README.md) | Lanza 图 9 和图 16 的读图表、Valio 遮斑对照、Namekata 表 1，以及前面生成的可视化和图表数据。 |
| [references](references/) | 本地论文 PDF、下载来源与校验值、数据核验摘要。 |

## 从这里开始

1. **模型输入**使用 [Q4–Q6 ARC2 光度](input_data/photometry/lanza2019_ARC2_Q4-Q6.csv)，读取 `time_bjd_tdb`、`relative_flux` 和 `relative_flux_err`。如需完全复用论文输入序列，使用 [全时段 ARC2 光度](input_data/photometry/lanza2019_ARC2_lightcurve.csv) 拟合后再截取 Q4–Q6 输出。
2. **活动经度**与 [Lanza 图 9 经度表](output_results/lanza2019/lanza2019_fig9_activity_Q4-Q6.csv) 对照。使用 **12.01 天**参考周期，经度零点是 BJD TDB **2454964.512** 时朝向地球的中央经线，经度正向与恒星自转相同。把模型在纬度上的结果汇总为经度分布，在约 **54°** 的尺度上比较主要活动带位置和漂移。
3. **覆盖率**与 [Lanza 图 16 覆盖率表](output_results/lanza2019/lanza2019_fig16_spot_occupancy_Q4-Q6.csv) 对照，先统一覆盖率定义和比较时间窗。论文的图 16 主要反映经度分布不均匀所产生的自转调制。
4. **补充位置验证**使用 [Q4–Q6 Valio 遮斑表](output_results/occultations/lanza2019_fig9_valio_occultations_Q4-Q6.csv)，在行星实际扫过的近赤道区域比较已检出的经度。光变拟合误差、与 Lanza 重建的一致性、与遮斑检出的对应情况可以分别报告。

图 9 公开显示的是时间—经度活动分布，图 16 显示的是随时间变化的总体覆盖率。项目中的两张对照表来自论文图，尚未取得作者的原始填充因子网格。逐颗黑子的真实纬度、大小和轮廓可在有 HMI 图像的太阳阶段另外验证。

## 文献和复现

- [Lanza 2019](references/Lanza2019.pdf) 的图 9 和图 16 分别在本地 arXiv 版 PDF 第 12、15 页。[期刊原文](https://doi.org/10.1051/0004-6361/201833894) · [CDS 光度档案](https://doi.org/10.26093/cds/vizier.36260038)
- [Valio 2017](references/Valio2017.pdf) 展示凌星遮斑拟合，[Namekata 2020](references/Namekata2020.pdf) 比较凌星内外的演化结果，[Désert 2011](references/Desert2011.pdf) 给出 Kepler-17b 的发现及轨道参数。
- [下载清单](references/download_manifest.json) 保留下载 URL、文件大小和档案校验值，其中的路径相对于 `kepler17_benchmark/` 工作目录。[核验摘要](references/validation_summary.json) 记录光度点数、源档案数量和图 9 的提取检查。
- 本目录是供模型使用的数据副本。下载、提取和绘图脚本位于上一级工作目录，运行方式见 [工作目录 README](../README.md)。
