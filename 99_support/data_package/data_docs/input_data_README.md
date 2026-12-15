# 输入数据

## 对照 Lanza 使用的光变

| 文件 | 数据量 | 对应关系 |
|---|---:|---|
| [Q4–Q6 ARC2](photometry/lanza2019_ARC2_Q4-Q6.csv) | 8,589 点 | 首轮模型输入。使用与图 9 和图 16 相同的光度处理。 |
| [全时段 ARC2](photometry/lanza2019_ARC2_lightcurve.csv) | 40,653 点 | Lanza 使用的完整 ARC2 序列。 |
| [Q4–Q6 Bonomo–Lanza](photometry/lanza2019_Bonomo_Lanza_Q4-Q6.csv) | 11,734 点 | 与图 10 对应，检查不同去趋势处理的影响。 |
| [全时段 Bonomo–Lanza](photometry/lanza2019_Bonomo_Lanza_lightcurve.csv) | 47,376 点 | 另一套光度处理的完整序列。 |
| [CDS 发布原表](photometry/Lanza2019_CDS.tsv) | 2 张表 | `k17arc2` 和 `k17bola`，保留原始表头和原值。[CDS 目录](https://doi.org/10.26093/cds/vizier.36260038) |

两套光度来自同一批 Kepler 观测，各自去趋势、去掉凌星并归一化。若要比较两套光度的差异，应对齐观测时间。Q4–Q6 ARC2 表覆盖 BJD TDB **2455185.377300–2455462.255870**，Q4、Q5、Q6 分别有 **3,492、1,526、3,571** 点。Q5 有较长的观测缺口，模型输入应按原时间采样读取。

| CSV 字段 | 含义 |
|---|---|
| `time_bjd_tdb` | 统一绝对时间，单位为天。 |
| `time_bkjd` | BJD TDB − 2454833.0，Kepler 常用时间。 |
| `time_bjd_minus_2454900` | BJD TDB − 2454900.0，Lanza 原图的时间 (t′)。 |
| `quarter` | Kepler 季度，依据长采样 FITS 的时间范围赋值。 |
| `relative_flux` | CDS 表中的归一化通量。1 是归一化基准。 |
| `relative_flux_err` | CDS 表中的通量不确定度。全 ARC2 为空的有 8 点，其中 Q4–Q6 有 1 点。 |
| `cds_time` | CDS 原始时间值。ARC2 加 2454833.0、Bonomo–Lanza 加 2454900.0 后得到统一时间。 |

做加权拟合时需要显式处理空误差。如果代码使用从零起算的时间，可减去首个观测的 BJD TDB，并记录所用零点以便和结果表对齐。

## 独立处理所用的档案光度

- [fits/long](fits/long/) 有 **14 个**约 29.4 分钟采样的 Kepler DR25 FITS，可自行处理自转光变。
- [fits/short](fits/short/) 有 **32 个**约 1 分钟采样的 Kepler DR25 FITS，保留凌星信号，可独立拟合遮斑。Q4–Q6 每个季度各有 1 个长采样文件和 3 个短采样文件。
- [FITS 清单](mast_fits_inventory.csv) 的 `path` 相对于本目录。表中有各文件的季度、时间范围、行数、有限且质量位为零的 PDCSAP 行数、拥挤度。FITS 中含 `TIME`、`SAP_FLUX`、`PDCSAP_FLUX`、通量误差及 `SAP_QUALITY` 等列。请按研究设计选择光度产品和质量筛选。[MAST 产品说明](https://archive.stsci.edu/kepler/data_products.html)
- [MAST 镜像列表原文件](MAST_S3_listing.xml) 记录目标的归档目录对象，便于追溯下载来源。
