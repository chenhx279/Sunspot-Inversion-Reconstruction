# 结果输出和验证参照

这里汇总 Lanza 论文图的数值提取结果、凌星遮斑参照、Namekata 论文表格和项目可视化。时间列使用 BJD TDB 或论文时间 (t′=\mathrm{BJD}_{\mathrm{TDB}}-2454900\)，经度按 Lanza 图 9 的 **12.01 天**旋转系表达，零点是 BJD TDB **2454964.512** 时面向地球的中央经线。经度差按 360° 周期计算。

## Lanza 反演结果

| 文件 | 内容与用法 |
|---|---|
| [图 9 经度结果，Q4–Q6](lanza2019/lanza2019_fig9_activity_Q4-Q6.csv) | 69 个读图时刻 × 20 个经度箱。共 1,380 格，其中 1,180 格有色阶。用于比较活动峰经度和随时间的漂移。 |
| [图 9 经度结果，全时段](lanza2019/lanza2019_fig9_activity_color_grid.csv) | 同样的读图网格，覆盖原图所用时段，共 7,220 格。 |
| [图 16 覆盖率，Q4–Q6](lanza2019/lanza2019_fig16_spot_occupancy_Q4-Q6.csv) | **16 个** ARC2 拟合覆盖率点及作者图示的 **3σ 上下界**。用于比较覆盖率随时间的变化。 |

- 图 9 的 `longitude_lanza_frame_deg` 是 18° 经度箱的中心。`display_color_rank_0_to_9` 越高表示该处图示活动越强。`status=missing_or_masked` 时，色阶为空。**4 天**是我们从图中取样的时间间隔，论文的反演窗口约 **8.733 天**。色阶表示相对强弱，精确填充因子需要作者的原始数值网格。论文按约 **54°** 尺度比较经度分布。
- 图 16 的 `spot_occupancy_fraction_fig16` 是以光球面积为 1 的覆盖率分数，例如 `0.070` 表示 7.0%。`lower_3sigma_fraction_fig16` 和 `upper_3sigma_fraction_fig16` 是原图误差棒的下限和上限。数据来自误差棒中心及端点，带有读图误差，只包含作者保留的窗口。覆盖率主要反映经度上不均匀的黑子成分。[论文图 9（PDF 第 12 页）](https://arxiv.org/pdf/1904.04489v1#page=12) · [图 16（PDF 第 15 页）](https://arxiv.org/pdf/1904.04489v1#page=15)

## 凌星遮斑与其他文献参照

| 文件 | 内容与用法 |
|---|---|
| [Valio 遮斑，Q4–Q6](occultations/lanza2019_fig9_valio_occultations_Q4-Q6.csv) · [全时段](occultations/lanza2019_fig9_valio_occultations.csv) | 从 Lanza 图 9 的白圈中心提取，Q4–Q6 有 **418** 个可辨识标记，全时段 **1,036** 个。用于比对行星扫过区域内的经度。 |
| [遮斑经度频率，Q4–Q6](occultations/kepler17_q4_q6_detection_fractions.csv) · [全时段](occultations/kepler17_full_detection_fractions.csv) | 按 24 天与 18° 分箱，记录时间窗边界、经度箱边界、箱内检出数、窗内总检出数及经验比例。少于 5 个检出的时间窗保留计数，频率留空。 |
| [圆盘投影坐标](occultations/kepler17_q4_q6_visible_disks_points.csv) | A–F 六次凌星的 **12 个**遮斑点，包含凌星中点时间、参考中央经线、相对经度、假设纬度和以恒星半径为单位的 `x_over_rstar`、`y_over_rstar`。 |
| [Namekata 2020 表 1](namekata2020/namekata2020_table1.csv) | Q4–Q6 凌星外光变拟合的四个活动分量，含最大面积（MSH，百万分之一太阳半球）、面积增长和衰减率（MSH/小时）、周期（天）及其不对称区间。衰减率列存正的幅值。 |

遮斑事件表的 `approx_bjd_tdb` 来自原图横纵坐标标定，`marker_radius_vector_units` 是图上符号尺寸，`days_to_nearest_sc_quality0` 是与最近合格短采样点的时间差。事件可能重复检出同一活动区域。频率表描述**已检出遮斑**的经度分布，凌星覆盖和检出效率没有校正。投影图中的 **−4.6°** 是 Valio 模型采用的凌星弦纬度，所有点统一按该纬度绘制。[Valio 2017](../references/Valio2017.pdf) · [Namekata 2020](../references/Namekata2020.pdf)

## 可视化

| 图件 | 文件 |
|---|---|
| Q4–Q6 光变、活动经度和遮斑检出频率 | [PNG](figures/kepler17_q4_q6.png) · [PDF](figures/kepler17_q4_q6.pdf) · [SVG](figures/kepler17_q4_q6.svg) · [TIFF](figures/kepler17_q4_q6.tiff) |
| 全时段光变、活动经度和遮斑检出频率 | [PNG](figures/kepler17_full.png) · [PDF](figures/kepler17_full.pdf) · [SVG](figures/kepler17_full.svg) · [TIFF](figures/kepler17_full.tiff) |
| Q4–Q6 六次凌星的可见圆盘投影 | [PNG](figures/kepler17_q4_q6_visible_disks.png) · [PDF](figures/kepler17_q4_q6_visible_disks.pdf) · [SVG](figures/kepler17_q4_q6_visible_disks.svg) · [TIFF](figures/kepler17_q4_q6_visible_disks.tiff) |

总览图的 a 面板是已发布的光度，b 面板是图 9 重绘及遮斑标记，c 面板是由遮斑事件统计的检出频率。圆盘图把遮斑投影到假设的凌星弦上，盘外色弧对应图 9 的活动经度等级。盘面背景仅用于示意投影几何。[图件说明](figures/FIGURE_CONTRACT.md)
