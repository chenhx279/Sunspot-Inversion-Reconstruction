# SpotModel（工程包说明）

原位置：`E:\project_2026\SpotModel`

## 项目做什么

建立单个黑子的光变曲线解析物理模型：在“单黑子、同心圆本影/半影、无临边昏暗”的简化条件下，推导光变曲线对经度、纬度、本影面积、半影面积与时间的闭式关系，并实测标定模型常数。

## 本目录保留了什么

- `01_单黑子光变曲线物理模型_v1.md`：完整推导与数值；
- `03_单黑子光变曲线模型_论文格式.md`：论文格式版；
- `calibrate_constants.py`：常数标定；
- `check_projection_law.py`：投影规律检查；
- `02_visualize_samples.py`：样例可视化；
- `calibration_pairs.csv`、`calibration_report.txt`、`fig_samples_5x2.png`：标定与示意图。

## 数据

- 标定输入是 `solar_dataset` 的逐帧真值：
  `E:\project_2026\solar_dataset\processed\06_master_records\master_records.csv`
- 本包只保留标定后的 `calibration_pairs.csv`，没有复制完整真值表。
- 数据位置的总览见 [`../../../01_dataset_guide/README.md`](../../../01_dataset_guide/README.md)。

## 核心常数与结论

原文档实测：`c_u = 0.465`、`c_p = 0.214`、`r_u/r_p ≈ 0.72`、`β ≈ +7.1×10⁻⁴ DN/s`、`T_syn = 27.2753 d`。模型还指出：五个参数中只有部分组合可辨识，`A_u` 与 `A_p` 存在结构退化。

## 怎么跑

```powershell
python calibrate_constants.py
python check_projection_law.py
python 02_visualize_samples.py
```

## 注意

这是物理模型与标定代码，不是训练好的黑子检测器；与 `pinn_lc`、`solar_dataset` 的参数口径不同，引用时需确认面积是投影面积还是真实面积。
