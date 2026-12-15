# tools（工程包说明）

原位置：`E:\project_2026\tools`

## 内容

| 文件 | 作用 |
|---|---|
| `build_report_v2_substitute.py` | 从 `solar_dataset` 导出 `dataset_report_v2` 形状的替代数据树，供缺少原始 report_v2 时跑通/重训 |
| `check_skills.ps1` | 本机环境/技能检查脚本 |

## 用法示例

```powershell
python build_report_v2_substitute.py --out E:\project_2026\solar_dataset\report_v2_sub --split training --date-from 20211101 --date-to 20221231
```

然后设置：

```powershell
$env:SUNSPOT_DATA_ROOT = "E:\project_2026\solar_dataset\report_v2_sub"
```

## 注意

原文档已经说明：这个替代树能跑通链路，但**不能复现已发表指标**（采样步长、裁剪/重采样路径与原始 report_v2 不同）。它只应在原始数据确实找不到时作为临时方案。

数据位置见 [`../../../01_dataset_guide/README.md`](../../../01_dataset_guide/README.md)。
